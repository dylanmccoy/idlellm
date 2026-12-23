"""Model registry, artifact fingerprint cache, policy resolution, and provenance."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Any

from backend_adapter import profile_config, reads_images

log = logging.getLogger("idlellm.models")

_UNKNOWN_RUNTIME_BUILD = "llama.cpp-build-unknown"


class ModelPolicyError(Exception):
    """Raised when a model_policy request cannot be resolved."""

    def __init__(self, code: str, message: str, *, status: int = 400) -> None:
        self.code = code
        self.status = status
        super().__init__(message)


@dataclass(frozen=True)
class ResolvedModelPolicy:
    """Result of resolving a job's model policy at submission time."""

    mode: str  # auto | default | exact
    resolved_model: str | None
    model_revision: str | None
    profile: str | None
    model_path: str | None


def _detect_runtime_build(cfg: dict[str, Any]) -> str:
    explicit = cfg.get("server", {}).get("runtime_build")
    if explicit:
        return str(explicit)
    llama_path = str(cfg.get("server", {}).get("llama_server_path", ""))
    m = None
    if os.path.isfile(llama_path):
        try:
            proc = subprocess.run(
                [llama_path, "--version"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            m = re.search(r"\bbuild (\d+)", proc.stderr + proc.stdout)
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("Could not read llama-server version: %s", exc)
    # Release folders are named like "llama-b13581".
    m = m or re.search(r"(?<![A-Za-z0-9])b(\d{4,6})(?!\d)", llama_path)
    return f"llama.cpp-build-{m.group(1)}" if m else _UNKNOWN_RUNTIME_BUILD


def _compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    """Caches model fingerprints outside the request path and resolves model policies."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.runtime_build = _detect_runtime_build(cfg)
        self._cache_path = os.path.join(
            os.path.dirname(str(cfg.get("server", {}).get("db_path", "."))) or ".",
            "model_fingerprints.json",
        )
        self._fingerprint_cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if not os.path.exists(self._cache_path):
            return
        try:
            with open(self._cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                self._fingerprint_cache = data
        except Exception as exc:
            log.warning("Failed to load model fingerprint cache %s: %s", self._cache_path, exc)
            self._fingerprint_cache = {}

    def _save_cache(self) -> None:
        try:
            os.makedirs(os.path.dirname(self._cache_path) or ".", exist_ok=True)
            tmp_path = f"{self._cache_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._fingerprint_cache, f, indent=2, sort_keys=True)
            os.replace(tmp_path, self._cache_path)
        except Exception as exc:
            log.warning("Failed to save model fingerprint cache %s: %s", self._cache_path, exc)

    def get_cached_fingerprint(self, path: str, *, compute_if_missing: bool = False) -> dict[str, Any] | None:
        """Return cached fingerprint dict for `path` (computing SHA-256 only when requested or changed)."""
        if not path:
            return None
        try:
            st = os.stat(path)
        except OSError:
            return None
        cached = self._fingerprint_cache.get(path)
        if cached and cached.get("size") == st.st_size and cached.get("mtime_ns") == st.st_mtime_ns:
            return dict(cached)
        if not compute_if_missing:
            # Never return a stale SHA-256 from a different file size/mtime.
            return {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": None,
            }
        sha = _compute_file_sha256(path)
        entry = {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": sha,
        }
        self._fingerprint_cache[path] = entry
        self._save_cache()
        return dict(entry)

    def warm_cache(self) -> None:
        """Precompute fingerprints for all configured model files outside the request path."""
        for m_cfg in self.cfg.get("models", {}).values():
            path = m_cfg.get("path", "")
            if path and os.path.exists(path):
                self.get_cached_fingerprint(path, compute_if_missing=True)

    def _models(self) -> dict[str, dict[str, Any]]:
        return self.cfg.get("models", {})

    def find_profile_by_alias(self, alias: str) -> tuple[str | None, dict[str, Any] | None]:
        for profile, m_cfg in self._models().items():
            if m_cfg.get("alias") == alias:
                return profile, m_cfg
        return None, None

    def model_revision_for(self, profile: str, m_cfg: dict[str, Any], *, compute_fp: bool = False) -> str:
        explicit = m_cfg.get("revision")
        if explicit:
            return str(explicit)
        path = m_cfg.get("path", "")
        fp = self.get_cached_fingerprint(path, compute_if_missing=compute_fp)
        if fp and fp.get("sha256"):
            return f"{m_cfg['alias']}:{fp['sha256'][:12]}"
        if fp:
            return f"{m_cfg['alias']}:s{fp['size']}-m{fp['mtime_ns']}"
        return f"{m_cfg['alias']}:missing"

    def resolve_policy(
        self,
        model_requested: str,
        model_policy: dict[str, Any] | None = None,
    ) -> ResolvedModelPolicy:
        """Resolve and pin model selection at submission time (even while unloaded/paused)."""
        policy = model_policy or {}
        if policy:
            mode = str(policy.get("mode", "auto")).lower()
        elif model_requested == "default":
            mode = "default"
        elif model_requested and model_requested != "auto":
            mode = "exact"
        else:
            mode = "auto"

        if mode not in ("auto", "default", "exact"):
            raise ModelPolicyError(
                "invalid_model_policy",
                f"Unsupported model_policy.mode: {mode!r} (expected 'auto', 'default', or 'exact')",
                status=400,
            )

        if mode == "auto":
            return ResolvedModelPolicy(
                mode="auto",
                resolved_model=None,
                model_revision=None,
                profile=None,
                model_path=None,
            )

        models = self._models()
        if mode == "default":
            if "idle" not in models:
                raise ModelPolicyError(
                    "model_revision_missing",
                    "Configured primary profile 'idle' is missing.",
                    status=422,
                )
            m_cfg = models["idle"]
            path = m_cfg.get("path", "")
            if not path or not os.path.exists(path):
                raise ModelPolicyError(
                    "model_revision_missing",
                    f"Primary model file not found: {path}",
                    status=422,
                )
            rev = self.model_revision_for("idle", m_cfg, compute_fp=False)
            return ResolvedModelPolicy(
                mode="default",
                resolved_model=m_cfg["alias"],
                model_revision=rev,
                profile="idle",
                model_path=path,
            )

        # mode == "exact"
        target_alias = str(policy.get("model") or model_requested or "").strip()
        if not target_alias:
            raise ModelPolicyError(
                "model_not_found",
                "exact model_policy requires a model alias.",
                status=400,
            )
        profile, m_cfg = self.find_profile_by_alias(target_alias)
        if profile is None or m_cfg is None:
            raise ModelPolicyError(
                "model_not_found",
                f"Requested exact model {target_alias!r} is not configured.",
                status=404,
            )
        path = m_cfg.get("path", "")
        if not path or not os.path.exists(path):
            raise ModelPolicyError(
                "model_revision_missing",
                f"Exact model file for {target_alias!r} is missing: {path}",
                status=422,
            )
        rev = self.model_revision_for(profile, m_cfg, compute_fp=False)
        return ResolvedModelPolicy(
            mode="exact",
            resolved_model=m_cfg["alias"],
            model_revision=rev,
            profile=profile,
            model_path=path,
        )

    def revision_matches(self, profile: str, m_cfg: dict[str, Any], pinned_revision: str) -> bool:
        """Return True if the current on-disk model still matches `pinned_revision`."""
        alias = m_cfg.get("alias", "")
        explicit = m_cfg.get("revision")
        if explicit is not None:
            return str(explicit) == pinned_revision
        path = m_cfg.get("path", "")
        fp = self.get_cached_fingerprint(path, compute_if_missing=False)
        if not fp:
            return False
        size_mtime_rev = f"{alias}:s{fp['size']}-m{fp['mtime_ns']}"
        if pinned_revision == size_mtime_rev:
            return True
        if fp.get("sha256") and pinned_revision == f"{alias}:{fp['sha256'][:12]}":
            return True
        return False

    def check_dispatch_eligibility(
        self,
        *,
        model_policy: dict[str, Any] | None,
        resolved_model: str | None,
        model_revision: str | None,
        active_alias: str | None,
    ) -> tuple[str, str | None]:
        """Decide whether a queued job is eligible to run right now.

        Returns `(action, reason)` where `action` is:
        - `'run'`: eligible to dispatch on `active_alias`
        - `'wait'`: keep queued until the required model/profile is loaded
        - `'fail_missing'`: pinned model file disappeared after a swap (`model_revision_missing`)
        """
        mode = str((model_policy or {}).get("mode", "auto")).lower()
        if mode == "auto" and not resolved_model:
            return ("run", None) if active_alias else ("wait", "waiting_for_backend")

        target_alias = resolved_model
        if not target_alias:
            return "fail_missing", "model_revision_missing"

        profile, m_cfg = self.find_profile_by_alias(target_alias)
        if profile is None or m_cfg is None:
            return "fail_missing", f"Pinned model {target_alias!r} is no longer configured"

        path = m_cfg.get("path", "")
        if not path or not os.path.exists(path):
            return "fail_missing", f"Pinned model file missing: {path}"

        if model_revision and not self.revision_matches(profile, m_cfg, model_revision):
            current_rev = self.model_revision_for(profile, m_cfg, compute_fp=False)
            return "fail_missing", (
                f"Pinned revision {model_revision!r} replaced by {current_rev!r}; resubmit explicitly"
            )

        if active_alias != target_alias:
            return "wait", f"waiting_for_model:{target_alias}"

        return "run", None

    def build_provenance(
        self,
        *,
        model_alias: str | None,
        model_revision: str | None,
        active_profile: str | None,
        payload: dict[str, Any],
        backend_mode: str,
        duration_ms: float,
        response_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build structured provenance metadata for a completed job/attempt.

        `active_profile` is the profile that was loaded when the attempt started. The
        alias cannot stand in for it, because `idle` and `coding` share one.
        """
        profile, m_cfg = self.find_profile_by_alias(model_alias) if model_alias else (None, None)
        fp = None
        if m_cfg and m_cfg.get("path"):
            fp = self.get_cached_fingerprint(m_cfg["path"], compute_if_missing=False)
        sampling = {
            k: payload[k]
            for k in ("temperature", "top_p", "max_tokens", "seed", "response_format")
            if k in payload
        }
        usage = response_data.get("usage") if isinstance(response_data, dict) else None
        timings = response_data.get("timings") if isinstance(response_data, dict) else None
        return {
            "model_alias": model_alias,
            "model_profile": active_profile,
            "image_input": reads_images(profile_config(self.cfg, active_profile)) if active_profile else None,
            "model_revision": model_revision
            or (self.model_revision_for(profile, m_cfg, compute_fp=False) if profile and m_cfg else None),
            "artifact_fingerprint": fp,
            "runtime_build": self.runtime_build,
            "backend_mode": backend_mode,
            "sampling": sampling,
            "duration_ms": round(duration_ms, 2),
            "token_counts": usage,
            "timings": timings,
        }

    def _image_input_profiles(self, profile: str) -> list[str]:
        """List the profiles that read images. `coding` runs the `idle` model with other settings."""
        profiles = ("idle", "coding") if profile == "idle" else (profile,)
        return [p for p in profiles if reads_images(profile_config(self.cfg, p))]

    def capabilities_payload(self, *, backend_mode: str) -> dict[str, Any]:
        """Return capability description for all configured models even while unloaded."""
        models_out: list[dict[str, Any]] = []
        for profile, m_cfg in self._models().items():
            path = m_cfg.get("path", "")
            exists = bool(path and os.path.exists(path))
            fp = self.get_cached_fingerprint(path, compute_if_missing=False) if exists else None
            models_out.append(
                {
                    "profile": profile,
                    "alias": m_cfg.get("alias"),
                    "revision": self.model_revision_for(profile, m_cfg, compute_fp=False) if exists else None,
                    "available": exists,
                    "artifact_fingerprint": fp,
                    "ctx_size": m_cfg.get("ctx_size"),
                    "coding_ctx_size": m_cfg.get("coding", {}).get("ctx_size", m_cfg.get("ctx_size"))
                    if profile == "idle" else None,
                    "image_input_profiles": self._image_input_profiles(profile),
                    "process_priority": m_cfg.get("process_priority", "normal"),
                    "supported_operations": [
                        "structured_generation",
                        "classification_via_constrained_generation",
                    ],
                }
            )
        return {
            "backend_mode": backend_mode,
            "runtime_build": self.runtime_build,
            "native_decision_inference": False,
            "supported_operations": [
                "structured_generation",
                "classification_via_constrained_generation",
            ],
            "models": models_out,
        }
