"""CLI control helper for idlellm."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

from coding_context import CODING_CONTEXTS

BASE = "http://127.0.0.1:8080"


def _req(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Control idlellm")
    parser.add_argument("command", choices=["status", "auto", "coding", "full", "low", "pause", "queue"])
    parser.add_argument(
        "context", nargs="?", type=str.lower, choices=CODING_CONTEXTS,
        help="Coding only. " + ", ".join(f"{k} = {v.label}" for k, v in CODING_CONTEXTS.items()),
    )
    args = parser.parse_args()
    if args.context and args.command != "coding":
        parser.error("context is only valid with coding")

    try:
        if args.command == "status":
            print(json.dumps(_req("GET", "/control/status"), indent=2))
        elif args.command == "queue":
            print(json.dumps(_req("GET", "/queue/jobs?limit=20"), indent=2))
        else:
            body = {"override": "paused" if args.command == "pause" else args.command}
            if args.context:
                body["coding_context"] = args.context
            print(json.dumps(_req("POST", "/control/mode", body), indent=2))
    except Exception as exc:
        print(f"Error contacting {BASE}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
