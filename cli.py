"""CLI control helper for the Local AI Queue & Resource Governor."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8080"


def _req(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Control Local AI Governor")
    parser.add_argument("command", choices=["status", "auto", "full", "low", "pause", "queue"])
    args = parser.parse_args()

    try:
        if args.command == "status":
            print(json.dumps(_req("GET", "/control/status"), indent=2))
        elif args.command == "queue":
            print(json.dumps(_req("GET", "/queue/jobs?limit=20"), indent=2))
        elif args.command == "pause":
            print(json.dumps(_req("POST", "/control/mode", {"override": "paused"}), indent=2))
        else:
            print(json.dumps(_req("POST", "/control/mode", {"override": args.command}), indent=2))
    except Exception as exc:
        print(f"Error contacting {BASE}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
