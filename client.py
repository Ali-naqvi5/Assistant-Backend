"""Tiny terminal client for the Khadim backend.

Avoids all the curl/PowerShell JSON-quoting pain, streams the SSE events in a
readable way, and — when Khadim pauses for a dangerous action — asks you to
approve or reject right in the terminal and calls /confirm for you.

Usage (server must be running in another terminal):
    python client.py Fetch https://modelcontextprotocol.io and summarize MCP in 2 lines
    python client.py "Create a GitHub repo called khadim-test"
    python client.py --session work "What's on my calendar tomorrow?"

Options:
    --session <id>   conversation id (default: "cli"); reuse it for follow-ups
    --url <base>     backend base URL (default: http://127.0.0.1:8080 or $KHADIM_URL)
"""

import argparse
import json
import os
import sys

import httpx

# Windows consoles default to cp1252 and choke on non-ASCII; force UTF-8 output.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Terminal client for Khadim.")
    ap.add_argument("--session", default="cli", help="conversation id (default: cli)")
    ap.add_argument("--url", default=os.getenv("KHADIM_URL", "http://127.0.0.1:8080"),
                    help="backend base URL")
    ap.add_argument("message", nargs="+", help="what to say to Khadim")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    payload = {"session_id": args.session, "message": " ".join(args.message)}
    answer_started = False

    try:
        with httpx.Client(timeout=None) as http:
            with http.stream("POST", f"{base}/chat", json=payload) as resp:
                if resp.status_code != 200:
                    sys.exit(f"ERROR: /chat returned HTTP {resp.status_code}")
                event_type, data_buf = None, []
                for line in resp.iter_lines():
                    if line == "":                       # blank line = end of one event
                        if data_buf:
                            ev = json.loads("".join(data_buf))
                            answer_started = handle(ev, http, base, answer_started)
                        event_type, data_buf = None, []
                    elif line.startswith("event:"):
                        event_type = line[6:].strip()
                    elif line.startswith("data:"):
                        data_buf.append(line[5:].lstrip())
    except httpx.ConnectError:
        sys.exit(f"ERROR: could not reach Khadim at {base}. Is the server running?")
    except KeyboardInterrupt:
        print("\n(interrupted)")


def handle(ev: dict, http: httpx.Client, base: str, answer_started: bool) -> bool:
    """Render one event. Returns updated answer_started flag."""
    kind = ev.get("type")

    if kind == "thinking":
        print("\nthinking…")
    elif kind == "tool_call":
        args = ", ".join(f"{k}={v!r}" for k, v in (ev.get("args") or {}).items())
        print(f"[tool] {ev.get('server')}.{ev.get('tool')}({args[:120]})")
    elif kind == "tool_result":
        print(f"   -> {ev.get('summary')}")
    elif kind == "token":
        if not answer_started:
            print("\n", end="")
            answer_started = True
        print(ev.get("text", ""), end="", flush=True)
    elif kind == "final":
        if not answer_started and ev.get("text"):
            print(f"\n{ev['text']}", end="")
        print()  # newline to close the streamed answer
    elif kind == "error":
        print(f"\nERROR: {ev.get('message')}")
    elif kind == "confirmation_required":
        # Khadim paused a dangerous action. Approve or reject, then it resumes.
        print("\n" + "=" * 60)
        print("CONFIRMATION REQUIRED")
        print(f"    action : {ev.get('action')}  (server: {ev.get('server')})")
        print(f"    summary: {ev.get('human_summary')}")
        print(f"    details: {json.dumps(ev.get('details', {}))[:300]}")
        print("=" * 60)
        try:
            ans = input("Approve this action? [y/N]: ").strip().lower()
        except EOFError:
            ans = "n"
        approved = ans in ("y", "yes")
        r = http.post(f"{base}/confirm",
                      json={"action_id": ev["action_id"], "approved": approved})
        state = "APPROVED" if approved else "REJECTED"
        print(f"-> {state}" + ("" if r.status_code == 200 else f" (/confirm HTTP {r.status_code})"))

    return answer_started


if __name__ == "__main__":
    main()
