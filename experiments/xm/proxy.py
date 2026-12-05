"""Budget proxy for the GLITCHMAP vs AdaMAST run: every model call of every arm goes through it.

  * pins GLM 5.3 Flash to one provider (open-inference/fp4, no fallbacks) and reasoning effort low, for every client
    (dspy/litellm, the AdaMAST openai transport, glitchmap) without touching their code;
  * bills each call from OpenRouter's own `usage.cost` into ledger.jsonl, tagged by the URL prefix /t/<tag>/v1;
  * hard cap: once the spend reaches CAP_USD (or a STOP file exists, or the key's limit_remaining falls under
    KEY_FLOOR_USD) every call is refused with HTTP 402 and the run processes are killed.

  * optional STRONG model: calls tagged as a diagnostic role (*-reflect, *-judge, *-adamast-gen, *-gmfit) go to it
    instead of GLM (no provider pin, reasoning effort STRONG_EFFORT); task calls stay on pinned GLM.

Usage: python proxy.py <root_dir> <port> <cap_usd> [strong_model]
       (reads OPENROUTER_API_KEY from /root/projects/rider-4d/.env; STOP stops the units glitchmap-xm-<UNIT_GLOB>)
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

ROOT, PORT, CAP = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
STRONG = sys.argv[4] if len(sys.argv) > 4 else None
STRONG_EFFORT = os.environ.get("STRONG_EFFORT", "medium")
UNIT_GLOB = os.environ.get("UNIT_GLOB", "r-*")
STRONG_ROLES = ("-reflect", "-judge", "-adamast-gen", "-gmfit")
UPSTREAM = "https://openrouter.ai/api/v1"
# GLM provider: open-inference/fp4 for the original run; it dropped GLM 5.3 Flash on 2026-12-01, so a variant names
# its own (one provider per variant tree, never mixed inside one)
PROVIDER = {"order": [os.environ.get("GLM_PROVIDER", "open-inference/fp4")], "allow_fallbacks": False}
MODEL = os.environ.get("TASK_MODEL", "z-ai/glm-5.3-flash")  # a variant may change the task model too
TASK_PROVIDER = os.environ.get("TASK_PROVIDER")  # pins a non-GLM task model (GLM uses PROVIDER)
STRONG_PROVIDER = os.environ.get("STRONG_PROVIDER")  # optional pin for the strong model


def anthropic_compatible(body: dict) -> None:
    """Anthropic models refuse temperature together with top_p, and any sampling setting under extended thinking:
    keep only temperature (dropped too when reasoning is on); top_k is not portable."""
    body.pop("top_k", None)
    body.pop("top_p", None)
    if body.get("reasoning"):
        body.pop("temperature", None)
    extra = body.get("extra_body")
    if isinstance(extra, dict):
        extra.pop("top_k", None)
KEY_FLOOR_USD = 3.0
LEDGER = ROOT / "ledger.jsonl"
STATE = ROOT / "proxy-state.json"
RETRY_429 = 6  # attempts after the first, backoff 2, 4, 8, 16, 32, 60 s (x 0.5-1.5)
STOP = ROOT / "STOP"


def read_key() -> str:
    for line in Path("/root/projects/rider-4d/.env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("no key")


KEY = read_key()
client = httpx.Client(timeout=httpx.Timeout(900.0, connect=30.0), limits=httpx.Limits(max_connections=96))
lock = threading.Lock()
spent = 0.0
calls = 0
by_tag: dict[str, float] = {}
if LEDGER.exists():
    for line in LEDGER.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        spent += row.get("cost") or 0.0
        calls += 1
        by_tag[row["tag"]] = by_tag.get(row["tag"], 0.0) + (row.get("cost") or 0.0)
stopped_reason = ""


def stop_all(reason: str) -> None:
    global stopped_reason
    if stopped_reason:
        return
    stopped_reason = reason
    STOP.write_text(reason + "\n")
    subprocess.run(["systemctl", "stop", f"glitchmap-xm-{UNIT_GLOB}"], check=False)


def key_watch() -> None:
    while True:
        try:
            r = client.get(f"{UPSTREAM}/key", headers={"Authorization": f"Bearer {KEY}"})
            rem = r.json()["data"].get("limit_remaining")
            if rem is not None and rem < KEY_FLOOR_USD:
                stop_all(f"key limit_remaining {rem} < {KEY_FLOOR_USD}")
        except Exception:
            pass
        with lock:
            STATE.write_text(json.dumps({"spent_usd": round(spent, 6), "calls": calls, "cap_usd": CAP,
                                         "stopped": stopped_reason, "t": time.time(),
                                         "by_tag": {k: round(v, 6) for k, v in sorted(by_tag.items())}}))
        time.sleep(30)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # health
        self._send(200, json.dumps({"ok": True, "spent_usd": spent, "cap": CAP, "stopped": stopped_reason}).encode())

    def do_POST(self):
        global spent, calls
        path = self.path
        tag = "untagged"
        if path.startswith("/t/"):
            _, _, tag, rest = path.split("/", 3)
            path = "/" + rest
        if not path.endswith("/chat/completions"):
            return self._send(404, b'{"error":{"message":"only chat/completions"}}')
        if stopped_reason or STOP.exists() or spent >= CAP:
            stop_all(stopped_reason or (STOP.read_text().strip() if STOP.exists() else f"cap {CAP} reached"))
            return self._send(402, json.dumps({"error": {"message": f"glitchmap-xm budget stop: {stopped_reason}",
                                                         "code": 402}}).encode())
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        req_model = body.get("model")
        strong = STRONG is not None and tag.endswith(STRONG_ROLES)
        if strong:  # a diagnostic role of a variant: the strong model, its own provider routing
            body["model"] = STRONG
            body.pop("provider", None)
            if STRONG_PROVIDER:
                body["provider"] = {"order": [STRONG_PROVIDER], "allow_fallbacks": False}
            if STRONG_EFFORT == "none":
                body.pop("reasoning", None)
            else:
                body["reasoning"] = {"effort": STRONG_EFFORT}
        elif MODEL.startswith("z-ai/"):  # every task call (and every role of the original run) on GLM, pinned
            body["model"] = MODEL
            body["provider"] = PROVIDER
            body.setdefault("reasoning", {"effort": "low"})
        else:  # another task model: its own pin, no reasoning (the model's default mode)
            body["model"] = MODEL
            body.pop("provider", None)
            body.pop("reasoning", None)
            if TASK_PROVIDER:
                body["provider"] = {"order": [TASK_PROVIDER], "allow_fallbacks": False}
        if body["model"].startswith("anthropic/"):
            anthropic_compatible(body)
        body["usage"] = {"include": True}
        body.pop("stream", None)
        t0 = time.time()
        retries = 0
        while True:  # a 429 (provider rate limit) is transient: retried here with backoff, so a burst of them neither
            # reaches the client as a refusal nor trips a run's refusal guard; the ledger keeps the retry count
            try:
                r = client.post(f"{UPSTREAM}/chat/completions", json=body,
                                headers={"Authorization": f"Bearer {KEY}", "X-Title": "glitchmap-xm"})
            except httpx.HTTPError as e:
                return self._send(504, json.dumps({"error": {"message": f"upstream: {type(e).__name__}"}}).encode())
            if r.status_code != 429 or retries >= RETRY_429:
                break
            retries += 1
            time.sleep(min(60.0, 2.0 ** retries) * (0.5 + random.random()))
        cost, pin, pout = 0.0, 0, 0
        try:
            data = r.json()
            u = data.get("usage") or {}
            cost, pin, pout = float(u.get("cost") or 0.0), int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        except Exception:
            data = None
        row = {"t": round(t0, 3), "tag": tag, "status": r.status_code, "cost": cost, "in": pin, "out": pout,
               "ms": int(1000 * (time.time() - t0)), "model": (data or {}).get("model"),
               "provider": (data or {}).get("provider")}
        if req_model != body["model"]:
            row["requested_model"] = req_model
        if retries:
            row["retries_429"] = retries
        with lock:
            spent += cost
            calls += 1
            by_tag[tag] = by_tag.get(tag, 0.0) + cost
            with LEDGER.open("a") as f:
                f.write(json.dumps(row) + "\n")
            over = spent >= CAP
        if over:
            stop_all(f"cap {CAP} reached (spent {spent:.4f})")
        self._send(r.status_code, r.content, r.headers.get("content-type", "application/json"))


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=key_watch, daemon=True).start()
    print(f"proxy on 127.0.0.1:{PORT}, cap ${CAP}, spent so far ${spent:.4f}, GLM via {PROVIDER['order'][0]}, strong {STRONG} ({STRONG_EFFORT}), "
          f"stops glitchmap-xm-{UNIT_GLOB}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
