"""Model access. One protocol, one OpenRouter client, one scripted fake for tests.

Structured output is a pydantic model validated on return; on a validation error the model is asked again with
the error appended (at most `retries` times). Every call is billed into a CostMeter from the provider's own
`usage.cost` when the provider reports it.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .errors import BudgetExceeded, ConfigError, LLMError

T = TypeVar("T", bound=BaseModel)


@dataclass
class CostMeter:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd: float = 0.0
    failures: int = 0
    by_tag: dict[str, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, tag: str, usage: dict[str, Any]) -> float:
        cost = float(usage.get("cost") or 0.0)
        with self._lock:
            self.calls += 1
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
            self.usd += cost
            self.by_tag[tag] = self.by_tag.get(tag, 0.0) + cost
        return cost

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "usd": round(self.usd, 6),
            "failures": self.failures,
            "usd_by_stage": {k: round(v, 6) for k, v in sorted(self.by_tag.items())},
        }


class LLM(Protocol):
    name: str
    meter: CostMeter

    def json(
        self, system: str, user: str, schema: type[T], *, tag: str = "", temperature: float | None = None
    ) -> T: ...


def extract_json(text: str) -> Any:
    """Parse the first JSON object in a model reply (tolerates code fences and surrounding prose)."""
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise ValueError("no JSON object in reply")


def _schema_hint(schema: type[BaseModel]) -> str:
    return json.dumps(schema.model_json_schema(), ensure_ascii=False)


def load_env_file(path: str) -> None:
    """Read KEY=VALUE lines into os.environ without printing anything. Existing variables win."""
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except FileNotFoundError:
        pass


class OpenRouterLLM:
    """OpenAI-compatible chat completions on OpenRouter, with an optional pinned provider.

    The key is read from OPENROUTER_API_KEY and never logged.
    """

    def __init__(
        self,
        model: str = "z-ai/glm-5.3-flash",
        *,
        provider: str | None = "open-inference",
        temperature: float = 0.0,
        max_tokens: int = 8192,
        reasoning_effort: str | None = "low",
        retries: int = 2,
        timeout: float = 300.0,
        meter: CostMeter | None = None,
        name: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.retries = retries
        self.meter = meter or CostMeter()
        self.name = name or model
        self.base_url = (base_url or os.environ.get("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1").rstrip(
            "/"
        )
        self._client = httpx.Client(timeout=timeout)

    def _post(self, messages: list[dict[str, str]], temperature: float) -> tuple[str, dict[str, Any]]:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ConfigError("OPENROUTER_API_KEY is not set (or pass an LLM of your own)")
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "usage": {"include": True},
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.provider:
            body["provider"] = {"only": [self.provider], "allow_fallbacks": False}
        delay = 2.0
        for attempt in range(5):
            r = self._client.post(
                f"{self.base_url}/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"}
            )
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 402:
                raise BudgetExceeded("OpenRouter: payment required (key limit or credits exhausted)")
            if r.status_code >= 400:
                raise LLMError(f"OpenRouter HTTP {r.status_code}: {r.text[:200]}")
            data = r.json()
            if "choices" not in data or not data["choices"]:
                if attempt < 4:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise LLMError(f"OpenRouter returned no choices: {str(data)[:200]}")
            content = data["choices"][0]["message"].get("content") or ""
            return content, data.get("usage") or {}
        raise LLMError("OpenRouter: retries exhausted")

    def json(self, system: str, user: str, schema: type[T], *, tag: str = "", temperature: float | None = None) -> T:
        temp = self.temperature if temperature is None else temperature
        sys_msg = (
            f"{system}\n\nReply with ONE JSON object matching this JSON schema, nothing else:\n{_schema_hint(schema)}"
        )
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
        last_err = ""
        for _ in range(self.retries + 1):
            content, usage = self._post(messages, temp)
            self.meter.add(tag or schema.__name__, usage)
            try:
                return schema.model_validate(extract_json(content))
            except (ValueError, ValidationError) as e:
                last_err = str(e)[:500]
                retry = f"That reply was invalid: {last_err}\nReply again with valid JSON only."
                messages = [
                    *messages[:2],
                    {"role": "assistant", "content": content[:4000]},
                    {"role": "user", "content": retry},
                ]
        self.meter.failures += 1
        raise LLMError(f"{self.name}: no valid {schema.__name__} after retries: {last_err}")


class ScriptedLLM:
    """Deterministic fake: `respond(system, user, schema_name, temperature) -> dict`. For tests and dry runs."""

    def __init__(self, respond: Callable[[str, str, str, float | None], dict[str, Any]], name: str = "scripted"):
        self.respond = respond
        self.name = name
        self.meter = CostMeter()
        self.log: list[tuple[str, str]] = []

    def json(self, system: str, user: str, schema: type[T], *, tag: str = "", temperature: float | None = None) -> T:
        self.log.append((schema.__name__, user))
        self.meter.add(tag or schema.__name__, {"cost": 0.0})
        return schema.model_validate(self.respond(system, user, schema.__name__, temperature))
