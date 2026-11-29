"""OpenRouterLLM against a mocked HTTP transport: request shape, retries, errors, cost metering."""

import json

import httpx
import pytest
from pydantic import BaseModel

from glitchmap import GLM_OPEN_INFERENCE, BudgetExceeded, ConfigError, LLMError, ModelConfig, OpenRouterLLM
from glitchmap.llm import extract_json, load_env_file


class Out(BaseModel):
    text: str


def client(handler):
    llm = OpenRouterLLM(retries=1)
    llm._client = httpx.Client(transport=httpx.MockTransport(handler))
    return llm


def reply(content, cost=0.001):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": cost},
        },
    )


def test_request_shape_and_cost(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        seen["auth"] = req.headers["authorization"]
        return reply('{"text": "hi"}')

    llm = client(handler)
    assert llm.json("sys", "user", Out).text == "hi"
    b = seen["body"]
    assert b["model"] == "z-ai/glm-5.3-flash"
    assert b["provider"] == {"only": ["open-inference"], "allow_fallbacks": False}
    assert b["reasoning"] == {"effort": "low"} and b["response_format"] == {"type": "json_object"}
    assert seen["auth"] == "Bearer test-key"
    assert llm.meter.summary()["usd"] == 0.001 and llm.meter.calls == 1


def test_retry_on_invalid_json_then_error(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    replies = iter([reply("not json"), reply('{"text": "ok"}')])
    assert client(lambda r: next(replies)).json("s", "u", Out).text == "ok"
    with pytest.raises(LLMError):
        client(lambda r: reply("still not json")).json("s", "u", Out)


def test_http_errors(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    with pytest.raises(BudgetExceeded):
        client(lambda r: httpx.Response(402, json={})).json("s", "u", Out)
    with pytest.raises(LLMError):
        client(lambda r: httpx.Response(400, text="bad")).json("s", "u", Out)
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = iter([httpx.Response(429), reply('{"text": "after retry"}')])
    assert client(lambda r: next(calls)).json("s", "u", Out).text == "after retry"


def test_missing_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        client(lambda r: reply("{}")).json("s", "u", Out)


def test_extract_json_and_env(tmp_path, monkeypatch):
    assert extract_json('Sure: ```json\n{"a": 1}\n``` done') == {"a": 1}
    assert extract_json('prefix {"a": {"b": 2}} suffix') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("nothing here")
    f = tmp_path / ".env"
    f.write_text("# c\nGM_TEST_X='v'\n", encoding="utf-8")
    monkeypatch.delenv("GM_TEST_X", raising=False)
    load_env_file(str(f))
    import os

    assert os.environ["GM_TEST_X"] == "v"


def test_model_config_env(monkeypatch):
    monkeypatch.setenv("GLITCHMAP_MODEL", "deepseek/deepseek-v4-flash")
    monkeypatch.setenv("GLITCHMAP_PROVIDER", "")
    cfg = ModelConfig.from_env()
    assert cfg.model == "deepseek/deepseek-v4-flash" and cfg.provider is None
    assert GLM_OPEN_INFERENCE.make().provider == "open-inference"
