"""Model configuration in one place.

The default is the configuration every experiment in this repository used: GLM 5.3 Flash on OpenRouter, pinned to the
open-inference provider, reasoning effort low. Override with arguments or environment variables:

    GLITCHMAP_MODEL      OpenRouter model id                  (default z-ai/glm-5.3-flash)
    GLITCHMAP_PROVIDER   OpenRouter provider slug, "" = any   (default open-inference)
    GLITCHMAP_BASE_URL   OpenAI-compatible endpoint           (default https://openrouter.ai/api/v1)
    GLITCHMAP_REASONING  reasoning effort, "" = provider default (default low)
    OPENROUTER_API_KEY   the key (never logged)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

from .llm import CostMeter, OpenRouterLLM


@dataclass(frozen=True)
class ModelConfig:
    model: str = "z-ai/glm-5.3-flash"
    provider: str | None = "open-inference"
    base_url: str | None = None
    reasoning_effort: str | None = "low"
    temperature: float = 0.0
    max_tokens: int = 8192

    @classmethod
    def from_env(cls, **overrides) -> ModelConfig:
        env = os.environ
        cfg = cls(
            model=env.get("GLITCHMAP_MODEL") or cls.model,
            provider=(env["GLITCHMAP_PROVIDER"] or None) if "GLITCHMAP_PROVIDER" in env else cls.provider,
            base_url=env.get("GLITCHMAP_BASE_URL") or None,
            reasoning_effort=(env["GLITCHMAP_REASONING"] or None)
            if "GLITCHMAP_REASONING" in env
            else cls.reasoning_effort,
        )
        return replace(cfg, **overrides)

    def make(self, *, meter: CostMeter | None = None, name: str | None = None, **overrides) -> OpenRouterLLM:
        cfg = replace(self, **overrides) if overrides else self
        return OpenRouterLLM(
            cfg.model,
            provider=cfg.provider,
            base_url=cfg.base_url,
            reasoning_effort=cfg.reasoning_effort,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            meter=meter,
            name=name,
        )


#: the experiments' configuration
GLM_OPEN_INFERENCE = ModelConfig()


def default_llm(**overrides) -> OpenRouterLLM:
    """An OpenRouterLLM from the environment (see module docstring)."""
    return ModelConfig.from_env().make(**overrides)
