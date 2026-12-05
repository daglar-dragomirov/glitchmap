"""GLITCHMAP — certified, contrastive, online failure taxonomies for optimizing LLM programs."""

from .causal import CausalConfig, causal_check
from .certify import CertConfig, Certifier, CertReport
from .contrast import build_pairs
from .engine import Config, Glitchmap
from .errors import BudgetExceeded, ConfigError, GlitchmapError, LLMError, TaxonomyError
from .fate import Fate, fate_card, fate_of, flip_rates, forecast, regressions, tier
from .judge import Judge, Triage
from .llm import LLM, CostMeter, OpenRouterLLM, ScriptedLLM, load_env_file
from .models import GLM_OPEN_INFERENCE, ModelConfig, default_llm
from .planner import Planner
from .referee import RefereeReport, Rollout, referee
from .taxonomy import Taxonomy
from .types import (
    CausalVerdict,
    ContrastPair,
    Diagnosis,
    FailureMode,
    Finding,
    ModeStatus,
    MutationPlan,
    Step,
    Trace,
)

__version__ = "1.1.0"

__all__ = [
    "GLM_OPEN_INFERENCE",
    "LLM",
    "BudgetExceeded",
    "CausalConfig",
    "CausalVerdict",
    "CertConfig",
    "CertReport",
    "Certifier",
    "Config",
    "ConfigError",
    "ContrastPair",
    "CostMeter",
    "Diagnosis",
    "FailureMode",
    "Fate",
    "Finding",
    "Glitchmap",
    "GlitchmapError",
    "Judge",
    "LLMError",
    "ModeStatus",
    "ModelConfig",
    "MutationPlan",
    "OpenRouterLLM",
    "Planner",
    "RefereeReport",
    "Rollout",
    "ScriptedLLM",
    "Step",
    "Taxonomy",
    "TaxonomyError",
    "Trace",
    "Triage",
    "build_pairs",
    "causal_check",
    "default_llm",
    "fate_card",
    "fate_of",
    "flip_rates",
    "forecast",
    "load_env_file",
    "referee",
    "regressions",
    "tier",
]
