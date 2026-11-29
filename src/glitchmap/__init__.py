"""GLITCHMAP — certified, contrastive, online failure taxonomies for optimizing LLM programs."""

from .causal import CausalConfig, causal_check
from .certify import CertConfig, Certifier, CertReport
from .contrast import build_pairs
from .engine import Config, Glitchmap
from .judge import Judge, Triage
from .llm import CostMeter, OpenRouterLLM, ScriptedLLM, load_env_file
from .planner import Planner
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

__version__ = "0.1.0"

__all__ = [
    "CausalConfig", "CausalVerdict", "CertConfig", "CertReport", "Certifier", "Config", "ContrastPair", "CostMeter",
    "Diagnosis", "FailureMode", "Finding", "Glitchmap", "Judge", "ModeStatus", "MutationPlan", "OpenRouterLLM",
    "Planner", "ScriptedLLM", "Step", "Taxonomy", "Trace", "Triage", "build_pairs", "causal_check", "load_env_file",
]
