"""Exceptions. Everything glitchmap raises on purpose derives from GlitchmapError."""


class GlitchmapError(Exception):
    """Base class for glitchmap errors."""


class ConfigError(GlitchmapError):
    """Missing or invalid configuration (no API key, unknown model preset, bad file)."""


class LLMError(GlitchmapError):
    """A model call failed for good: provider refusal, exhausted retries, or no valid structured reply."""


class BudgetExceeded(LLMError):
    """The provider refused for lack of credit / key limit (HTTP 402)."""


class TaxonomyError(GlitchmapError):
    """A taxonomy file is malformed or refers to unknown modes."""
