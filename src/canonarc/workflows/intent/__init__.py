"""Layer 3 situated intent compilation, LLM synthesis, projection, and rendering."""

from __future__ import annotations

from .adapter import (
    DEFAULT_SITUATED_SECTION_HEADER,
    SituatedPromptAdapter,
    format_situated_block,
)
from .digest import build_situated_digest
from .projection import apply_intent_to_context
from .synthesizer import (
    IntentSynthesisMode,
    IntentSynthesizer,
    LLMIntentSynthesizer,
    build_intent_synthesis_prompt,
)

__all__ = [
    "DEFAULT_SITUATED_SECTION_HEADER",
    "IntentSynthesisMode",
    "IntentSynthesizer",
    "LLMIntentSynthesizer",
    "SituatedPromptAdapter",
    "apply_intent_to_context",
    "build_intent_synthesis_prompt",
    "build_situated_digest",
    "format_situated_block",
]
