from __future__ import annotations

from typing import Any

from ..policy import WorldPolicy
from ..workflows.extraction import (
    ContextRenderer,
    ExtractionConfig,
    ExtractionSchemaOptions,
    PromptAdapter,
    build_extraction_schema,
)


class BasePromptAdapter:
    """Default ``extraction_schema`` implementation shared by built-in adapters."""

    schema_options: ExtractionSchemaOptions = ExtractionSchemaOptions()

    def extraction_schema(self, config: WorldPolicy) -> dict[str, Any]:
        extraction = ExtractionConfig(schema=self.schema_options)
        return build_extraction_schema(config.graph, extraction)


__all__ = ["BasePromptAdapter", "ContextRenderer", "PromptAdapter"]
