"""Phase 12A detection quality benchmark infrastructure."""

from research.phase12a.schema import (
    COLLECTION_TARGETS,
    SCHEMA_VERSION,
    BenchmarkRecord,
    compute_text_hash,
    detect_near_duplicates,
    summarize_dataset_inventory,
    validate_record,
    validate_split_isolation,
)

__all__ = [
    "COLLECTION_TARGETS",
    "SCHEMA_VERSION",
    "BenchmarkRecord",
    "compute_text_hash",
    "detect_near_duplicates",
    "summarize_dataset_inventory",
    "validate_record",
    "validate_split_isolation",
]
