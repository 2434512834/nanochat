"""Excluded from promotion. Explicit diagnostic loads and exact resume stay available."""

# See docs/final_cleanup/pure_llm_diagnosis.md. IDs survive moves and renames.
EXCLUDED_IDS = frozenset({
    "f37c5d96f41a4b968a3c5457dbeef9e4",
    "2da7969e5ab64817ad5f66d2d4a07210",
})


def require_eligible(record):
    if record.get("checkpoint_id") in EXCLUDED_IDS:
        raise ValueError("Diagnostic-only D4 checkpoint is ineligible for promotion")
