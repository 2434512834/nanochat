"""Annotation labels only. Never emit these labels as chat control tokens."""

BEHAVIORS = (
    "answer",
    "clarify",
    "refuse",
    "partial_answer",
    "safe_alternative",
    "abstain",
    "correct_premise",
    "report_failure",
)
