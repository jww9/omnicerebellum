"""Conflict alerts only. No generation or verification pass is performed."""
from typing import Tuple


def compute_conflict_think_escalation(
    pi_rgb: float,
    pi_aux: float,
    surprise_score: float,
    thresh: float,
) -> Tuple[bool, float]:
    """Return an alert and tension score, without decoding a second answer."""
    conflict_score = float(pi_rgb) * float(pi_aux) * float(surprise_score)
    return bool(conflict_score > float(thresh)), conflict_score
