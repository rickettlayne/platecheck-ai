"""Combine the appearance prediction and weight status into PASS / REVIEW / NOT READY."""

from __future__ import annotations

from dataclasses import dataclass, field

PASS, REVIEW, NOT_READY = "PASS", "REVIEW", "NOT READY"


@dataclass
class Decision:
    """The overall result and the plain-language reasons behind it."""
    status: str
    reasons: list[str] = field(default_factory=list)


def decide(appearance_label: str | None, acceptable_score: float | None,
           threshold: float | None, weight_status: str | None,
           weight_confirmed: bool, positive_class: str = "acceptable",
           model_error: str | None = None) -> Decision:
    """Apply the specification's rule; anything missing blocks PASS.

    PASS needs an acceptable prediction at or above the frozen threshold AND a
    weight WITHIN RANGE of owner-confirmed limits. A missing model or settings is
    NOT READY. A skipped weight can never pass, so it is REVIEW.
    """
    if model_error or appearance_label is None or acceptable_score is None or threshold is None:
        return Decision(NOT_READY, [model_error or "Model not trained"])
    if not weight_confirmed:
        return Decision(NOT_READY, ["Weight standards are not owner-confirmed."])
    reasons = []
    if appearance_label != positive_class or acceptable_score < threshold:
        reasons.append(f"Appearance flagged for review (acceptable score "
                       f"{acceptable_score:.2f} is below the {threshold:.2f} threshold).")
    if weight_status == "SKIPPED" or weight_status is None:
        reasons.append("Portion weight was not checked.")
    elif weight_status != "WITHIN RANGE":
        reasons.append(f"Weight is {weight_status.lower()}.")
    if reasons:
        return Decision(REVIEW, reasons)
    return Decision(PASS, [f"Appearance acceptable (score {acceptable_score:.2f}, "
                           f"threshold {threshold:.2f}).", "Weight within range."])
