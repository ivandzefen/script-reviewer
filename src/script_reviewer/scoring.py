"""Pure normalization and blending math for 0.0-1.0 criterion scores."""

from __future__ import annotations


def clamp01(value: float) -> float:
    """Clamp a floating-point value into [0.0, 1.0]."""
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def band_score(value: float, low: float, high: float, tolerance: float) -> float:
    """Return 1.0 inside [low, high], decaying linearly to 0.0 over tolerance."""
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if low > high:
        raise ValueError("low must be <= high")
    if low <= value <= high:
        return 1.0
    distance = (low - value) if value < low else (value - high)
    return clamp01(1.0 - (distance / tolerance))


def upper_bound_score(value: float, target: float, tolerance: float) -> float:
    """Return 1.0 when value <= target, decaying linearly to 0.0 over tolerance above target."""
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if value <= target:
        return 1.0
    return clamp01(1.0 - ((value - target) / tolerance))


def lower_bound_score(value: float, target: float, tolerance: float) -> float:
    """Return 1.0 when value >= target, decaying linearly to 0.0 over tolerance below target."""
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if value >= target:
        return 1.0
    return clamp01(1.0 - ((target - value) / tolerance))


def likert_to_unit(rating: int) -> float:
    """Map a 1-5 Likert integer rating linearly to [0.0, 1.0]."""
    return clamp01((rating - 1) / 4.0)


def weighted_blend(pairs: list[tuple[float, float]]) -> float:
    """Compute weighted mean of (score, weight) pairs, clamped to [0.0, 1.0]."""
    total_weight = sum(weight for _, weight in pairs if weight > 0.0)
    if total_weight <= 0.0:
        raise ValueError("weighted_blend requires at least one positive weight")
    weighted_sum = sum(score * weight for score, weight in pairs if weight > 0.0)
    return clamp01(weighted_sum / total_weight)


def mean_or_none(values: list[float]) -> float | None:
    """Return arithmetic mean of non-empty list, else None."""
    if not values:
        return None
    return clamp01(sum(values) / len(values))
