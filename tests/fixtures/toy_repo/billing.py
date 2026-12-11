"""Toy billing module used as a Phase 1 bug-fix fixture."""


def apply_discount(price: float, percent: float) -> float:
    """Apply a percentage discount (0-100) to `price`, rounded to 2 decimals."""
    if price < 0:
        raise ValueError("price must be non-negative")
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    # PLANTED BUG: subtracts flat `percent` instead of percentage of `price`.
    return round(price - percent, 2)
