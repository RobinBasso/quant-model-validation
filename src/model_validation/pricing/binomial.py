from __future__ import annotations

from typing import Literal

import numpy as np


OptionType = Literal["call", "put"]


def binomial_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
    steps: int,
) -> float:
    """
    Price a European option using the Cox-Ross-Rubinstein binomial model.

    Parameters
    ----------
    spot : float
        Current underlying asset price.
    strike : float
        Option strike price.
    maturity : float
        Time to maturity in years.
    rate : float
        Continuously compounded risk-free interest rate.
    volatility : float
        Annualized volatility.
    option_type : {"call", "put"}
        Option type.
    steps : int
        Number of binomial time steps.

    Returns
    -------
    float
        European option price.

    Notes
    -----
    The implementation uses backward induction and stores only one
    layer of option values at a time.

    The CRR risk-neutral probability must lie in [0, 1].
    """
    inputs = {
        "spot": spot,
        "strike": strike,
        "maturity": maturity,
        "rate": rate,
        "volatility": volatility,
    }

    for name, value in inputs.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    if spot <= 0.0:
        raise ValueError("spot must be strictly positive.")

    if strike <= 0.0:
        raise ValueError("strike must be strictly positive.")

    if maturity < 0.0:
        raise ValueError("maturity must be non-negative.")

    if volatility < 0.0:
        raise ValueError("volatility must be non-negative.")

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")

    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise ValueError("steps must be a positive integer.")

    if steps < 1:
        raise ValueError("steps must be a positive integer.")

    # Boundary case: option has already expired.
    if maturity == 0.0:
        if option_type == "call":
            return float(max(spot - strike, 0.0))
        return float(max(strike - spot, 0.0))

    # Boundary case: deterministic underlying price.
    if volatility == 0.0:
        discounted_strike = strike * np.exp(-rate * maturity)

        if option_type == "call":
            return float(max(spot - discounted_strike, 0.0))

        return float(max(discounted_strike - spot, 0.0))

    dt = maturity / steps

    up_factor = np.exp(volatility * np.sqrt(dt))
    down_factor = 1.0 / up_factor

    discount_factor = np.exp(-rate * dt)

    risk_neutral_probability = (
        np.exp(rate * dt) - down_factor
    ) / (up_factor - down_factor)

    if not 0.0 <= risk_neutral_probability <= 1.0:
        raise ValueError(
            "Invalid CRR risk-neutral probability. "
            "Increase steps or review the model parameters."
        )

    # Underlying prices at maturity.
    up_moves = np.arange(steps + 1)

    terminal_prices = (
        spot
        * up_factor**up_moves
        * down_factor ** (steps - up_moves)
    )

    # Option payoff at maturity.
    if option_type == "call":
        option_values = np.maximum(terminal_prices - strike, 0.0)
    else:
        option_values = np.maximum(strike - terminal_prices, 0.0)

    # Backward induction.
    for level in range(steps - 1, -1, -1):
        option_values = discount_factor * (
            risk_neutral_probability * option_values[1 : level + 2]
            + (1.0 - risk_neutral_probability)
            * option_values[: level + 1]
        )

    return float(option_values[0])