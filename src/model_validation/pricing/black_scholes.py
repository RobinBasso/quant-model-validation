
from math import exp, isfinite, log, pi, sqrt
from typing import Literal

from scipy.special import ndtr


OptionType = Literal["call", "put"]


def _validate_inputs(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
) -> None:
    """Validate Black-Scholes model inputs."""

    values = {
        "spot": spot,
        "strike": strike,
        "maturity": maturity,
        "rate": rate,
        "volatility": volatility,
    }

    for name, value in values.items():
        if not isfinite(value):
            raise ValueError(f"{name} must be finite.")

    if spot <= 0:
        raise ValueError("spot must be strictly positive.")

    if strike <= 0:
        raise ValueError("strike must be strictly positive.")

    if maturity < 0:
        raise ValueError("maturity cannot be negative.")

    if volatility < 0:
        raise ValueError("volatility cannot be negative.")

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")


def _calculate_d1_d2(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
) -> tuple[float, float]:
    """Calculate the standard Black-Scholes d1 and d2 terms."""

    sqrt_t = sqrt(maturity)

    d1 = (
        log(spot / strike)
        + (rate + 0.5 * volatility**2) * maturity
    ) / (volatility * sqrt_t)

    d2 = d1 - volatility * sqrt_t

    return d1, d2


def black_scholes_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
) -> float:
    """Calculate the analytical Black-Scholes option price.

    Parameters
    ----------
    spot:
        Current underlying asset price.
    strike:
        Option strike price.
    maturity:
        Time to maturity in years.
    rate:
        Continuously compounded risk-free interest rate.
    volatility:
        Annualized volatility.
    option_type:
        Either 'call' or 'put'.

    Returns
    -------
    float
        European option price.
    """

    _validate_inputs(
        spot, strike, maturity, rate, volatility, option_type
    )

    discount_factor = exp(-rate * maturity)

    # At expiry, the option value equals its intrinsic value.
    if maturity == 0:
        if option_type == "call":
            return max(spot - strike, 0.0)

        return max(strike - spot, 0.0)

    # Deterministic underlying when volatility is zero.
    if volatility == 0:
        if option_type == "call":
            return max(spot - strike * discount_factor, 0.0)

        return max(strike * discount_factor - spot, 0.0)

    d1, d2 = _calculate_d1_d2(
        spot, strike, maturity, rate, volatility
    )

    if option_type == "call":
        return (
            spot * ndtr(d1)
            - strike * discount_factor * ndtr(d2)
        )

    return (
        strike * discount_factor * ndtr(-d2)
        - spot * ndtr(-d1)
    )


def black_scholes_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
) -> dict[str, float]:
    """Calculate analytical Black-Scholes Greeks.

    Vega and rho are expressed per unit change in volatility
    and interest rate, respectively.
    """

    _validate_inputs(
        spot, strike, maturity, rate, volatility, option_type
    )

    if maturity == 0 or volatility == 0:
        raise ValueError(
            "Greeks require strictly positive maturity "
            "and volatility."
        )

    d1, d2 = _calculate_d1_d2(
        spot, strike, maturity, rate, volatility
    )

    discount_factor = exp(-rate * maturity)

    pdf_d1 = exp(-0.5 * d1**2) / sqrt(2.0 * pi)

    gamma = pdf_d1 / (
        spot * volatility * sqrt(maturity)
    )

    vega = spot * pdf_d1 * sqrt(maturity)

    if option_type == "call":
        delta = ndtr(d1)

        rho = (
            strike
            * maturity
            * discount_factor
            * ndtr(d2)
        )

    else:
        delta = ndtr(d1) - 1.0

        rho = (
            -strike
            * maturity
            * discount_factor
            * ndtr(-d2)
        )

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "rho": float(rho),
    }
