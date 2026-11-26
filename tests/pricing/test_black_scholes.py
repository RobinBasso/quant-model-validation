
import pytest

from model_validation.pricing.black_scholes import (
    black_scholes_greeks,
    black_scholes_price,
)


SPOT = 100.0
STRIKE = 100.0
MATURITY = 1.0
RATE = 0.05
VOLATILITY = 0.20


def test_reference_call_price():
    price = black_scholes_price(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "call"
    )

    assert price == pytest.approx(10.4505835722, abs=1e-8)


def test_reference_put_price():
    price = black_scholes_price(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "put"
    )

    assert price == pytest.approx(5.5735260223, abs=1e-8)


def test_put_call_parity():
    call = black_scholes_price(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "call"
    )

    put = black_scholes_price(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "put"
    )

    expected = SPOT - STRIKE * __import__("math").exp(
        -RATE * MATURITY
    )

    assert call - put == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(
    "option_type, expected",
    [
        ("call", 20.0),
        ("put", 0.0),
    ],
)
def test_option_value_at_expiry(option_type, expected):
    price = black_scholes_price(
        120.0, 100.0, 0.0, RATE, VOLATILITY, option_type
    )

    assert price == pytest.approx(expected)


def test_zero_volatility_call_price():
    price = black_scholes_price(
        100.0, 95.0, 1.0, RATE, 0.0, "call"
    )

    expected = 100.0 - 95.0 * __import__("math").exp(-RATE)

    assert price == pytest.approx(expected)


def test_zero_volatility_put_price():
    price = black_scholes_price(
        100.0, 105.0, 1.0, RATE, 0.0, "put"
    )

    expected = max(
        105.0 * __import__("math").exp(-RATE) - 100.0,
        0.0,
    )

    assert price == pytest.approx(expected)


@pytest.mark.parametrize(
    "spot, strike, maturity, rate, volatility",
    [
        (-100.0, 100.0, 1.0, 0.05, 0.2),
        (100.0, 0.0, 1.0, 0.05, 0.2),
        (100.0, 100.0, -1.0, 0.05, 0.2),
        (100.0, 100.0, 1.0, 0.05, -0.2),
        (float("nan"), 100.0, 1.0, 0.05, 0.2),
    ],
)
def test_invalid_inputs(
    spot, strike, maturity, rate, volatility
):
    with pytest.raises(ValueError):
        black_scholes_price(
            spot, strike, maturity, rate, volatility, "call"
        )


def test_invalid_option_type():
    with pytest.raises(ValueError):
        black_scholes_price(
            SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "invalid"
        )


def test_call_and_put_price_are_positive():
    for option_type in ("call", "put"):
        price = black_scholes_price(
            SPOT, STRIKE, MATURITY, RATE, VOLATILITY, option_type
        )

        assert price > 0.0


def test_call_delta_put_delta_relationship():
    call = black_scholes_greeks(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "call"
    )

    put = black_scholes_greeks(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "put"
    )

    assert call["delta"] - put["delta"] == pytest.approx(1.0)


def test_call_put_gamma_and_vega_are_equal():
    call = black_scholes_greeks(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "call"
    )

    put = black_scholes_greeks(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "put"
    )

    assert call["gamma"] == pytest.approx(put["gamma"])
    assert call["vega"] == pytest.approx(put["vega"])


def test_rho_call_put_relationship():
    call = black_scholes_greeks(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "call"
    )

    put = black_scholes_greeks(
        SPOT, STRIKE, MATURITY, RATE, VOLATILITY, "put"
    )

    import math

    expected = STRIKE * MATURITY * math.exp(-RATE * MATURITY)

    assert call["rho"] - put["rho"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "maturity, volatility",
    [
        (0.0, 0.2),
        (1.0, 0.0),
    ],
)
def test_greeks_reject_boundary_conditions(maturity, volatility):
    with pytest.raises(ValueError):
        black_scholes_greeks(
            SPOT, STRIKE, maturity, RATE, volatility, "call"
        )
