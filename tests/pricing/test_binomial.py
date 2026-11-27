import numpy as np
import pytest

from model_validation.pricing.binomial import binomial_price
from model_validation.pricing.black_scholes import black_scholes_price


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_binomial_converges_to_black_scholes(option_type):
    parameters = {
        "spot": 100.0,
        "strike": 100.0,
        "maturity": 1.0,
        "rate": 0.05,
        "volatility": 0.20,
        "option_type": option_type,
    }

    reference_price = black_scholes_price(**parameters)

    binomial_value = binomial_price(**parameters, steps=2000)

    assert binomial_value == pytest.approx(
        reference_price,
        abs=0.03,
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_binomial_put_call_parity(option_type):
    common = {
        "spot": 100.0,
        "strike": 105.0,
        "maturity": 1.0,
        "rate": 0.03,
        "volatility": 0.25,
        "steps": 1000,
    }

    call_price = binomial_price(**common, option_type="call")
    put_price = binomial_price(**common, option_type="put")

    expected_difference = (
        common["spot"]
        - common["strike"] * np.exp(-common["rate"] * common["maturity"])
    )

    assert call_price - put_price == pytest.approx(
        expected_difference,
        abs=1e-10,
    )


def test_binomial_call_at_expiry():
    price = binomial_price(
        spot=110.0,
        strike=100.0,
        maturity=0.0,
        rate=0.05,
        volatility=0.20,
        option_type="call",
        steps=100,
    )

    assert price == pytest.approx(10.0)


def test_binomial_put_at_expiry():
    price = binomial_price(
        spot=90.0,
        strike=100.0,
        maturity=0.0,
        rate=0.05,
        volatility=0.20,
        option_type="put",
        steps=100,
    )

    assert price == pytest.approx(10.0)


def test_binomial_zero_volatility_call():
    price = binomial_price(
        spot=100.0,
        strike=95.0,
        maturity=1.0,
        rate=0.05,
        volatility=0.0,
        option_type="call",
        steps=100,
    )

    expected = 100.0 - 95.0 * np.exp(-0.05)

    assert price == pytest.approx(expected)


def test_binomial_zero_volatility_put():
    price = binomial_price(
        spot=90.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        volatility=0.0,
        option_type="put",
        steps=100,
    )

    expected = 100.0 * np.exp(-0.05) - 90.0

    assert price == pytest.approx(expected)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("spot", 0.0),
        ("strike", 0.0),
        ("maturity", -1.0),
        ("volatility", -0.1),
        ("spot", np.nan),
        ("strike", np.inf),
        ("rate", np.nan),
        ("volatility", np.inf),
    ],
)
def test_binomial_rejects_invalid_parameters(parameter, value):
    parameters = {
        "spot": 100.0,
        "strike": 100.0,
        "maturity": 1.0,
        "rate": 0.05,
        "volatility": 0.20,
        "option_type": "call",
        "steps": 100,
    }

    parameters[parameter] = value

    with pytest.raises(ValueError):
        binomial_price(**parameters)


@pytest.mark.parametrize("steps", [0, -1, 1.5, True])
def test_binomial_rejects_invalid_steps(steps):
    with pytest.raises(ValueError):
        binomial_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            rate=0.05,
            volatility=0.20,
            option_type="call",
            steps=steps,
        )


def test_binomial_rejects_invalid_option_type():
    with pytest.raises(ValueError):
        binomial_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            rate=0.05,
            volatility=0.20,
            option_type="straddle",
            steps=100,
        )


def test_binomial_rejects_invalid_risk_neutral_probability():
    with pytest.raises(ValueError, match="risk-neutral probability"):
        binomial_price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            rate=0.50,
            volatility=0.01,
            option_type="call",
            steps=1,
        )