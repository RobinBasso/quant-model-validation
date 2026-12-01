
import numpy as np
import pytest
from scipy.stats import norm

from model_validation.risk.var_models import (
    gaussian_var,
    historical_var,
)


@pytest.fixture
def sample_returns():
    return np.array(
        [-0.04, -0.02, -0.01, 0.00, 0.005,
         0.01, 0.015, 0.02, 0.025, 0.03]
    )


def test_historical_var_matches_empirical_quantile(sample_returns):
    confidence_level = 0.90

    expected = -np.quantile(
        sample_returns,
        1.0 - confidence_level,
        method="linear",
    )

    result = historical_var(sample_returns, confidence_level)

    assert result == pytest.approx(expected)


def test_gaussian_var_matches_normal_formula(sample_returns):
    confidence_level = 0.99

    mean = np.mean(sample_returns)
    volatility = np.std(sample_returns, ddof=1)
    quantile = norm.ppf(1.0 - confidence_level)

    expected = -(mean + volatility * quantile)

    result = gaussian_var(sample_returns, confidence_level)

    assert result == pytest.approx(expected)


def test_default_confidence_level_is_99_percent(sample_returns):
    assert historical_var(sample_returns) == historical_var(
        sample_returns, 0.99
    )

    assert gaussian_var(sample_returns) == gaussian_var(
        sample_returns, 0.99
    )


@pytest.mark.parametrize(
    "confidence_level",
    [0.50, 0.0, 1.0, -0.1, 1.1, float("nan"), float("inf"), True, None, "0.99"],
)
def test_invalid_confidence_level_is_rejected(
    sample_returns, confidence_level
):
    with pytest.raises(ValueError):
        historical_var(sample_returns, confidence_level)

    with pytest.raises(ValueError):
        gaussian_var(sample_returns, confidence_level)


@pytest.mark.parametrize(
    "returns",
    [
        [],
        [0.01],
        [[0.01, -0.02], [0.03, -0.01]],
        [0.01, float("nan")],
        [0.01, float("inf")],
    ],
)
def test_invalid_returns_are_rejected(returns):
    with pytest.raises(ValueError):
        historical_var(returns)

    with pytest.raises(ValueError):
        gaussian_var(returns)


def test_zero_volatility_gaussian_var():
    returns = np.array([0.01, 0.01, 0.01, 0.01])

    result = gaussian_var(returns, 0.99)

    assert result == pytest.approx(-0.01)


def test_historical_var_can_be_negative():
    returns = np.array([0.01, 0.02, 0.03, 0.04])

    result = historical_var(returns, 0.95)

    assert result < 0.0
