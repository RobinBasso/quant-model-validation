
import numpy as np
import pytest

from model_validation.experiments.var_validation import (
    rolling_var_forecasts,
)


def test_rolling_forecast_count():
    returns = np.random.default_rng(42).normal(0, 0.01, 1500)

    forecasts = rolling_var_forecasts(returns, window_size=1000)

    assert len(forecasts) == 500


def test_forecast_indices_are_correct():
    returns = np.arange(10, dtype=float) / 100

    forecasts = rolling_var_forecasts(returns, window_size=5)

    assert forecasts.index.tolist() == [5, 6, 7, 8, 9]


def test_realized_returns_are_aligned():
    returns = np.arange(10, dtype=float) / 100

    forecasts = rolling_var_forecasts(returns, window_size=5)

    np.testing.assert_array_equal(
        forecasts["realized_return"].to_numpy(),
        returns[5:],
    )


def test_forecast_uses_only_previous_observations():
    returns = np.array(
        [0.01, -0.02, 0.005, -0.01, 0.015, -0.03, 0.02]
    )

    forecasts = rolling_var_forecasts(
        returns,
        window_size=5,
        confidence_level=0.80,
    )

    # The first forecast must use returns[0:5], not returns[5].
    from model_validation.risk.var_models import (
        gaussian_var,
        historical_var,
    )

    assert forecasts.iloc[0]["gaussian_var"] == pytest.approx(
        gaussian_var(returns[:5], 0.80)
    )

    assert forecasts.iloc[0]["historical_var"] == pytest.approx(
        historical_var(returns[:5], 0.80)
    )


def test_future_returns_do_not_change_previous_forecasts():
    returns = np.random.default_rng(42).normal(0, 0.01, 20)

    original = rolling_var_forecasts(returns, window_size=5)

    modified_returns = returns.copy()
    modified_returns[10:] = 100.0

    modified = rolling_var_forecasts(
        modified_returns,
        window_size=5,
    )

    np.testing.assert_array_equal(
        original.loc[:9, ["gaussian_var", "historical_var"]].to_numpy(),
        modified.loc[:9, ["gaussian_var", "historical_var"]].to_numpy(),
    )


@pytest.mark.parametrize(
    "returns, window_size",
    [
        (np.array([[0.01, 0.02], [0.03, 0.04]]), 2),
        (np.array([0.01, np.nan, 0.02]), 2),
        (np.array([0.01, np.inf, 0.02]), 2),
        (np.array([0.01, 0.02]), 2),
        (np.array([0.01, 0.02, 0.03]), 1),
        (np.array([0.01, 0.02, 0.03]), 3),
        (np.array([0.01, 0.02, 0.03]), 2.5),
        (np.array([0.01, 0.02, 0.03]), True),
    ],
)
def test_invalid_inputs_raise_value_error(returns, window_size):
    with pytest.raises(ValueError):
        rolling_var_forecasts(returns, window_size=window_size)


@pytest.mark.parametrize("confidence_level", [0.5, 1.0, 0.0, -0.1, np.nan])
def test_invalid_confidence_level_raises_value_error(confidence_level):
    returns = np.random.default_rng(42).normal(0, 0.01, 20)

    with pytest.raises(ValueError):
        rolling_var_forecasts(
            returns,
            window_size=5,
            confidence_level=confidence_level,
        )
