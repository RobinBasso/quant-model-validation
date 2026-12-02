import numpy as np
import pytest

from model_validation.risk.backtesting import (
    exception_rate,
    identify_var_exceptions,
)


def test_identify_var_exceptions():
    returns = np.array([-0.01, -0.025, 0.005, -0.03])
    forecasts = np.array([0.02, 0.02, 0.02, 0.02])

    exceptions = identify_var_exceptions(returns, forecasts)

    np.testing.assert_array_equal(
        exceptions,
        np.array([False, True, False, True]),
    )


def test_return_equal_to_var_threshold_is_not_exception():
    returns = np.array([-0.02])
    forecasts = np.array([0.02])

    exceptions = identify_var_exceptions(returns, forecasts)

    np.testing.assert_array_equal(exceptions, np.array([False]))


def test_exception_rate():
    exceptions = np.array([False, True, False, True, False])

    assert exception_rate(exceptions) == pytest.approx(0.4)


def test_zero_exception_rate():
    exceptions = np.array([False, False, False])

    assert exception_rate(exceptions) == 0.0


def test_all_observations_are_exceptions():
    exceptions = np.array([True, True, True])

    assert exception_rate(exceptions) == 1.0


@pytest.mark.parametrize(
    "returns, forecasts",
    [
        ([], []),
        ([0.01, -0.02], [0.02]),
        ([[0.01, -0.02]], [0.02, 0.02]),
        ([0.01, np.nan], [0.02, 0.02]),
        ([0.01, -0.02], [0.02, np.inf]),
    ],
)
def test_invalid_backtesting_inputs(returns, forecasts):
    with pytest.raises(ValueError):
        identify_var_exceptions(returns, forecasts)


@pytest.mark.parametrize(
    "exceptions",
    [
        [],
        [[True, False]],
        [1, 0, 1],
    ],
)
def test_invalid_exception_rate_inputs(exceptions):
    with pytest.raises(ValueError):
        exception_rate(exceptions)