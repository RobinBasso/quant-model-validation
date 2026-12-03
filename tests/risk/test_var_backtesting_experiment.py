import numpy as np
import pandas as pd
import pytest

from model_validation.experiments.var_validation import (
    run_var_backtesting_experiment,
)


def test_experiment_returns_six_model_regime_combinations():
    results = run_var_backtesting_experiment(
        n_observations=500,
        window_size=200,
    )

    assert len(results) == 6

    assert set(results["regime"]) == {
        "gaussian",
        "student_t",
        "garch",
    }

    assert set(results["model"]) == {
        "gaussian_var",
        "historical_var",
    }


def test_experiment_returns_expected_columns():
    results = run_var_backtesting_experiment(
        n_observations=500,
        window_size=200,
    )

    expected_columns = {
        "regime",
        "model",
        "n_observations",
        "n_exceptions",
        "expected_exception_rate",
        "observed_exception_rate",
        "kupiec_lr",
        "kupiec_p_value",
        "kupiec_reject",
        "independence_lr",
        "independence_p_value",
        "independence_reject",
        "conditional_coverage_lr",
        "conditional_coverage_p_value",
        "conditional_coverage_reject",
    }

    assert set(results.columns) == expected_columns


def test_experiment_uses_only_out_of_sample_observations():
    results = run_var_backtesting_experiment(
        n_observations=500,
        window_size=200,
    )

    assert (results["n_observations"] == 300).all()


def test_exception_rates_are_consistent():
    results = run_var_backtesting_experiment(
        n_observations=500,
        window_size=200,
    )

    calculated_rates = (
        results["n_exceptions"] / results["n_observations"]
    )

    np.testing.assert_allclose(
        results["observed_exception_rate"],
        calculated_rates,
    )

    assert (results["n_exceptions"] >= 0).all()
    assert (
        results["n_exceptions"] <= results["n_observations"]
    ).all()


def test_experiment_is_reproducible():
    first = run_var_backtesting_experiment(
        n_observations=500,
        window_size=200,
        seed=123,
    )

    second = run_var_backtesting_experiment(
        n_observations=500,
        window_size=200,
        seed=123,
    )

    pd.testing.assert_frame_equal(first, second)


def test_experiment_rejects_invalid_window_size():
    with pytest.raises(ValueError):
        run_var_backtesting_experiment(
            n_observations=100,
            window_size=100,
        )

    with pytest.raises(ValueError):
        run_var_backtesting_experiment(
            n_observations=100,
            window_size=1,
        )