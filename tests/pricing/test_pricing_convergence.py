import numpy as np
import pytest

from model_validation.experiments.pricing_convergence import (
    build_pricing_convergence_table,
)


def test_convergence_experiment_returns_expected_scenarios():
    results = build_pricing_convergence_table()

    # 6 option scenarios x 8 step counts.
    assert len(results) == 48

    assert results["moneyness"].nunique() == 3
    assert results["option_type"].nunique() == 2
    assert results["steps"].nunique() == 8

    assert not results.duplicated(
        subset=["moneyness", "option_type", "strike", "steps"]
    ).any()


def test_convergence_errors_are_finite_and_non_negative():
    results = build_pricing_convergence_table()

    assert np.isfinite(results["absolute_error"]).all()
    assert np.isfinite(results["relative_error"]).all()

    assert (results["absolute_error"] >= 0.0).all()
    assert (results["relative_error"] >= 0.0).all()


def test_final_error_is_lower_than_initial_error_for_each_scenario():
    results = build_pricing_convergence_table()

    for _, scenario in results.groupby(
        ["moneyness", "option_type", "strike"]
    ):
        scenario = scenario.sort_values("steps")

        initial_error = scenario.iloc[0]["absolute_error"]
        final_error = scenario.iloc[-1]["absolute_error"]

        assert final_error < initial_error


def test_empty_step_counts_are_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        build_pricing_convergence_table(step_counts=())


@pytest.mark.parametrize("step_counts", [(0,), (-1,), (1.5,), (True,)])
def test_invalid_step_counts_are_rejected(step_counts):
    with pytest.raises(ValueError, match="positive integers"):
        build_pricing_convergence_table(step_counts=step_counts)