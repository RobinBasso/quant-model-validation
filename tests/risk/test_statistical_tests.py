import numpy as np
import pytest
from scipy.stats import chi2

from model_validation.risk.statistical_tests import (
    christoffersen_test,
    kupiec_test,
)


def test_kupiec_expected_exception_rate():
    exceptions = np.array([False] * 990 + [True] * 10)

    result = kupiec_test(exceptions, confidence_level=0.99)

    assert result["expected_exception_rate"] == pytest.approx(0.01)
    assert result["observed_exception_rate"] == pytest.approx(0.01)
    assert result["n_observations"] == 1000.0
    assert result["n_exceptions"] == 10.0


def test_kupiec_statistic_is_zero_when_observed_rate_matches_expected():
    exceptions = np.array([False] * 990 + [True] * 10)

    result = kupiec_test(exceptions, confidence_level=0.99)

    assert result["lr_statistic"] == pytest.approx(0.0, abs=1e-12)
    assert result["p_value"] == pytest.approx(1.0)
    assert result["reject_null"] is False


def test_kupiec_statistic_matches_independent_calculation():
    exceptions = np.array([False] * 95 + [True] * 5)

    result = kupiec_test(exceptions, confidence_level=0.99)

    n = len(exceptions)
    x = int(np.sum(exceptions))
    p = 0.01
    observed_rate = x / n

    log_likelihood_null = (
        (n - x) * np.log(1 - p) + x * np.log(p)
    )
    log_likelihood_alternative = (
        (n - x) * np.log(1 - observed_rate)
        + x * np.log(observed_rate)
    )

    expected_lr = -2 * (
        log_likelihood_null - log_likelihood_alternative
    )
    expected_p_value = chi2.sf(expected_lr, df=1)

    assert result["lr_statistic"] == pytest.approx(expected_lr)
    assert result["p_value"] == pytest.approx(expected_p_value)


def test_kupiec_rejects_excessive_exception_rate():
    exceptions = np.array([False] * 90 + [True] * 10)

    result = kupiec_test(exceptions, confidence_level=0.99)

    assert result["observed_exception_rate"] == pytest.approx(0.10)
    assert result["p_value"] < 0.05
    assert result["reject_null"] is True


def test_kupiec_handles_zero_exceptions():
    exceptions = np.zeros(100, dtype=bool)

    result = kupiec_test(exceptions, confidence_level=0.99)

    assert result["n_exceptions"] == 0.0
    assert result["observed_exception_rate"] == 0.0
    assert np.isfinite(result["lr_statistic"])
    assert np.isfinite(result["p_value"])


def test_kupiec_handles_all_observations_as_exceptions():
    exceptions = np.ones(100, dtype=bool)

    result = kupiec_test(exceptions, confidence_level=0.99)

    assert result["n_exceptions"] == 100.0
    assert result["observed_exception_rate"] == 1.0
    assert np.isfinite(result["lr_statistic"])
    assert np.isfinite(result["p_value"])
    assert result["reject_null"] is True


def test_kupiec_respects_significance_level():
    exceptions = np.array([False] * 90 + [True] * 10)

    result = kupiec_test(
        exceptions,
        confidence_level=0.99,
        significance_level=0.01,
    )

    assert result["significance_level"] == pytest.approx(0.01)
    assert result["reject_null"] is True


@pytest.mark.parametrize(
    "exceptions",
    [
        [],
        [[True, False]],
        [1, 0, 1],
        [True, False, np.nan],
    ],
)
def test_kupiec_rejects_invalid_exceptions(exceptions):
    with pytest.raises(ValueError):
        kupiec_test(exceptions, confidence_level=0.99)


@pytest.mark.parametrize(
    "confidence_level",
    [
        0.5,
        0.0,
        1.0,
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        True,
        None,
        "0.99",
    ],
)
def test_kupiec_rejects_invalid_confidence_level(confidence_level):
    exceptions = np.array([False, True, False])

    with pytest.raises(ValueError):
        kupiec_test(exceptions, confidence_level=confidence_level)


@pytest.mark.parametrize(
    "significance_level",
    [
        0.0,
        1.0,
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        True,
        None,
        "0.05",
    ],
)
def test_kupiec_rejects_invalid_significance_level(significance_level):
    exceptions = np.array([False, True, False])

    with pytest.raises(ValueError):
        kupiec_test(
            exceptions,
            confidence_level=0.99,
            significance_level=significance_level,
        )


def test_transition_counts():
    exceptions = np.array(
        [False, False, True, False, True, True, False]
    )

    result = christoffersen_test(
        exceptions,
        confidence_level=0.95,
    )

    assert result["n00"] == 1
    assert result["n01"] == 2
    assert result["n10"] == 2
    assert result["n11"] == 1


def test_independent_sequence_has_equal_transition_probabilities():
    # One occurrence of each transition type.
    exceptions = np.array(
        [False, False, True, True, False]
    )

    result = christoffersen_test(
        exceptions,
        confidence_level=0.95,
    )

    assert result["pi0"] == pytest.approx(0.5)
    assert result["pi1"] == pytest.approx(0.5)
    assert result["lr_independence"] == pytest.approx(0.0)
    assert result["independence_p_value"] == pytest.approx(1.0)


def test_clustered_exceptions_increase_independence_statistic():
    exceptions = np.array(
        [False] * 50 + [True] * 10 + [False] * 40
    )

    result = christoffersen_test(
        exceptions,
        confidence_level=0.90,
    )

    assert result["pi1"] > result["pi0"]
    assert result["lr_independence"] > 0.0


def test_conditional_coverage_combines_two_statistics():
    exceptions = np.array(
        [False, False, True, False, True, True, False, False]
    )

    result = christoffersen_test(
        exceptions,
        confidence_level=0.95,
    )

    from model_validation.risk.statistical_tests import kupiec_test

    kupiec = kupiec_test(
        exceptions,
        confidence_level=0.95,
    )

    assert result["lr_conditional_coverage"] == pytest.approx(
        kupiec["lr_statistic"] + result["lr_independence"]
    )


@pytest.mark.parametrize(
    "exceptions",
    [
        [False],
        [],
        [[False, True], [True, False]],
        [0, 1, 0],
    ],
)
def test_invalid_exception_sequences_are_rejected(exceptions):
    with pytest.raises(ValueError):
        christoffersen_test(
            exceptions,
            confidence_level=0.95,
        )
