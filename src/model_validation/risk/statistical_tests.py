import numpy as np
from scipy.stats import chi2
from scipy.special import xlogy


def kupiec_test(
    exceptions: np.ndarray,
    confidence_level: float,
    significance_level: float = 0.05,
) -> dict[str, float | bool]:
    """
    Kupiec unconditional coverage test.

    H0: The observed exception probability equals 1 - confidence_level.
    """
    values = np.asarray(exceptions)

    if values.ndim != 1 or len(values) == 0:
        raise ValueError("Exceptions must be a non-empty one-dimensional array.")

    if values.dtype != np.bool_:
        raise ValueError("Exceptions must be a boolean array.")

    if (
        isinstance(confidence_level, (bool, np.bool_))
        or not isinstance(confidence_level, (int, float, np.integer, np.floating))
        or not np.isfinite(confidence_level)
        or not 0.5 < confidence_level < 1.0
    ):
        raise ValueError("Invalid confidence level.")

    if (
        isinstance(significance_level, (bool, np.bool_))
        or not isinstance(significance_level, (int, float, np.integer, np.floating))
        or not np.isfinite(significance_level)
        or not 0.0 < significance_level < 1.0
    ):
        raise ValueError("Invalid significance level.")

    n_observations = len(values)
    n_exceptions = int(np.sum(values))

    expected_probability = 1.0 - float(confidence_level)
    observed_probability = n_exceptions / n_observations

    # Log-likelihood under the null hypothesis.
    log_likelihood_null = (
        (n_observations - n_exceptions) * np.log1p(-expected_probability)
        + n_exceptions * np.log(expected_probability)
    )

    # Log-likelihood under the unrestricted alternative.
    if n_exceptions == 0 or n_exceptions == n_observations:
        log_likelihood_alternative = 0.0
    else:
        log_likelihood_alternative = (
            (n_observations - n_exceptions)
            * np.log1p(-observed_probability)
            + n_exceptions * np.log(observed_probability)
        )

    lr_statistic = max(
        0.0,
        -2.0 * (log_likelihood_null - log_likelihood_alternative),
    )

    p_value = float(chi2.sf(lr_statistic, df=1))

    return {
        "n_observations": float(n_observations),
        "n_exceptions": float(n_exceptions),
        "expected_exception_rate": expected_probability,
        "observed_exception_rate": observed_probability,
        "lr_statistic": lr_statistic,
        "p_value": p_value,
        "significance_level": float(significance_level),
        "reject_null": bool(p_value < significance_level),
    }


def christoffersen_test(
    exceptions,
    confidence_level,
    significance_level=0.05,
):
    """
    Test independence and conditional coverage of VaR exceptions.

    Returns transition counts, the independence likelihood-ratio
    statistic, and the conditional coverage likelihood-ratio statistic.
    """
    # Reuse Kupiec validation and unconditional coverage calculation.
    kupiec = kupiec_test(
        exceptions,
        confidence_level,
        significance_level,
    )

    values = np.asarray(exceptions)

    if len(values) < 2:
        raise ValueError("At least two observations are required.")

    # Count transitions between consecutive observations.
    previous = values[:-1]
    current = values[1:]

    n00 = int(np.sum((previous == False) & (current == False)))
    n01 = int(np.sum((previous == False) & (current == True)))
    n10 = int(np.sum((previous == True) & (current == False)))
    n11 = int(np.sum((previous == True) & (current == True)))

    # Transition probabilities under the unrestricted alternative.
    n0 = n00 + n01
    n1 = n10 + n11

    pi0 = n01 / n0 if n0 > 0 else None
    pi1 = n11 / n1 if n1 > 0 else None

    # Pooled exception probability under the independence null.
    total_transitions = n0 + n1
    total_exceptions = n01 + n11

    pi = total_exceptions / total_transitions

    # Bernoulli log-likelihood, safely handling zero counts.
    def log_likelihood(successes, failures, probability):
        return float(
            xlogy(successes, probability)
            + xlogy(failures, 1.0 - probability)
        )

    # Null hypothesis: exception probability is constant.
    log_likelihood_null = log_likelihood(
        total_exceptions,
        total_transitions - total_exceptions,
        pi,
    )

    # Alternative: exception probability depends on previous state.
    log_likelihood_alternative = (
        log_likelihood(n01, n00, pi0 if pi0 is not None else 0.0)
        if n0 > 0 else 0.0
    )

    if n1 > 0:
        log_likelihood_alternative += log_likelihood(
            n11,
            n10,
            pi1,
        )

    lr_independence = max(
        0.0,
        -2.0 * (
            log_likelihood_null - log_likelihood_alternative
        ),
    )

    independence_p_value = float(
        chi2.sf(lr_independence, df=1)
    )

    # Conditional coverage combines unconditional coverage
    # and independence.
    lr_conditional_coverage = (
        kupiec["lr_statistic"] + lr_independence
    )

    conditional_coverage_p_value = float(
        chi2.sf(lr_conditional_coverage, df=2)
    )

    alpha = float(significance_level)

    return {
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "pi0": pi0,
        "pi1": pi1,
        "lr_independence": lr_independence,
        "independence_p_value": independence_p_value,
        "reject_independence": bool(
            independence_p_value < alpha
        ),
        "lr_conditional_coverage": lr_conditional_coverage,
        "conditional_coverage_p_value": conditional_coverage_p_value,
        "reject_conditional_coverage": bool(
            conditional_coverage_p_value < alpha
        ),
    }
