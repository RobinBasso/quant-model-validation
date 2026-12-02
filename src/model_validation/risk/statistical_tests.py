import numpy as np
from scipy.stats import chi2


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