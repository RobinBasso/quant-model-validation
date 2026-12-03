
import numpy as np
import pandas as pd

from model_validation.risk.backtesting import (
    exception_rate,
    identify_var_exceptions,
)
from model_validation.risk.statistical_tests import (
    christoffersen_test,
    kupiec_test,
)
from model_validation.risk.var_models import (
    gaussian_var,
    historical_var,
)


def generate_gaussian_returns(
    n_observations=5000,
    mean=0.0,
    volatility=0.01,
    seed=42,
):
    """Generate IID Gaussian returns."""
    rng = np.random.default_rng(seed)
    return rng.normal(
        loc=mean,
        scale=volatility,
        size=n_observations,
    )


def generate_student_t_returns(
    n_observations=5000,
    degrees_of_freedom=5,
    mean=0.0,
    volatility=0.01,
    seed=42,
):
    """Generate standardized Student-t returns with finite variance."""
    if degrees_of_freedom <= 2:
        raise ValueError("Degrees of freedom must exceed 2.")

    rng = np.random.default_rng(seed)
    innovations = rng.standard_t(
        df=degrees_of_freedom,
        size=n_observations,
    )

    innovations *= np.sqrt(
        (degrees_of_freedom - 2) / degrees_of_freedom
    )

    return mean + volatility * innovations


def generate_garch_returns(
    n_observations=5000,
    mean=0.0,
    omega=0.000002,
    alpha=0.08,
    beta=0.90,
    seed=42,
):
    """Generate Gaussian GARCH(1,1) returns."""
    if omega <= 0:
        raise ValueError("omega must be positive.")

    if alpha < 0 or beta < 0 or alpha + beta >= 1:
        raise ValueError(
            "Require alpha >= 0, beta >= 0 and alpha + beta < 1."
        )

    rng = np.random.default_rng(seed)
    innovations = rng.standard_normal(n_observations)

    conditional_variances = np.empty(n_observations)
    returns = np.empty(n_observations)

    unconditional_variance = omega / (1.0 - alpha - beta)
    conditional_variances[0] = unconditional_variance

    for index in range(n_observations):
        if index > 0:
            conditional_variances[index] = (
                omega
                + alpha * (returns[index - 1] - mean) ** 2
                + beta * conditional_variances[index - 1]
            )

        returns[index] = (
            mean
            + np.sqrt(conditional_variances[index]) * innovations[index]
        )

    return returns


def rolling_var_forecasts(
    returns,
    window_size=1000,
    confidence_level=0.99,
):
    """
    Generate one-step-ahead rolling Gaussian and historical VaR forecasts.

    Each forecast uses only observations preceding the return being tested.
    """
    values = np.asarray(returns, dtype=float)

    if values.ndim != 1:
        raise ValueError("Returns must be a one-dimensional array.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Returns must contain only finite values.")

    if (
        isinstance(window_size, (bool, np.bool_))
        or not isinstance(window_size, (int, np.integer))
        or window_size < 2
    ):
        raise ValueError("window_size must be an integer of at least 2.")

    if window_size >= len(values):
        raise ValueError(
            "window_size must be smaller than the number of returns."
        )

    forecast_indices = np.arange(window_size, len(values))

    gaussian_forecasts = np.empty(len(forecast_indices))
    historical_forecasts = np.empty(len(forecast_indices))

    for output_index, observation_index in enumerate(forecast_indices):
        estimation_window = values[
            observation_index - window_size : observation_index
        ]

        gaussian_forecasts[output_index] = gaussian_var(
            estimation_window,
            confidence_level,
        )

        historical_forecasts[output_index] = historical_var(
            estimation_window,
            confidence_level,
        )

    return pd.DataFrame(
        {
            "realized_return": values[forecast_indices],
            "gaussian_var": gaussian_forecasts,
            "historical_var": historical_forecasts,
        },
        index=pd.Index(
            forecast_indices,
            name="observation_index",
        ),
    )


def run_var_backtesting_experiment(
    n_observations: int = 5000,
    window_size: int = 1000,
    confidence_level: float = 0.99,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare rolling VaR models across synthetic return regimes."""

    regimes = {
        "gaussian": generate_gaussian_returns(
            n_observations=n_observations,
            seed=seed,
        ),
        "student_t": generate_student_t_returns(
            n_observations=n_observations,
            seed=seed,
        ),
        "garch": generate_garch_returns(
            n_observations=n_observations,
            seed=seed,
        ),
    }

    results = []

    for regime_name, returns in regimes.items():
        forecasts = rolling_var_forecasts(
            returns=returns,
            window_size=window_size,
            confidence_level=confidence_level,
        )

        for model_name in ("gaussian_var", "historical_var"):
            exceptions = identify_var_exceptions(
                realized_returns=forecasts["realized_return"].to_numpy(),
                var_forecasts=forecasts[model_name].to_numpy(),
            )

            kupiec = kupiec_test(
                exceptions=exceptions,
                confidence_level=confidence_level,
            )

            christoffersen = christoffersen_test(
                exceptions=exceptions,
                confidence_level=confidence_level,
            )

            results.append(
                {
                    "regime": regime_name,
                    "model": model_name,
                    "n_observations": len(exceptions),
                    "n_exceptions": int(np.sum(exceptions)),
                    "expected_exception_rate": 1.0 - confidence_level,
                    "observed_exception_rate": exception_rate(exceptions),
                    "kupiec_lr": kupiec["lr_statistic"],
                    "kupiec_p_value": kupiec["p_value"],
                    "kupiec_reject": kupiec["reject_null"],
                    "independence_lr": christoffersen[
                        "lr_independence"
                    ],
                    "independence_p_value": christoffersen[
                        "independence_p_value"
                    ],
                    "independence_reject": christoffersen[
                        "reject_independence"
                    ],
                    "conditional_coverage_lr": christoffersen[
                        "lr_conditional_coverage"
                    ],
                    "conditional_coverage_p_value": christoffersen[
                        "conditional_coverage_p_value"
                    ],
                    "conditional_coverage_reject": christoffersen[
                        "reject_conditional_coverage"
                    ],
                }
            )

    return pd.DataFrame(results)


def main():
    """Run and save the VaR backtesting experiment."""

    from pathlib import Path

    results = run_var_backtesting_experiment()

    output_path = (
        Path(__file__).resolve().parents[3]
        / "reports"
        / "validation_results"
        / "var_backtesting.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    print(results.to_string(index=False))
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()