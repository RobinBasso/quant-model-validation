from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model_validation.experiments.pricing_convergence import (
    build_pricing_convergence_table,
)
from model_validation.experiments.var_validation import (
    run_var_backtesting_experiment,
)


def _validate_columns(
    data: pd.DataFrame,
    required_columns: set[str],
) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = required_columns.difference(data.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if data.empty:
        raise ValueError("Input DataFrame cannot be empty.")


def plot_pricing_convergence(
    results: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot CRR pricing errors against the number of time steps."""

    _validate_columns(
        results,
        {
            "moneyness",
            "option_type",
            "steps",
            "absolute_error",
        },
    )

    steps = results["steps"].to_numpy(dtype=float)
    errors = results["absolute_error"].to_numpy(dtype=float)

    if not np.isfinite(steps).all() or not np.isfinite(errors).all():
        raise ValueError("Steps and errors must be finite.")

    if np.any(steps <= 0) or np.any(errors <= 0):
        raise ValueError("Steps and errors must be strictly positive.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    for (moneyness, option_type), group in results.groupby(
        ["moneyness", "option_type"]
    ):
        group = group.sort_values("steps")
        is_put = option_type == "put"

        ax.loglog(
            group["steps"],
            group["absolute_error"],
            marker="o",
            linestyle="--" if is_put else "-",
            linewidth=2.2 if is_put else 1.5,
            markersize=5,
            zorder=3 if is_put else 2,
            label=f"{moneyness} {option_type}",
        )

    ax.set_title("CRR Binomial Pricing Convergence")
    ax.set_xlabel("Number of time steps")
    ax.set_ylabel("Absolute pricing error")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(title="Option scenario")
    fig.tight_layout()

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_var_backtesting(
    results: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Compare observed VaR exception rates across synthetic regimes."""

    _validate_columns(
        results,
        {
            "regime",
            "model",
            "expected_exception_rate",
            "observed_exception_rate",
            "kupiec_reject",
        },
    )

    rates = results[
        ["expected_exception_rate", "observed_exception_rate"]
    ].to_numpy(dtype=float)

    if not np.isfinite(rates).all():
        raise ValueError("Exception rates must be finite.")

    if np.any(rates < 0) or np.any(rates > 1):
        raise ValueError("Exception rates must be between zero and one.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    regimes = list(results["regime"].drop_duplicates())
    models = list(results["model"].drop_duplicates())

    x = np.arange(len(regimes))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(10, 6))

    for model_index, model in enumerate(models):
        model_results = (
            results[results["model"] == model]
            .set_index("regime")
            .reindex(regimes)
        )

        offsets = (
            model_index - (len(models) - 1) / 2
        ) * width

        bars = ax.bar(
            x + offsets,
            model_results["observed_exception_rate"] * 100,
            width,
            label=model.replace("_", " ").title(),
        )

        for bar, rejected in zip(
            bars,
            model_results["kupiec_reject"],
            strict=True,
        ):
            if pd.isna(rejected):
                raise ValueError("Missing Kupiec rejection result.")

            if bool(rejected):
                bar.set_hatch("//")

    expected_rate = results["expected_exception_rate"].unique()

    if len(expected_rate) != 1:
        raise ValueError(
            "All models and regimes must use the same expected exception rate."
        )

    ax.axhline(
        expected_rate[0] * 100,
        linestyle="--",
        linewidth=1.5,
        label=f"Expected rate ({expected_rate[0]:.1%})",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([regime.replace("_", " ").title() for regime in regimes])
    ax.set_ylabel("Exception rate (%)")
    ax.set_xlabel("Return-generating regime")
    ax.set_title("VaR Out-of-Sample Backtesting")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    ax.text(
        0.99,
        0.98,
        "Hatched bars: Kupiec test rejects coverage",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
    )
    fig.tight_layout()

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return output_path


def generate_validation_figures(
    output_dir: str | Path,
) -> list[Path]:
    """Generate all validation figures and return their paths."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pricing_results = build_pricing_convergence_table()
    var_results = run_var_backtesting_experiment()

    pricing_path = plot_pricing_convergence(
        pricing_results,
        output_dir / "pricing_convergence.png",
    )

    var_path = plot_var_backtesting(
        var_results,
        output_dir / "var_backtesting.png",
    )

    return [pricing_path, var_path]


def main() -> None:
    """Generate validation figures in the reports directory."""

    output_dir = (
        Path(__file__).resolve().parents[3]
        / "reports"
        / "figures"
    )

    paths = generate_validation_figures(output_dir)

    print("Validation figures generated:")

    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
