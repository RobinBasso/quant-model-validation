import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from model_validation.reporting.plots import (
    generate_validation_figures,
    plot_pricing_convergence,
    plot_var_backtesting,
)


def test_generate_validation_figures_creates_both_files(tmp_path):
    paths = generate_validation_figures(tmp_path)

    assert len(paths) == 2

    assert paths[0].name == "pricing_convergence.png"
    assert paths[1].name == "var_backtesting.png"

    for path in paths:
        assert path.exists()
        assert path.stat().st_size > 0


def test_pricing_plot_rejects_missing_columns(tmp_path):
    results = pd.DataFrame({"steps": [100]})

    with pytest.raises(ValueError, match="Missing required columns"):
        plot_pricing_convergence(
            results,
            tmp_path / "pricing.png",
        )


def test_pricing_plot_rejects_non_positive_errors(tmp_path):
    results = pd.DataFrame(
        {
            "moneyness": ["ATM"],
            "option_type": ["call"],
            "steps": [100],
            "absolute_error": [0.0],
        }
    )

    with pytest.raises(ValueError, match="strictly positive"):
        plot_pricing_convergence(
            results,
            tmp_path / "pricing.png",
        )


def test_var_plot_rejects_missing_columns(tmp_path):
    results = pd.DataFrame({"regime": ["gaussian"]})

    with pytest.raises(ValueError, match="Missing required columns"):
        plot_var_backtesting(
            results,
            tmp_path / "var.png",
        )


def test_var_plot_rejects_invalid_exception_rates(tmp_path):
    results = pd.DataFrame(
        {
            "regime": ["gaussian"],
            "model": ["gaussian_var"],
            "expected_exception_rate": [0.01],
            "observed_exception_rate": [1.5],
            "kupiec_reject": [False],
        }
    )

    with pytest.raises(ValueError, match="between zero and one"):
        plot_var_backtesting(
            results,
            tmp_path / "var.png",
        )
