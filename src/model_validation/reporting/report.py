import json
from pathlib import Path

import numpy as np

from model_validation.experiments.pricing_convergence import (
    build_pricing_convergence_table,
)
from model_validation.experiments.var_validation import (
    run_var_backtesting_experiment,
)
from model_validation.pricing.validation import (
    validate_black_scholes_model,
)


def build_model_validation_report(
    n_observations: int = 5000,
    window_size: int = 1000,
    confidence_level: float = 0.99,
    seed: int = 42,
) -> dict:
    """Build a combined pricing and market-risk validation report."""

    pricing_validation = validate_black_scholes_model()
    pricing_convergence = build_pricing_convergence_table()

    var_results = run_var_backtesting_experiment(
        n_observations=n_observations,
        window_size=window_size,
        confidence_level=confidence_level,
        seed=seed,
    )

    return {
        "report_version": 1,
        "pricing": {
            "validation": pricing_validation.to_dict(),
            "convergence": {
                "n_results": len(pricing_convergence),
                "results": json.loads(
                    pricing_convergence.to_json(orient="records")
                ),
            },
        },
        "risk": {
            "var_backtesting": {
                "parameters": {
                    "n_observations": n_observations,
                    "window_size": window_size,
                    "confidence_level": confidence_level,
                    "seed": seed,
                },
                "n_results": len(var_results),
                "results": json.loads(
                    var_results.to_json(orient="records")
                ),
            },
        },
    }


def _json_default(value):
    """Convert NumPy values into native JSON-compatible Python types."""

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable."
    )


def save_validation_report(
    report: dict,
    output_path: str | Path,
) -> Path:
    """Serialize a validation report to JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False,
            default=_json_default,
        )

    return path


def main() -> None:
    """Generate and save the combined validation report."""

    report = build_model_validation_report()

    output_path = (
        Path(__file__).resolve().parents[3]
        / "reports"
        / "validation_results"
        / "model_validation_report.json"
    )

    saved_path = save_validation_report(report, output_path)

    pricing_status = report["pricing"]["validation"]["status"]
    pricing_checks = report["pricing"]["validation"]["total_checks"]
    var_cases = report["risk"]["var_backtesting"]["n_results"]

    print("Quantitative Model Validation Report")
    print("-------------------------------------")
    print(f"Pricing validation status: {pricing_status}")
    print(f"Pricing checks: {pricing_checks}")
    print(f"VaR backtesting cases: {var_cases}")
    print(f"\nReport saved to: {saved_path}")


if __name__ == "__main__":
    main()
