import json

from model_validation.reporting.report import (
    build_model_validation_report,
    save_validation_report,
)


def test_combined_report_contains_pricing_and_risk_results():
    report = build_model_validation_report(
        n_observations=120,
        window_size=50,
        confidence_level=0.95,
        seed=7,
    )

    assert report["report_version"] == 1

    pricing = report["pricing"]
    assert pricing["validation"]["status"] == "PASS"
    assert pricing["validation"]["total_checks"] == 7
    assert pricing["convergence"]["n_results"] == 48

    risk = report["risk"]["var_backtesting"]
    assert risk["n_results"] == 6
    assert risk["parameters"]["n_observations"] == 120
    assert risk["parameters"]["window_size"] == 50


def test_report_contains_all_var_regimes_and_models():
    report = build_model_validation_report(
        n_observations=120,
        window_size=50,
        confidence_level=0.95,
        seed=7,
    )

    results = report["risk"]["var_backtesting"]["results"]

    combinations = {
        (result["regime"], result["model"])
        for result in results
    }

    assert combinations == {
        ("gaussian", "gaussian_var"),
        ("gaussian", "historical_var"),
        ("student_t", "gaussian_var"),
        ("student_t", "historical_var"),
        ("garch", "gaussian_var"),
        ("garch", "historical_var"),
    }


def test_save_validation_report_creates_json_file(tmp_path):
    report = build_model_validation_report(
        n_observations=120,
        window_size=50,
        confidence_level=0.95,
        seed=7,
    )

    output_path = tmp_path / "nested" / "report.json"

    saved_path = save_validation_report(report, output_path)

    assert saved_path.exists()

    with saved_path.open(encoding="utf-8") as file:
        loaded_report = json.load(file)

    assert loaded_report == report
