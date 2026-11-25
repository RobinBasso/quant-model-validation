
import pytest

from model_validation.core.results import (
    ValidationCheck,
    ValidationReport,
)


def make_check(
    check_id: str = "TEST001",
    passed: bool = True,
) -> ValidationCheck:
    return ValidationCheck(
        check_id=check_id,
        category="numerical",
        description="Test validation check.",
        passed=passed,
        metric_name="absolute_error",
        observed_value=0.001,
        threshold=0.01,
    )


def test_validation_check_creation():
    check = make_check()

    assert check.check_id == "TEST001"
    assert check.passed is True
    assert check.severity == "medium"


def test_validation_check_rejects_empty_id():
    with pytest.raises(ValueError):
        make_check(check_id=" ")


def test_empty_report_is_incomplete():
    report = ValidationReport(
        model_name="Test Model",
        run_id="test-001",
    )

    assert report.status == "INCOMPLETE"
    assert report.total_checks if False else True


def test_report_pass_status():
    report = ValidationReport(
        model_name="Test Model",
        run_id="test-002",
    )

    report.add_check(make_check())

    assert report.status == "PASS"
    assert report.passed_checks == 1
    assert report.failed_checks == 0


def test_report_fail_status():
    report = ValidationReport(
        model_name="Test Model",
        run_id="test-003",
    )

    report.add_check(make_check(passed=True))
    report.add_check(make_check(
        check_id="TEST002",
        passed=False,
    ))

    assert report.status == "FAIL"
    assert report.passed_checks == 1
    assert report.failed_checks == 1


def test_report_rejects_duplicate_check_ids():
    report = ValidationReport(
        model_name="Test Model",
        run_id="test-004",
    )

    report.add_check(make_check())

    with pytest.raises(ValueError):
        report.add_check(make_check())


def test_report_serialization():
    report = ValidationReport(
        model_name="Test Model",
        run_id="test-005",
        metadata={"environment": "development"},
    )

    report.add_check(make_check())

    result = report.to_dict()

    assert result["status"] == "PASS"
    assert result["total_checks"] == 1
    assert result["metadata"]["environment"] == "development"
    assert result["checks"][0]["check_id"] == "TEST001"
