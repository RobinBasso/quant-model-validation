
import pytest

from model_validation.pricing.validation import validate_black_scholes_model


@pytest.fixture
def validation_report():
    return validate_black_scholes_model()


def test_validation_returns_complete_report(validation_report):
    assert validation_report.model_name == (
        "Black-Scholes European option pricing"
    )
    assert validation_report.status == "PASS"
    assert len(validation_report.checks) == 7


def test_all_validation_checks_pass(validation_report):
    assert all(check.passed for check in validation_report.checks)


def test_validation_check_ids_are_unique(validation_report):
    check_ids = [check.check_id for check in validation_report.checks]

    assert len(check_ids) == len(set(check_ids))


@pytest.mark.parametrize(
    "check_id",
    [
        "pricing_validity",
        "put_call_parity",
        "call_no_arbitrage_bounds",
        "put_no_arbitrage_bounds",
        "spot_monotonicity",
        "volatility_monotonicity",
        "crr_benchmark_agreement",
    ],
)
def test_expected_validation_checks_are_present(validation_report, check_id):
    check_ids = {check.check_id for check in validation_report.checks}

    assert check_id in check_ids


def test_put_call_parity_residual_is_negligible(validation_report):
    check = next(
        check
        for check in validation_report.checks
        if check.check_id == "put_call_parity"
    )

    assert check.observed_value < 1e-10


def test_crr_benchmark_error_is_within_tolerance(validation_report):
    check = next(
        check
        for check in validation_report.checks
        if check.check_id == "crr_benchmark_agreement"
    )

    assert check.observed_value <= check.threshold
