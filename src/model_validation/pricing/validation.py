
from math import exp, isfinite

from model_validation.core.results import ValidationCheck, ValidationReport
from model_validation.pricing.binomial import binomial_price
from model_validation.pricing.black_scholes import black_scholes_price


def validate_black_scholes_model() -> ValidationReport:
    """Run mathematical and numerical validation checks on Black-Scholes."""

    spot = 100.0
    strike = 100.0
    maturity = 1.0
    rate = 0.05
    volatility = 0.20

    report = ValidationReport(
        model_name="Black-Scholes European option pricing",
        run_id="black-scholes-validation-v1",
        metadata={
            "spot": spot,
            "strike": strike,
            "maturity": maturity,
            "risk_free_rate": rate,
            "volatility": volatility,
            "benchmark": "Cox-Ross-Rubinstein binomial model",
        },
    )

    tolerance = 1e-10

    # 1. Calculate baseline option prices.
    call_price = black_scholes_price(
        spot, strike, maturity, rate, volatility, "call"
    )
    put_price = black_scholes_price(
        spot, strike, maturity, rate, volatility, "put"
    )

    # 2. Check that prices are finite and non-negative.
    prices_valid = (
        isfinite(call_price)
        and isfinite(put_price)
        and call_price >= 0.0
        and put_price >= 0.0
    )

    report.add_check(
        ValidationCheck(
            check_id="pricing_validity",
            category="numerical_stability",
            description="Option prices must be finite and non-negative.",
            passed=prices_valid,
            severity="critical",
            metric_name="minimum_option_price",
            observed_value=min(call_price, put_price),
            threshold=0.0,
        )
    )

    # 3. Check put-call parity.
    parity_residual = abs(
        call_price - put_price
        - (spot - strike * exp(-rate * maturity))
    )

    report.add_check(
        ValidationCheck(
            check_id="put_call_parity",
            category="mathematical_consistency",
            description="Call and put prices must satisfy put-call parity.",
            passed=parity_residual <= tolerance,
            severity="high",
            metric_name="absolute_parity_residual",
            observed_value=parity_residual,
            threshold=tolerance,
        )
    )

    # 4. Check theoretical no-arbitrage bounds.
    discounted_strike = strike * exp(-rate * maturity)

    call_lower_bound = max(spot - discounted_strike, 0.0)
    call_upper_bound = spot

    put_lower_bound = max(discounted_strike - spot, 0.0)
    put_upper_bound = discounted_strike

    call_bounds_valid = (
        call_price >= call_lower_bound - tolerance
        and call_price <= call_upper_bound + tolerance
    )

    put_bounds_valid = (
        put_price >= put_lower_bound - tolerance
        and put_price <= put_upper_bound + tolerance
    )

    report.add_check(
        ValidationCheck(
            check_id="call_no_arbitrage_bounds",
            category="no_arbitrage",
            description="Call price must respect its theoretical bounds.",
            passed=call_bounds_valid,
            severity="high",
            metric_name="call_price",
            observed_value=call_price,
            threshold=call_upper_bound,
            details=(
                f"Expected interval: [{call_lower_bound}, "
                f"{call_upper_bound}]"
            ),
        )
    )

    report.add_check(
        ValidationCheck(
            check_id="put_no_arbitrage_bounds",
            category="no_arbitrage",
            description="Put price must respect its theoretical bounds.",
            passed=put_bounds_valid,
            severity="high",
            metric_name="put_price",
            observed_value=put_price,
            threshold=put_upper_bound,
            details=(
                f"Expected interval: [{put_lower_bound}, "
                f"{put_upper_bound}]"
            ),
        )
    )

    # 5. Check monotonicity with respect to the underlying spot price.
    spot_values = [80.0, 100.0, 120.0]

    calls = [
        black_scholes_price(
            s, strike, maturity, rate, volatility, "call"
        )
        for s in spot_values
    ]

    puts = [
        black_scholes_price(
            s, strike, maturity, rate, volatility, "put"
        )
        for s in spot_values
    ]

    directional_changes = [
        calls[i + 1] - calls[i]
        for i in range(len(calls) - 1)
    ] + [
        puts[i] - puts[i + 1]
        for i in range(len(puts) - 1)
    ]

    minimum_directional_change = min(directional_changes)
    spot_monotonicity_valid = minimum_directional_change >= 0.0

    report.add_check(
        ValidationCheck(
            check_id="spot_monotonicity",
            category="sensitivity",
            description=(
                "Call prices must increase and put prices must decrease "
                "with the underlying spot price."
            ),
            passed=spot_monotonicity_valid,
            severity="high",
            metric_name="minimum_directional_price_change",
            observed_value=minimum_directional_change,
            threshold=0.0,
        )
    )

    # 6. Check monotonicity with respect to volatility.
    volatility_values = [0.10, 0.20, 0.40]

    volatility_prices = {
        option_type: [
            black_scholes_price(
                spot,
                strike,
                maturity,
                rate,
                sigma,
                option_type,
            )
            for sigma in volatility_values
        ]
        for option_type in ("call", "put")
    }

    volatility_changes = [
        prices[i + 1] - prices[i]
        for prices in volatility_prices.values()
        for i in range(len(prices) - 1)
    ]

    minimum_volatility_change = min(volatility_changes)
    volatility_monotonicity_valid = minimum_volatility_change >= 0.0

    report.add_check(
        ValidationCheck(
            check_id="volatility_monotonicity",
            category="sensitivity",
            description=(
                "Call and put prices must be non-decreasing "
                "with respect to volatility."
            ),
            passed=volatility_monotonicity_valid,
            severity="high",
            metric_name="minimum_volatility_price_change",
            observed_value=minimum_volatility_change,
            threshold=0.0,
        )
    )

    # 7. Compare analytical prices against an independent CRR benchmark.
    benchmark_steps = 2000
    benchmark_errors = []

    for scenario_spot in (80.0, 100.0, 120.0):
        for option_type in ("call", "put"):
            analytical_price = black_scholes_price(
                scenario_spot,
                strike,
                maturity,
                rate,
                volatility,
                option_type,
            )

            benchmark_price = binomial_price(
                scenario_spot,
                strike,
                maturity,
                rate,
                volatility,
                option_type,
                benchmark_steps,
            )

            benchmark_errors.append(
                abs(analytical_price - benchmark_price)
            )

    maximum_benchmark_error = max(benchmark_errors)
    benchmark_tolerance = 0.01

    report.add_check(
        ValidationCheck(
            check_id="crr_benchmark_agreement",
            category="numerical_accuracy",
            description=(
                "Black-Scholes prices must agree with the CRR benchmark "
                "within the specified tolerance."
            ),
            passed=maximum_benchmark_error <= benchmark_tolerance,
            severity="high",
            metric_name="maximum_absolute_pricing_error",
            observed_value=maximum_benchmark_error,
            threshold=benchmark_tolerance,
            details=f"CRR benchmark steps: {benchmark_steps}",
        )
    )

    return report


def main() -> None:
    report = validate_black_scholes_model()

    print(f"Model: {report.model_name}")
    print(f"Run ID: {report.run_id}")
    print(f"Overall status: {report.status}")
    print()

    for check in report.checks:
        print(
            f"{check.check_id:<35} "
            f"{'PASS' if check.passed else 'FAIL':<6} "
            f"{check.metric_name}: {check.observed_value}"
        )


if __name__ == "__main__":
    main()
