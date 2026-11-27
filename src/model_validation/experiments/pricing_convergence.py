from pathlib import Path

import pandas as pd

from model_validation.pricing.binomial import binomial_price
from model_validation.pricing.black_scholes import black_scholes_price


def build_pricing_convergence_table(
    step_counts: tuple[int, ...] = (
        25,
        50,
        100,
        200,
        400,
        800,
        1600,
        3200,
    ),
) -> pd.DataFrame:
    """
    Compare CRR binomial prices against analytical Black-Scholes prices.

    Returns a DataFrame containing prices and numerical errors for
    ATM, ITM and OTM European calls and puts.
    """
    if not step_counts:
        raise ValueError("step_counts cannot be empty.")

    if any(
        isinstance(steps, bool)
        or not isinstance(steps, int)
        or steps < 1
        for steps in step_counts
    ):
        raise ValueError("All step counts must be positive integers.")
    
    scenarios = [
        ("ATM", "call", 100.0),
        ("ATM", "put", 100.0),
        ("ITM", "call", 90.0),
        ("OTM", "call", 110.0),
        ("ITM", "put", 110.0),
        ("OTM", "put", 90.0),
    ]

    parameters = {
        "spot": 100.0,
        "maturity": 1.0,
        "rate": 0.05,
        "volatility": 0.20,
    }

    records = []

    for moneyness, option_type, strike in scenarios:
        reference_price = black_scholes_price(
            **parameters,
            strike=strike,
            option_type=option_type,
        )

        for steps in step_counts:
            binomial_value = binomial_price(
                **parameters,
                strike=strike,
                option_type=option_type,
                steps=steps,
            )

            absolute_error = abs(binomial_value - reference_price)

            relative_error = (
                absolute_error / abs(reference_price)
                if reference_price != 0.0
                else float("nan")
            )

            records.append(
                {
                    "moneyness": moneyness,
                    "option_type": option_type,
                    "strike": strike,
                    "steps": steps,
                    "binomial_price": binomial_value,
                    "black_scholes_price": reference_price,
                    "absolute_error": absolute_error,
                    "relative_error": relative_error,
                }
            )

    return pd.DataFrame(records)


def main() -> None:
    results = build_pricing_convergence_table()

    output_path = Path("reports/validation_results")
    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / "pricing_convergence.csv"
    results.to_csv(output_file, index=False)

    print(results.to_string(
        index=False,
        float_format=lambda value: f"{value:.8f}",
    ))

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()