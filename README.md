# Quantitative Model Validation Framework

A Python framework for independently validating quantitative
financial models through numerical benchmarking, statistical
diagnostics, sensitivity analysis and reproducible testing.

## Scope

The framework initially focuses on two model families:

- Black-Scholes option pricing.
- Value at Risk (VaR).

## Validation methodology

The framework covers:

- Mathematical correctness.
- Numerical accuracy and convergence.
- Independent benchmark comparisons.
- Statistical hypothesis testing.
- Parameter sensitivity and robustness.
- Model assumptions and limitations.
- Automated validation reporting.

## Technology

- Python
- NumPy
- pandas
- SciPy
- matplotlib
- pytest

## Project status

In progress.

## Installation

```bash
git clone <repository-url>
cd quant-model-validation

python -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"