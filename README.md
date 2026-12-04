# Quantitative Model Validation Framework

A Python framework for independently validating quantitative financial models through numerical benchmarking, statistical diagnostics, sensitivity analysis and reproducible testing.

The project focuses on two model families:

- **Option pricing:** analytical Black–Scholes pricing, independent Cox–Ross–Rubinstein (CRR) binomial benchmarking and numerical convergence analysis.
- **Market risk:** Gaussian parametric and historical Value at Risk (VaR), rolling out-of-sample forecasts and statistical backtesting.

The objective is to assess not only whether a model is implemented correctly, but also whether its assumptions and statistical behaviour are adequate under different conditions.

## 1. Validation methodology

The framework combines several complementary validation approaches.

### Mathematical and numerical validation

- Analytical Black–Scholes prices and Greeks.
- Independent CRR binomial pricing benchmark.
- Put-call parity and no-arbitrage bounds.
- Sensitivity to spot price and volatility.
- Numerical convergence analysis across multiple option scenarios and discretisation levels.

### Statistical risk-model validation

- Gaussian parametric VaR.
- Historical simulation VaR.
- Rolling out-of-sample forecasts using only historical observations.
- Exception counting and exception-rate analysis.
- Kupiec unconditional coverage test.
- Christoffersen independence and conditional coverage tests.

### Robustness and scenario analysis

VaR models are evaluated against three synthetic return-generating processes:

- IID Gaussian returns.
- Fat-tailed Student-t returns.
- Gaussian GARCH(1,1) returns exhibiting volatility clustering.

## 2. Implemented models

### Black–Scholes option pricing

The analytical Black–Scholes implementation supports European calls and puts, including analytical Greeks:

- Delta
- Gamma
- Vega
- Rho

The implementation also handles expiry and zero-volatility boundary cases.

The analytical model is independently benchmarked against a CRR binomial tree. Pricing errors are evaluated across different numbers of time steps and option moneyness scenarios.

### Value at Risk

Two VaR approaches are implemented:

**Gaussian parametric VaR**

Assumes normally distributed returns and estimates the mean and volatility from historical observations.

**Historical simulation VaR**

Estimates the loss threshold directly from the empirical distribution of historical returns.

Both approaches are evaluated using rolling estimation windows and out-of-sample observations.

## 3. Statistical backtesting

**Kupiec unconditional coverage test**

Evaluates whether the observed VaR exception frequency is consistent with the expected exception probability.

**Christoffersen conditional coverage test**

Evaluates both unconditional coverage and the independence of exceptions, allowing detection of clustered breaches.

The tests use likelihood-ratio statistics and asymptotic chi-squared reference distributions.

## 4. Illustrative results

The default synthetic VaR experiment uses:

- 5,000 generated observations.
- 1,000 observations for the initial estimation window.
- 4,000 out-of-sample forecasts.
- 99% VaR confidence level.
- Fixed random seed for reproducibility.

Results from the seeded experiment:

| Return regime | VaR model | Exceptions | Kupiec p-value | Independence p-value |
|---|---|---:|---:|---:|
| Gaussian | Gaussian | 38 / 4000 | 0.7486 | 0.3932 |
| Gaussian | Historical | 44 / 4000 | 0.5316 | 0.3224 |
| Student-t | Gaussian | 62 / 4000 | 0.0012 | 0.1623 |
| Student-t | Historical | 46 / 4000 | 0.3517 | 0.3008 |
| GARCH | Gaussian | 51 / 4000 | 0.0936 | 0.0040 |
| GARCH | Historical | 50 / 4000 | 0.1261 | 0.0034 |

These results illustrate two distinct failure mechanisms:

- Under fat-tailed Student-t returns, Gaussian VaR exhibits excessive exceptions and fails unconditional coverage in this experiment.
- Under GARCH returns, both models exhibit significant exception clustering, despite passing the unconditional coverage test.

The GARCH experiment evaluates unconditional rolling VaR approaches against conditionally heteroskedastic returns. It does not implement a conditional GARCH volatility forecast.

Failure to reject a statistical test does not establish that a model is valid. Statistical power, sample size and the assumptions of the test must also be considered.

## 5. Reporting and visualisation

The framework generates reproducible validation outputs:

- Consolidated JSON validation report.
- Pricing convergence results in CSV format.
- VaR backtesting results in CSV format.
- Pricing convergence plot.
- VaR exception-rate comparison plot.

Generated outputs are stored under:

```text
reports/
├── figures/
│   ├── pricing_convergence.png
│   └── var_backtesting.png
└── validation_results/
    ├── model_validation_report.json
    ├── pricing_convergence.csv
    └── var_backtesting.csv
```

## 6. Project structure

```text
src/model_validation/
├── core/
│   └── results.py
├── pricing/
│   ├── black_scholes.py
│   ├── binomial.py
│   └── validation.py
├── risk/
│   ├── var_models.py
│   ├── backtesting.py
│   ├── statistical_tests.py
│   └── validation.py
├── experiments/
│   ├── pricing_convergence.py
│   └── var_validation.py
└── reporting/
    ├── report.py
    └── plots.py

tests/
├── core/
├── pricing/
├── risk/
└── reporting/
```

## 7. Installation

Requires Python 3.11 or later.

```bash
git clone git@github.com:RobinBasso/quant-model-validation.git
cd quant-model-validation

python -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
```

## 8. Running the framework

Run the complete test suite:

```bash
pytest
```

Generate the pricing convergence experiment:

```bash
python -m model_validation.experiments.pricing_convergence
```

Generate the VaR backtesting experiment:

```bash
python -m model_validation.experiments.var_validation
```

Generate the consolidated validation report:

```bash
python -m model_validation.reporting.report
```

Generate the figures:

```bash
python -m model_validation.reporting.plots
```

## 9. Technology

- Python
- NumPy
- pandas
- SciPy
- Matplotlib
- pytest

## 10. Limitations and future extensions

The current framework is a research and demonstration project, not a production pricing or market-risk platform.

Current limitations include:

- Black–Scholes assumes European options, constant volatility and interest rates, and no dividends.
- The CRR benchmark is a numerical approximation and is subject to discretisation and strike-grid effects.
- VaR experiments use synthetic rather than real market data.
- The Gaussian model assumes normally distributed returns.
- Historical VaR depends on the selected estimation window and historical sample.
- Kupiec and Christoffersen tests rely on asymptotic likelihood-ratio approximations and may have limited power with few exceptions.
- The GARCH experiment tests unconditional VaR forecasts under volatility clustering; it does not yet include a conditional volatility model.

Potential extensions include volatility forecasting, Expected Shortfall validation, real-market datasets, parameter uncertainty analysis and additional statistical diagnostics.

---

**Repository:** https://github.com/RobinBasso/quant-model-validation
