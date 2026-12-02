
import numpy as np
import pytest

from model_validation.experiments.var_validation import (
    generate_gaussian_returns,
    generate_student_t_returns,
    generate_garch_returns,
)


def test_gaussian_returns_are_reproducible():
    first = generate_gaussian_returns(seed=42)
    second = generate_gaussian_returns(seed=42)

    np.testing.assert_array_equal(first, second)


def test_gaussian_returns_have_expected_moments():
    returns = generate_gaussian_returns(
        n_observations=100_000,
        mean=0.001,
        volatility=0.02,
        seed=42,
    )

    assert np.mean(returns) == pytest.approx(0.001, abs=0.001)
    assert np.std(returns) == pytest.approx(0.02, abs=0.001)


def test_student_t_returns_are_reproducible():
    first = generate_student_t_returns(seed=42)
    second = generate_student_t_returns(seed=42)

    np.testing.assert_array_equal(first, second)


def test_student_t_returns_have_approximately_unit_scaled_variance():
    returns = generate_student_t_returns(
        n_observations=200_000,
        degrees_of_freedom=5,
        volatility=0.02,
        seed=42,
    )

    assert np.var(returns) == pytest.approx(0.02**2, rel=0.05)


def test_student_t_requires_degrees_of_freedom_above_two():
    with pytest.raises(ValueError):
        generate_student_t_returns(degrees_of_freedom=2)


def test_garch_returns_are_reproducible():
    first = generate_garch_returns(seed=42)
    second = generate_garch_returns(seed=42)

    np.testing.assert_array_equal(first, second)


def test_garch_returns_have_finite_values():
    returns = generate_garch_returns()

    assert np.all(np.isfinite(returns))


def test_garch_rejects_non_stationary_parameters():
    with pytest.raises(ValueError):
        generate_garch_returns(alpha=0.1, beta=0.9)


def test_garch_rejects_non_positive_omega():
    with pytest.raises(ValueError):
        generate_garch_returns(omega=0.0)
