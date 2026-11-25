
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


Status = Literal["PASS", "FAIL", "INCOMPLETE"]
Severity = Literal["low", "medium", "high", "critical"]


@dataclass
class ValidationCheck:
    """Store the result of an individual model validation check."""

    check_id: str
    category: str
    description: str
    passed: bool
    severity: Severity = "medium"
    metric_name: str | None = None
    observed_value: float | None = None
    threshold: float | None = None
    details: str = ""

    def __post_init__(self) -> None:
        if not self.check_id.strip():
            raise ValueError("check_id cannot be empty.")

        if not self.category.strip():
            raise ValueError("category cannot be empty.")

        if not self.description.strip():
            raise ValueError("description cannot be empty.")

        if self.severity not in {
            "low", "medium", "high", "critical"
        }:
            raise ValueError("Invalid severity level.")

    def to_dict(self) -> dict[str, Any]:
        """Convert the validation check into a dictionary."""
        return asdict(self)


@dataclass
class ValidationReport:
    """Aggregate validation checks for a quantitative model."""

    model_name: str
    run_id: str
    checks: list[ValidationCheck] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty.")

        if not self.run_id.strip():
            raise ValueError("run_id cannot be empty.")

    def add_check(self, check: ValidationCheck) -> None:
        """Add a validation check to the report."""
        if any(
            existing.check_id == check.check_id
            for existing in self.checks
        ):
            raise ValueError(
                f"Duplicate check_id: {check.check_id}"
            )

        self.checks.append(check)

    @property
    def passed_checks(self) -> int:
        return sum(check.passed for check in self.checks)

    @property
    def failed_checks(self) -> int:
        return len(self.checks) - self.passed_checks

    @property
    def status(self) -> Status:
        if not self.checks:
            return "INCOMPLETE"

        if self.failed_checks > 0:
            return "FAIL"

        return "PASS"

    def to_dict(self) -> dict[str, Any]:
        """Export the complete validation report."""
        return {
            "model_name": self.model_name,
            "run_id": self.run_id,
            "status": self.status,
            "total_checks": len(self.checks),
            "passed_checks": self.passed_checks,
            "failed_checks": self.failed_checks,
            "metadata": self.metadata,
            "checks": [
                check.to_dict() for check in self.checks
            ],
        }
