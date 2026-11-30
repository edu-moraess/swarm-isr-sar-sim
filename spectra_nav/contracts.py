"""Versioned, immutable contracts for defensive SPECTRA-NAV experiments.

All D0 signal and fault inputs are synthetic-only. These contracts describe data;
they do not implement RF transmission, interference generation, or navigation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import ClassVar, TypeAlias

SCHEMA_VERSION = "1.0"

Vector3: TypeAlias = tuple[float, float, float]
Matrix6: TypeAlias = tuple[tuple[float, ...], ...]
NamedValues: TypeAlias = tuple[tuple[str, float], ...]


def _finite(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def _non_negative_int(name: str, value: object) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _non_empty_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _unit_interval(name: str, value: float) -> None:
    _finite(name, value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")


def _vector3(name: str, value: Vector3) -> None:
    if type(value) is not tuple or len(value) != 3:
        raise ValueError(f"{name} must be an immutable 3-value tuple")
    for component in value:
        _finite(name, component)


def _schema(name: str, value: str) -> None:
    if value != SCHEMA_VERSION:
        raise ValueError(f"{name} must be supported schema version {SCHEMA_VERSION}")


class GnssIntegrityStatus(str, Enum):
    NOMINAL = "nominal"
    SUSPECT = "suspect"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


class NavigationMode(str, Enum):
    GNSS_AIDED = "gnss_aided"
    DEGRADED = "degraded"
    GNSS_DENIED = "gnss_denied"


class EvaluationStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True, slots=True)
class SignalFrame:
    """Synthetic sampled signal frame; no physical transmitter is represented."""

    source_id: int
    timestamp_s: float
    sample_rate_hz: float
    center_frequency_hz: float
    samples: tuple[float, ...]
    schema_version: str = SCHEMA_VERSION
    data_origin: str = "synthetic"

    def __post_init__(self) -> None:
        _non_negative_int("source_id", self.source_id)
        _finite("timestamp_s", self.timestamp_s)
        _finite("sample_rate_hz", self.sample_rate_hz)
        _finite("center_frequency_hz", self.center_frequency_hz)
        if self.sample_rate_hz <= 0.0 or self.center_frequency_hz < 0.0:
            raise ValueError("sample_rate_hz must be positive and center_frequency_hz non-negative")
        if type(self.samples) is not tuple or not self.samples:
            raise ValueError("samples must be a non-empty immutable tuple")
        for sample in self.samples:
            _finite("samples", sample)
        _schema("schema_version", self.schema_version)
        if self.data_origin != "synthetic":
            raise ValueError("D0 accepts synthetic data only")


@dataclass(frozen=True, slots=True)
class SpectralObservation:
    """Immutable classifier/anomaly output with explicit confidence."""

    source_id: int
    timestamp_s: float
    class_label: str
    confidence: float
    anomaly_score: float
    features: NamedValues = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _non_negative_int("source_id", self.source_id)
        _finite("timestamp_s", self.timestamp_s)
        _non_empty_text("class_label", self.class_label)
        _unit_interval("confidence", self.confidence)
        _unit_interval("anomaly_score", self.anomaly_score)
        if type(self.features) is not tuple:
            raise ValueError("features must be an immutable tuple")
        names: set[str] = set()
        for item in self.features:
            if type(item) is not tuple or len(item) != 2:
                raise ValueError("each feature must be an immutable (name, value) tuple")
            _non_empty_text("feature name", item[0])
            _finite("feature value", item[1])
            if item[0] in names:
                raise ValueError("feature names must be unique")
            names.add(item[0])
        _schema("schema_version", self.schema_version)


@dataclass(frozen=True, slots=True)
class GnssIntegrityReport:
    """Evidence-based integrity assessment; status is not an attack attribution."""

    source_id: int
    timestamp_s: float
    status: GnssIntegrityStatus
    confidence: float
    cn0_dbhz: float | None = None
    position_residual_m: float | None = None
    imu_residual_mps2: float | None = None
    evidence: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _non_negative_int("source_id", self.source_id)
        _finite("timestamp_s", self.timestamp_s)
        if not isinstance(self.status, GnssIntegrityStatus):
            raise ValueError("status must be GnssIntegrityStatus")
        _unit_interval("confidence", self.confidence)
        for name in ("cn0_dbhz", "position_residual_m", "imu_residual_mps2"):
            value = getattr(self, name)
            if value is not None:
                _finite(name, value)
        if type(self.evidence) is not tuple:
            raise ValueError("evidence must be an immutable tuple")
        for item in self.evidence:
            _non_empty_text("evidence item", item)
        _schema("schema_version", self.schema_version)


@dataclass(frozen=True, slots=True)
class NavigationEstimate:
    """Six-state estimate with a 6x6 covariance matrix."""

    source_id: int
    timestamp_s: float
    position_xyz_m: Vector3
    velocity_xyz_mps: Vector3
    covariance: Matrix6
    mode: NavigationMode
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _non_negative_int("source_id", self.source_id)
        _finite("timestamp_s", self.timestamp_s)
        _vector3("position_xyz_m", self.position_xyz_m)
        _vector3("velocity_xyz_mps", self.velocity_xyz_mps)
        if type(self.covariance) is not tuple or len(self.covariance) != 6:
            raise ValueError("covariance must be an immutable 6x6 tuple matrix")
        for row in self.covariance:
            if type(row) is not tuple or len(row) != 6:
                raise ValueError("covariance must be an immutable 6x6 tuple matrix")
            for value in row:
                _finite("covariance", value)
        for i in range(6):
            if self.covariance[i][i] < 0.0:
                raise ValueError("covariance diagonal must be non-negative")
            for j in range(6):
                if abs(self.covariance[i][j] - self.covariance[j][i]) > 1e-9:
                    raise ValueError("covariance must be symmetric")
        if not isinstance(self.mode, NavigationMode):
            raise ValueError("mode must be NavigationMode")
        _schema("schema_version", self.schema_version)


@dataclass(frozen=True, slots=True)
class AgentSpectralReport:
    """Agent-owned immutable collection of spectral observations."""

    source_id: int
    timestamp_s: float
    observations: tuple[SpectralObservation, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _non_negative_int("source_id", self.source_id)
        _finite("timestamp_s", self.timestamp_s)
        if type(self.observations) is not tuple:
            raise ValueError("observations must be an immutable tuple")
        for observation in self.observations:
            if not isinstance(observation, SpectralObservation):
                raise ValueError("observations must contain SpectralObservation values")
        _schema("schema_version", self.schema_version)


@dataclass(frozen=True, slots=True)
class FaultScenario:
    """Deterministic synthetic perturbation descriptor for offline evaluation."""

    scenario_id: str
    seed: int
    target: str
    perturbation: str
    start_time_s: float
    end_time_s: float
    magnitude: float
    schema_version: str = SCHEMA_VERSION
    data_origin: str = "synthetic"

    ALLOWED_PERTURBATIONS: ClassVar[frozenset[str]] = frozenset({
        "additive_noise",
        "measurement_dropout",
        "position_bias",
        "cn0_degradation",
        "packet_loss",
    })

    def __post_init__(self) -> None:
        _non_empty_text("scenario_id", self.scenario_id)
        _non_negative_int("seed", self.seed)
        _non_empty_text("target", self.target)
        if self.perturbation not in self.ALLOWED_PERTURBATIONS:
            raise ValueError("unsupported synthetic perturbation type")
        _finite("start_time_s", self.start_time_s)
        _finite("end_time_s", self.end_time_s)
        _finite("magnitude", self.magnitude)
        if self.start_time_s < 0.0 or self.end_time_s <= self.start_time_s:
            raise ValueError("fault scenario requires 0 <= start_time_s < end_time_s")
        if self.magnitude < 0.0:
            raise ValueError("magnitude must be non-negative")
        _schema("schema_version", self.schema_version)
        if self.data_origin != "synthetic":
            raise ValueError("D0 accepts synthetic fault scenarios only")


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Machine-readable gate outcome with finite metrics and traceable evidence."""

    scenario_id: str
    status: EvaluationStatus
    metrics: NamedValues = ()
    evidence: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _non_empty_text("scenario_id", self.scenario_id)
        if not isinstance(self.status, EvaluationStatus):
            raise ValueError("status must be EvaluationStatus")
        if type(self.metrics) is not tuple:
            raise ValueError("metrics must be an immutable tuple")
        names: set[str] = set()
        for item in self.metrics:
            if type(item) is not tuple or len(item) != 2:
                raise ValueError("each metric must be an immutable (name, value) tuple")
            _non_empty_text("metric name", item[0])
            _finite("metric value", item[1])
            if item[0] in names:
                raise ValueError("metric names must be unique")
            names.add(item[0])
        if type(self.evidence) is not tuple:
            raise ValueError("evidence must be an immutable tuple")
        for item in self.evidence:
            _non_empty_text("evidence item", item)
        _schema("schema_version", self.schema_version)
