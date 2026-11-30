from dataclasses import FrozenInstanceError

import pytest

from spectra_nav import (
    AgentSpectralReport,
    EvaluationResult,
    EvaluationStatus,
    FaultScenario,
    GnssIntegrityReport,
    GnssIntegrityStatus,
    NavigationEstimate,
    NavigationMode,
    SignalFrame,
    SpectraNavConfig,
    SpectralObservation,
)


def covariance6():
    return tuple(tuple(1.0 if i == j else 0.0 for j in range(6)) for i in range(6))


def test_feature_flag_is_disabled_by_default():
    assert SpectraNavConfig().enabled is False
    assert SpectraNavConfig(enabled=True).enabled is True
    with pytest.raises(ValueError):
        SpectraNavConfig(enabled=1)


def test_signal_frame_accepts_only_finite_immutable_synthetic_samples():
    frame = SignalFrame(1, 0.5, 1_000_000.0, 100_000_000.0, (0.1, -0.2))
    assert frame.schema_version == "1.0"
    assert frame.data_origin == "synthetic"
    with pytest.raises(FrozenInstanceError):
        frame.timestamp_s = 2.0
    with pytest.raises(ValueError):
        SignalFrame(1, 0.5, 1.0, 10.0, [0.1])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SignalFrame(1, 0.5, 1.0, 10.0, (float("nan"),))
    with pytest.raises(ValueError):
        SignalFrame(1, 0.5, 1.0, 10.0, (0.1,), data_origin="real")


def test_spectral_observation_validates_confidence_and_features():
    obs = SpectralObservation(2, 1.0, "QPSK", 0.95, 0.02, (("bandwidth_hz", 1200.0),))
    assert obs.features[0] == ("bandwidth_hz", 1200.0)
    with pytest.raises(ValueError):
        SpectralObservation(2, 1.0, "QPSK", 1.2, 0.02)
    with pytest.raises(ValueError):
        SpectralObservation(2, 1.0, "QPSK", 0.9, 0.02, [("snr", 3.0)])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SpectralObservation(2, 1.0, "QPSK", 0.9, 0.02, (("snr", 1.0), ("snr", 2.0)))


def test_gnss_report_preserves_evidence_and_explicit_status():
    report = GnssIntegrityReport(
        1, 2.0, GnssIntegrityStatus.SUSPECT, 0.8,
        cn0_dbhz=25.0, position_residual_m=4.0, evidence=("cn0_drop",),
    )
    assert report.status is GnssIntegrityStatus.SUSPECT
    assert report.evidence == ("cn0_drop",)
    with pytest.raises(ValueError):
        GnssIntegrityReport(1, 2.0, "suspect", 0.8)  # type: ignore[arg-type]


def test_navigation_estimate_requires_symmetric_finite_6x6_covariance():
    estimate = NavigationEstimate(
        1, 1.0, (1.0, 2.0, 3.0), (0.1, 0.2, 0.3),
        covariance6(), NavigationMode.GNSS_AIDED,
    )
    assert estimate.mode is NavigationMode.GNSS_AIDED
    invalid = list(list(row) for row in covariance6())
    invalid[0][1] = 0.5
    with pytest.raises(ValueError):
        NavigationEstimate(
            1, 1.0, (1.0, 2.0, 3.0), (0.1, 0.2, 0.3),
            tuple(tuple(row) for row in invalid), NavigationMode.DEGRADED,
        )


def test_agent_report_requires_immutable_spectral_observations():
    observation = SpectralObservation(1, 1.0, "BPSK", 0.9, 0.1)
    report = AgentSpectralReport(1, 1.0, (observation,))
    assert report.observations == (observation,)
    with pytest.raises(ValueError):
        AgentSpectralReport(1, 1.0, [observation])  # type: ignore[arg-type]


def test_fault_scenarios_allow_only_declared_synthetic_perturbations():
    scenario = FaultScenario(
        "case-01", 42, "gnss_measurements", "measurement_dropout",
        10.0, 12.0, 0.25,
    )
    assert scenario.data_origin == "synthetic"
    with pytest.raises(ValueError):
        FaultScenario("case-02", 42, "rf", "active_jamming", 1.0, 2.0, 1.0)
    with pytest.raises(ValueError):
        FaultScenario(
            "case-03", 42, "rf", "additive_noise", 1.0, 2.0, 1.0,
            data_origin="real",
        )


def test_evaluation_result_supports_insufficient_data_and_immutable_metrics():
    result = EvaluationResult(
        "scenario-01", EvaluationStatus.INSUFFICIENT_DATA,
        (("sample_count", 0.0),), ("ground truth unavailable",),
    )
    assert result.status is EvaluationStatus.INSUFFICIENT_DATA
    with pytest.raises(ValueError):
        EvaluationResult("scenario-02", EvaluationStatus.PASS, [("accuracy", 1.0)])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EvaluationResult("scenario-02", EvaluationStatus.PASS, (("accuracy", float("inf")),))


def test_all_contracts_reject_unknown_schema_versions():
    with pytest.raises(ValueError):
        SignalFrame(1, 0.0, 1.0, 0.0, (0.0,), schema_version="2.0")
    with pytest.raises(ValueError):
        SpectralObservation(1, 0.0, "UNKNOWN", 0.0, 0.0, schema_version="2.0")
