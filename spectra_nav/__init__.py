"""SPECTRA-NAV defensive simulation subsystem.

L1 provides immutable contracts and deterministic synthetic waveform generation.
No physical transmission, mission integration, or runtime RF processing is implemented.
"""

from spectra_nav.config import SpectraNavConfig
from spectra_nav.contracts import (
    AgentSpectralReport,
    EvaluationResult,
    EvaluationStatus,
    FaultScenario,
    GnssIntegrityReport,
    GnssIntegrityStatus,
    NavigationEstimate,
    NavigationMode,
    SignalFrame,
    SpectralObservation,
)
from spectra_nav.synthetic import SyntheticSignalConfig, SyntheticSignalGenerator

__all__ = [
    "AgentSpectralReport",
    "EvaluationResult",
    "EvaluationStatus",
    "FaultScenario",
    "GnssIntegrityReport",
    "GnssIntegrityStatus",
    "NavigationEstimate",
    "NavigationMode",
    "SignalFrame",
    "SpectraNavConfig",
    "SpectralObservation",
    "SyntheticSignalConfig",
    "SyntheticSignalGenerator",
]
