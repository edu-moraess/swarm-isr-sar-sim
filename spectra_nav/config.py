"""Opt-in configuration for the isolated SPECTRA-NAV subsystem."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SpectraNavConfig:
    """Feature switch; disabled unless explicitly enabled by a caller."""

    enabled: bool = False

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be bool")
