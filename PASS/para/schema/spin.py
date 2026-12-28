"""Input and supported-physics contracts for particle-level spin tracking."""

from math import hypot, isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from PASS.utils.constants import const


class SpinTrackingConfig(BaseModel):
    """Spin vectors use the right-handed local design axes (x, y, s)."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    enabled: StrictBool = Field(default=False, alias="Enabled")
    initial_spin: list[float] = Field(default_factory=lambda: [0., 1., 0.], min_length=3, max_length=3, alias="Initial spin")
    anomaly_g: float | None = Field(default=None, alias="Anomaly G", allow_inf_nan=False)
    edge_model: Literal["hard-edge", "body-only"] = Field(default="hard-edge", alias="Edge model")

    @field_validator("initial_spin")
    @classmethod
    def finite_polarization(cls, value):
        if not all(isfinite(v) for v in value) or hypot(*value) > 1. + 1e-14:
            raise ValueError("Initial spin must be finite, with norm <= 1")
        return value


def spin_settings(value):
    """Parse the aliases used by both the input schema and normalized runtime JSON."""
    if value is None:
        return None
    if isinstance(value, SpinTrackingConfig):
        return value if value.enabled else None
    if not isinstance(value, dict):
        raise ValueError("Spin tracking must be an object")
    fields = {field.alias.casefold(): key for key, field in SpinTrackingConfig.model_fields.items()}
    normalized = {}
    for key, item in value.items():
        field = fields.get(str(key).casefold(), key)
        if field in normalized:
            raise ValueError(f"Duplicate Spin tracking field: {key}")
        normalized[field] = item
    settings = SpinTrackingConfig.model_validate(normalized, strict=True)
    return settings if settings.enabled else None


def spin_anomaly(protons, neutrons, charge, override=None):
    """G = (g-2)/2 for the tracked charge state, not a mass/charge proxy.

    Values for H+, D+, and 3He2+ use the usual bare-nucleus magnetic moments.
    PASS's own species catalog supplies the actual charge-state rest energy.
    """
    if override is not None:
        if not isfinite(override):
            raise ValueError("Anomaly G must be finite")
        return float(override)
    # The charge sign stays inside the signed normalized magnetic field.
    values = {
        (1, 0, 1): 1.79284734463,
        (1, 0, -1): 1.79284734463,
        (1, 1, 1): -0.1429872725,
        (2, 1, 2): -4.18415368,
        (0, 0, -1): 0.00115965218059,
        (0, 0, 1): 0.00115965218059,
    }
    try:
        return values[protons, neutrons, charge]
    except KeyError:
        raise ValueError(f"Spin tracking needs an explicit Anomaly G for (Z,N,Q)=({protons},{neutrons},{charge})") from None


def physical_solenoid_field(ks, bz, bl, length):
    """Return signed laboratory Bz in tesla, or None for legacy normalized KS."""
    if bz is None and bl is None:
        return None
    if (bz is not None and bl is not None) or ks != 0.:
        raise ValueError("Specify one of KS, Bz (T), or BL (T*m)")
    if not isfinite(length) or length <= const.eps:
        raise ValueError("A physical-field solenoid requires a positive finite Length (m)")
    field = float(bz) if bz is not None else float(bl) / length
    if not isfinite(field):
        raise ValueError("Physical solenoid field must be finite")
    return field


def require_cpu_spin_command(kind, name, parameters, spin_enabled, backend):
    """Fail closed for field models whose spin transport is not implemented."""
    key = str(kind).casefold()
    data = {str(k).casefold(): v for k, v in parameters.items()}
    if key == "spinmonitor" and not spin_enabled:
        raise ValueError(f"{name}: SpinMonitor requires Spin tracking.Enabled=true")
    if not spin_enabled:
        return
    if backend == "gpu":
        if key not in {
                "injection", "drift", "marker", "solenoid", "spinmonitor", "sbend", "quadrupole", "sextupole", "octupole", "multipole", "rfcavity"
        }:
            raise ValueError(f"{name}: GPU spin has no verified map for {kind}")
        if key == "solenoid" and (data.get("is field error") or data.get("is alignment error") or any(data.get("kil") or [])
                                  or any(data.get("kisl") or [])):
            raise ValueError(f"{name}: GPU spin pilot does not support solenoid overlays or misalignments")
    if key not in {
            "injection", "sortbunch", "reorganizebunch", "slicer", "drift", "marker", "sbend", "quadrupole", "sextupole", "octupole", "multipole",
            "solenoid", "rfcavity", "statmonitor", "distmonitor", "phaseadvancemonitor", "particlemonitor", "spinmonitor"
    }:
        raise ValueError(f"{name}: {kind} has no validated spin map; cannot track polarization through it")
    if key == "sbend" and (data.get("is ramping") or data.get("k0l ramping filepath")):
        raise ValueError(f"{name}: upstream PASS 0.6.3 does not apply SBend ramping inputs; supply the intended normalized strengths")
    if data.get("space charge") is not None:
        raise ValueError(f"{name}: internal space charge has no spin map; disable it for particle-level Spin tracking")
