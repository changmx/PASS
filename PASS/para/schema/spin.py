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

    NIST CODATA 2022 bare nuclear moments and mass ratios give
    G = (mu/mu_N) * (m/m_p) / (2 * Z * I) - 1 for spin quantum number I.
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
        (1, 1, 1): -0.14298726968,
        (2, 1, 2): -4.18415374991,
        (0, 0, -1): 0.00115965218046,
        (0, 0, 1): 0.00115965218046,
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


def _require_uniform_gpu_solenoid(name, data, space_charge_enabled):
    """Check the pure-field constraint before any GPU kernel is launched."""
    for key in ("kil", "kisl", "field error knl", "field error ksl"):
        if key in data and not isinstance(data[key], list):
            raise ValueError(f"{name}: {key} must be a list of multipole coefficients")
    overlay = any(data.get("kil", [])) or any(data.get("kisl", []))
    field_error = data.get("is field error") and (any(data.get("field error knl", [])) or any(data.get("field error ksl", [])))
    misaligned = data.get("is alignment error") and any(data.get(key) for key in ("alignment dx (m)", "alignment dy (m)", "alignment dpsi (rad)"))
    if overlay or field_error or misaligned or (space_charge_enabled and data.get("space charge") is not None):
        raise ValueError(
            f"{name}: GPU solenoids with spin tracking or a physical field require a pure aligned uniform field without internal space charge")


def require_cpu_spin_command(kind, name, parameters, spin_enabled, backend, *, space_charge_enabled=False):
    """Fail closed for field models whose spin transport is not implemented."""
    key = str(kind).casefold()
    data = {str(k).casefold(): v for k, v in parameters.items()}
    if key == "spinmonitor" and not spin_enabled:
        raise ValueError(f"{name}: SpinMonitor requires Spin tracking.Enabled=true")
    if backend == "gpu" and key == "solenoid" and (spin_enabled or data.get("bz (t)") is not None or data.get("bl (t*m)") is not None):
        _require_uniform_gpu_solenoid(name, data, space_charge_enabled)
    if not spin_enabled:
        return
    supported = {
        "injection", "drift", "marker", "solenoid", "spinmonitor", "sbend", "quadrupole", "sextupole", "octupole", "multipole", "rfcavity", "kicker",
        "exciter", "acdipole", "bump"
    }
    if backend == "cpu":
        supported.update({"sortbunch", "reorganizebunch", "slicer", "statmonitor", "distmonitor", "phaseadvancemonitor", "particlemonitor"})
    if key not in supported:
        raise ValueError(f"{name}: {kind} has no validated spin map; cannot track polarization through it")
    if key == "sbend" and (data.get("is ramping") or data.get("k0l ramping file") or data.get("k0l ramping filepath")):
        raise ValueError(f"{name}: SBend ramping is unsupported; supply the intended normalized strength")
    if key == "kicker" and data.get("is ramping"):
        raise ValueError(f"{name}: Kicker ramping is unsupported; use Bump for a time-dependent magnetic kick")
    if data.get("space charge") is not None:
        raise ValueError(f"{name}: internal space charge has no spin map; disable it for particle-level Spin tracking")
