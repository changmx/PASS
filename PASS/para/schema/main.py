"""Global simulation parameters (MainConfig).

Consumed by:
    - PASS.core.config.Config.load_input  (root-level keys)
    - PASS.core.beam.Beam._load_input     (is_beambeam)
    - PASS.core.bunch.BunchInfo._load_input  (gamma_t, protons, neutrons, charges, circumference)

All aliases must match the JSON keys the engine expects (case-insensitive).
"""

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field, ConfigDict, model_validator

from PASS.para.schema.spin import SpinTrackingConfig
from PASS.utils.input_snapshot import canonicalize_task_name, normalize_task_name


class TimingConfig(BaseModel):
    """Optional execution timing and progress reporting settings."""

    model_config = ConfigDict(populate_by_name=True)

    mode: Literal["off", "turn", "command", "synchronized-command"] = Field(
        default="command",
        alias="Mode",
        description="Timing mode: off, turn, command, or synchronized-command",
    )
    log_interval: int = Field(
        default=10,
        ge=1,
        alias="Log Interval",
        description="Print progress and ETA every N turns",
    )
    warmup_turns: int = Field(
        default=1,
        ge=0,
        alias="Warmup Turns",
        description="Initial turns excluded from ETA averaging",
    )
    include_io: bool = Field(
        default=True,
        alias="Include IO",
        description="Include command wall-time work such as file I/O where applicable",
    )


class MainConfig(BaseModel):
    """Global parameters for a PASS simulation.

    These appear at the root level of the input JSON file.
    """

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def normalize_task_name_field(cls, value):
        if isinstance(value, dict):
            return canonicalize_task_name(value, python_names=True)
        return value

    @property
    def output_name(self):
        """Compatibility view of the renamed run-folder field."""
        return self.task_name

    @property
    def output_subdirectory(self):
        """Compatibility view of the former output-subdirectory field."""
        return self.task_name

    @model_validator(mode="before")
    @classmethod
    def reject_removed_reference_clock(cls, value):
        if not isinstance(value, dict):
            return value
        legacy_keys = [key for key in value if str(key).casefold().replace("_", " ") == "reference clock"]
        if any(value[key] is not None for key in legacy_keys):
            raise ValueError("Reference clock input was removed. PASS now derives the clock from the ideal RF-only reference trajectory. "
                             "Remove this field and review or regenerate RF phase programs before rerunning.")
        if legacy_keys:
            return {key: item for key, item in value.items() if key not in legacy_keys}
        return value

    @model_validator(mode="before")
    @classmethod
    def reject_obsolete_space_charge_switch(cls, value):
        if isinstance(value, dict) and ("is_space_charge" in value or "Is space charge" in value):
            raise ValueError("the MainConfig space-charge switch was removed; use SpaceChargeConfig "
                             "and the top-level 'Space charge' block")
        return value

    # --- particle identity ---
    beam_name: str = Field(
        default="proton",
        alias="Beam Name",
        description="Arbitrary label for the beam species",
    )
    num_proton: int = Field(
        default=1,
        ge=0,
        alias="Number of Protons",
        description="Proton count per particle (0 for electron/positron)",
    )
    num_neutron: int = Field(
        default=0,
        ge=0,
        alias="Number of Neutrons",
        description="Neutron count per particle (>0 for ion)",
    )
    num_electron: int = Field(
        default=1,
        alias="Number of Charges",
        description="Charge count per particle (can be negative, not zero)",
    )

    # --- ring ---
    gamma_t: float = Field(
        default=7.635,
        alias="Transition Gamma",
        description="Transition gamma of the lattice",
    )
    circumference: float = Field(
        default=569.1,
        gt=0,
        alias="Circumference (m)",
        description="Ring circumference in meters",
    )

    # --- simulation control ---
    num_turns: int = Field(
        default=100,
        ge=1,
        alias="Number of turns",
        description="Total number of turns to simulate",
    )
    backend: str = Field(
        default="cpu",
        alias="Backend (gpu/cpu)",
        description="Compute backend: 'cpu' or 'gpu'",
    )
    particle_precision: Literal["float32", "float64"] = Field(
        default="float64",
        alias="Particle Precision",
        description="Storage precision for the six particle coordinates",
    )
    num_gpu: int = Field(
        default=1,
        ge=1,
        alias="Number of GPU devices",
        description="Number of GPU devices to use",
    )
    gpu_id: list[int] = Field(
        default_factory=lambda: [0],
        alias="Device Id",
        description="List of GPU device IDs",
    )
    output_dir: str = Field(
        default="./output",
        alias="Output directory",
        description="Root output directory (absolute or relative to input file)",
    )
    task_name: Annotated[str, BeforeValidator(normalize_task_name)] = Field(
        default="default",
        validate_default=True,
        alias="Task name",
        description="Task name used for its result folder; empty or 'default' (case-insensitive) generates YYYY_MM_DD_HH_MM",
    )
    is_plot: bool = Field(
        default=False,
        alias="Is plot figure",
        description="Whether to generate plots after simulation",
    )
    timing: TimingConfig = Field(
        default_factory=TimingConfig,
        alias="Timing",
        description="Execution timing and progress reporting settings",
    )

    spin_tracking: SpinTrackingConfig | None = Field(default=None, alias="Spin tracking")

    # --- optional module flags ---
    is_beambeam: bool = Field(
        default=False,
        alias="Is beam-beam",
        description="Obsolete placeholder; keep False and use the top-level Beam beam block",
    )
