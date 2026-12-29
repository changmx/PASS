import logging
import math

import numpy as np

from PASS.tool.particle_masses import tracking_mass_per_nucleon
from PASS.utils.constants import const
from PASS.utils.logger import set_simple_logging, set_normal_logging, center_string

logger = logging.getLogger(__name__)

# Every finite binary64 time is an integer multiple of its smallest subnormal.
_TICKS_PER_SECOND = math.ulp(0.).as_integer_ratio()[1]


def _time_ticks(seconds):
    """Represent one binary64 interval exactly in the reference clock."""
    if not math.isfinite(seconds):
        raise ValueError("Reference arrival time must be finite")
    numerator, denominator = float(seconds).as_integer_ratio()
    # Both denominators are powers of two.
    return numerator << (_TICKS_PER_SECOND.bit_length() - denominator.bit_length())


def advance_reference_time(bunch, elapsed):
    """Accumulate flight times without rounding the sum at each element."""
    if isinstance(bunch, BunchInfo):
        bunch._t0_ticks += _time_ticks(elapsed)
    else:
        # Preserve the public seconds interface for external bunch objects.
        bunch.t0 += elapsed


class BunchInfo:

    @property
    def t0(self) -> float:
        """Reference arrival in seconds, rounded to binary64 on read."""
        return self._t0_ticks / _TICKS_PER_SECOND

    @t0.setter
    def t0(self, seconds):
        self._t0_ticks = _time_ticks(seconds)

    def __init__(self, input_data: dict, bunch_id: int):

        self.start_idx: int = 0
        self.end_idx: int = 0
        self.slice_sets: dict[str, object] = {}
        self._load_input(input_data, bunch_id)

    def _load_input(self, data: dict, bunch_id: int) -> None:
        bunch_data = data["sequence"]["injection"][f"bunch{bunch_id}"]

        self.bunch_id = bunch_id
        self.Ek = bunch_data["kinetic energy per nucleon (ev/u)"]
        self.Nrp = int(bunch_data["number of real particles"])
        self.Np = int(bunch_data["number of macro particles"])
        self.sigma_z = bunch_data["sigma z (m)"]
        self.dp = bunch_data["sigma dp/p"]

        self.Np_sur = self.Np
        self.gamma_t = data.get("transition gamma")
        self.num_proton = int(data.get("number of protons"))
        self.num_neutron = int(data.get("number of neutrons"))
        self.num_charge = int(data.get("number of charges"))
        self.circum = data.get("circumference (m)")

        if self.Np == 0:
            self.ratio = 0.0
            # An empty group inherits the input weight before receiving particles.
            injection = data["sequence"]["injection"]
            for i in range(int(injection["harmonic number"])):
                source = injection[f"bunch{i}"]
                count = int(source["number of macro particles"])
                if count > 0:
                    self.ratio = int(source["number of real particles"]) / count
                    break
        else:
            self.ratio = self.Nrp / self.Np

        # --- Bunch grouping metadata (per-bunch relative z convention) ---
        # The beam harmonic number is declared once at the injection level
        # and means how many longitudinal groups the beam is organized into.
        self.harmonic_number = int(data["sequence"]["injection"]["harmonic number"])
        self.harmonic_id = int(bunch_data.get("harmonic id of this bunch", 0))
        if not (0 <= self.harmonic_id < self.harmonic_number):
            raise ValueError(f"bunch {bunch_id}: harmonic id {self.harmonic_id} out of "
                             f"range [0, {self.harmonic_number})")
        if self.num_proton == 0 and self.num_neutron == 0:  # electron or position
            if self.num_charge == -1:
                self.particle_type = "Electron"
            elif np.abs(self.num_charge) == 1:
                self.particle_type = "Position"
            else:
                raise ValueError(f"Incorrect charge number for electron or position: {self.num_charge}")
            self.qm_ratio = 1.0
        elif self.num_proton == 1 and self.num_neutron == 0:  # proton
            self.particle_type = "Proton"
            self.qm_ratio = 1.0
        else:  # other atomic nucleus
            self.particle_type = "Ion"
            self.qm_ratio = (np.abs(self.num_charge) / (self.num_proton + self.num_neutron))

        self.m0 = tracking_mass_per_nucleon(self.num_proton, self.num_neutron, self.num_charge)
        self.gamma = self.Ek / self.m0 + 1.0
        self.beta = np.sqrt(1.0 - 1.0 / self.gamma / self.gamma)
        # m0/c/c is in unit of eV, so gamma*m0/c/c*beta*c [unit: eV] = gamma*m0*beta/c [unit: eV] = gamma*m0*beta [unit:eV/c], so no need to multiply c again
        self.p0 = self.gamma * self.m0 * self.beta
        self.p0_kg = self.gamma * (self.m0 * const.e / (const.c * const.c)) * self.beta * const.c

        self.brho = self.p0_kg / (self.qm_ratio * const.e)

        self.t0 = 0.0

        self._register_slice_sets(data)

    def _register_slice_sets(self, data: dict) -> None:
        """Register all Slicer command configurations for this bunch.

        Every bunch gets the same named configuration.  The resulting
        SliceSet objects are independent so their runtime IDs and statistics
        cannot overwrite another bunch or another collective effect.
        """
        # Delayed import avoids the commands package importing BunchInfo while
        # the core beam/bunch modules are still being initialized.
        from PASS.commands.slicer import SliceSet

        sequence = data.get("sequence", {})
        for command_name, command_data in sequence.items():
            if not isinstance(command_data, dict):
                continue
            if str(command_data.get("command", "")).strip().lower() != "slicer":
                continue

            name = command_data.get("slice set")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Slicer command {command_name!r} requires a non-empty "
                                 "'slice set' name")
            name = name.strip()
            candidate = SliceSet.from_command(name, command_data, source_command=command_name)
            previous = self.slice_sets.get(name)
            if previous is not None:
                if previous.configuration() != candidate.configuration():
                    raise ValueError(f"SliceSet {name!r} is configured inconsistently by "
                                     f"commands {previous.source_command!r} and "
                                     f"{command_name!r}")
                continue
            self.slice_sets[name] = candidate

    def print(self) -> None:

        set_simple_logging()

        logger.info("")
        logger.info(center_string(s=f" Bunch{self.bunch_id} "))

        A = (self.num_proton or 0) + (self.num_neutron or 0)
        logger.info(f"Bunch ID: {self.bunch_id}")
        if self.particle_type == "Ion":
            logger.info(f"Particle Type: {self.particle_type} (Z={self.num_charge}), A={A}")
        else:
            logger.info(f"Particle Type: {self.particle_type}")
        logger.info(f"Kinetic Energy per Nucleon (MeV/u): {self.Ek/1e6:.6f}")
        logger.info(f"Number of Real Particles (1e9): {self.Nrp/1e9:.3f}")
        logger.info(f"Number of Macro Particles (1e6): {self.Np/1e6:.3f}")
        logger.info(f"Macro-to-Real ratio (1e3): {self.ratio/1e3:.6f}")
        logger.info(f"Rest mass per nucleon (MeV/c^2): {self.m0/1e6:.6f}")
        logger.info(f"Transition gamma: {self.gamma_t:.6f}")
        logger.info(f"Relativistic gamma: {self.gamma:.9f}")
        logger.info(f"Relativistic beta: {self.beta:.9f}")
        logger.info(f"Momentum per nucleon: {self.p0/1e6:.6f} MeV/c/u  ({self.p0_kg:.6e} kg·m/s/u)")
        logger.info(f"Circumference (m): {self.circum}")
        logger.info(f"BRho (T·m): {self.brho:.6f}")

        set_normal_logging()


def set_reference_energy(bunch, total_energy):
    """Set mutually consistent reference scalars; does not touch particles."""
    if not np.isfinite(total_energy) or total_energy <= bunch.m0:
        raise ValueError("Reference total energy must exceed rest energy")
    momentum = np.sqrt((total_energy - bunch.m0) * (total_energy + bunch.m0))
    bunch.Ek = float(total_energy - bunch.m0)
    bunch.gamma = float(total_energy / bunch.m0)
    bunch.beta = float(momentum / total_energy)
    bunch.p0 = float(momentum)
    bunch.p0_kg = float(momentum * const.e / const.c)
    bunch.brho = bunch.p0_kg / (bunch.qm_ratio * const.e)
