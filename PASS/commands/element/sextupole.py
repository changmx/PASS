import logging

import numpy as np

from PASS.commands.command import Command
from PASS.commands.element.error import AlignmentErrors, FieldErrors
from PASS.commands.element.fringe import _MagnetFringe
from PASS.commands.element.magnet_maps import _GpuBody, _launch_multipole_bunch, _prepare_multipole_coefficients, _invalid_thin_entry_cpu, _record_thin_losses_cpu
from PASS.commands.element.ramping import configure_magnet_ramping, refresh_magnet_strengths, update_magnet_strengths
from PASS.commands.spin.transport import multipole_end, spin_stepper
from PASS.utils.aperture import check_aperture_cpu, check_aperture_gpu
from PASS.utils.slicing import print_element_slicing, configure_element_slicing, run_body_slices, transport_dkd
from PASS.core.simulation import Simulation
from PASS.core.beam import Beam
from PASS.core.bunch import BunchInfo, advance_reference_time
from PASS.core.particle import ParticlePool
from PASS.core.config import Config
from PASS.utils.logger import set_simple_logging, set_normal_logging, center_string
from PASS.utils.constants import const

logger = logging.getLogger(__name__)


@Command.register("sextupole")
class Sextupole(Command):
    """Track normal and skew sextupoles with thin kicks or drift-kick-drift slices."""

    def __init__(self, beam_id: int, sim: Simulation, **command_kwargs):
        kwargs = {k.lower(): v for k, v in command_kwargs.items()}

        self.beam_id = beam_id
        self.s = kwargs["s (m)"]
        self.length = kwargs["length (m)"]
        self.cmd_type = self.__class__.__name__
        self.cmd_name = kwargs["name"]
        self.field_errors = FieldErrors(kwargs)
        self.alignment_errors = AlignmentErrors(kwargs)
        self.fringe_maps = _MagnetFringe(kwargs, order=2)

        configure_magnet_ramping(self, kwargs, order=2)

        if self.length < 0.0:
            raise ValueError(f"The length of Sextupole {self.cmd_name} is {self.length}, which should be >= 0")
        if self.length > const.eps:
            self.is_thick = True
        else:
            self.is_thick = False

        self.k2l = kwargs.get("k2l", 0.0)
        self.k2sl = kwargs.get("k2sl", 0.0)
        refresh_magnet_strengths(self)
        if self.ramp is None and abs(self.k2l) < const.eps and abs(self.k2sl) < const.eps:
            logger.warning(f"Sextupole {self.cmd_name} has zero integrated strength (k2l=0, k2sl=0). It will act as a pure drift.")
        if self.ramp is None and abs(self.k2l) > const.eps and abs(self.k2sl) > const.eps:
            logger.warning(
                f"Sextupole {self.cmd_name} has both normal and skew components (k2l={self.k2l}, k2sl={self.k2sl}). It will act as a combined sextupole."
            )

        self.num_slice = kwargs.get("num slices", 1)
        if self.num_slice < 1:
            logger.warning(f"The number of slices of {self.cmd_name} is {self.num_slice}, which should be >= 1. It has been changed to 1 now.")
            self.num_slice = 1

        self.integrator = kwargs.get("integrator", "adaptive")
        if self.integrator not in ["adaptive", "uniform", "yoshida4"]:
            raise ValueError(
                f"The integrator of Sextupole {self.cmd_name} is {self.integrator}, which should be 'adaptive', 'uniform' or 'yoshida4'.")
        if self.integrator == "adaptive":
            self.integrator = "uniform"

        self.aperture_type: str = kwargs.get("aperture type", "off").lower()
        self.aperture_value: list = kwargs.get("aperture value", [])
        if not isinstance(self.aperture_value, list):
            raise ValueError(f"Aperture value of {self.cmd_name} must be a list, but got {type(self.aperture_value)}")

        configure_element_slicing(self, sim, kwargs)
        super().__init__()

    def print(self):
        set_simple_logging()
        logger.info(f"S={self.s:.4f}, Command={self.cmd_type:s}, Name={self.cmd_name:s}, Length={self.length:.4f}, "
                    f"IsThick={self.is_thick}, K2L={self.k2l:.6f}, K2SL={self.k2sl:.6f}, "
                    f"NumSlice={self.num_slice:d}, Integrator={self.integrator:s}, "
                    f"ApertureType={self.aperture_type:s}, ApertureValue={self.aperture_value}")
        if self.ramp is not None:
            logger.info("  Ramping: %s; entry-time sampling; effective slices=%d; files=%s", self.ramp.summary(),
                        self.slice_plan.num_slices if self.is_thick else 1, ", ".join(str(path) for path in self.ramp.sources))
        print_element_slicing(self)
        set_normal_logging()

    def execute_cpu(self, sim):
        beam = sim.beams[self.beam_id]
        turn = sim.state.turn
        masks = self.alignment_errors.enter_frame(self, beam, turn)
        try:
            for bunch in beam.bunches:
                if bunch.end_idx <= bunch.start_idx:
                    continue
                if self.ramp is not None:
                    self.update_strengths(bunch.t0)
                if getattr(beam.particles, "spin", None) is not None:
                    knl, ksl = self.field_errors.combine([0., 0., self.k2l], [0., 0., self.k2sl])
                    multipole_end(self, beam, bunch, True, knl, ksl)
                self.fringe_maps.apply_cpu(self, beam, bunch, turn, True)
                self._track_sextupole_cpu(beam, bunch, turn)
                self.fringe_maps.apply_cpu(self, beam, bunch, turn, False)
                if getattr(beam.particles, "spin", None) is not None:
                    multipole_end(self, beam, bunch, False, knl, ksl)
        finally:
            self.alignment_errors.exit_frame(self, beam, turn, masks)
        for bunch in beam.bunches:
            check_aperture_cpu(beam, bunch, self.aperture_type, self.aperture_value, self.s, turn)
            if abs(self.length) >= const.eps:
                advance_reference_time(bunch, self.length / (bunch.beta * const.c))
        return True

    def update_strengths(self, reference_time, offset=0.):
        """Update current nominal strengths from the prescribed physical time."""
        update_magnet_strengths(self, reference_time, offset)

    def _refresh_strengths(self):
        """Derive per-length strengths from the current integrated strengths."""
        self.k2 = self.k2l / self.length if self.is_thick else 0.
        self.k2s = self.k2sl / self.length if self.is_thick else 0.

    def execute_gpu(self, sim):
        beam = sim.beams[self.beam_id]
        turn = sim.state.turn
        masks = self.alignment_errors.enter_frame(self, beam, turn, gpu=True)
        try:
            for bunch in beam.bunches:
                if bunch.end_idx <= bunch.start_idx:
                    continue
                if self.ramp is not None:
                    self.update_strengths(bunch.t0)
                separate_fringe = self._sc_nodes
                if separate_fringe:
                    self.fringe_maps.apply_gpu(self, beam, bunch, turn, True)
                self._track_sextupole_gpu(beam, bunch, turn)
                if separate_fringe:
                    self.fringe_maps.apply_gpu(self, beam, bunch, turn, False)
        finally:
            self.alignment_errors.exit_frame(self, beam, turn, masks, gpu=True)
        for bunch in beam.bunches:
            check_aperture_gpu(beam, bunch, self.aperture_type, self.aperture_value, self.s, turn)
            if abs(self.length) >= const.eps:
                advance_reference_time(bunch, self.length / (bunch.beta * const.c))
        return True

    def _track_sextupole_gpu(self, beam, bunch, turn):
        normal, skew = np.zeros(3), np.zeros(3)
        normal[2], skew[2] = self.k2l, self.k2sl
        kn, ks, inv_fact = _prepare_multipole_coefficients(self, normal, skew)
        if self._sc_nodes:
            body = _GpuBody(self, beam, bunch, turn)
            launch = body.multipole_stage(kn, ks, inv_fact)
            body.run(lambda ds, on_center: transport_dkd(launch, self.integrator, ds, on_center))
        else:
            all_zero = abs(self.k2l) < const.eps and abs(self.k2sl) < const.eps and not self.field_errors.active
            mode = 0 if not self.is_thick else 2 if all_zero else 1
            _launch_multipole_bunch(self, beam, bunch, turn, kn, ks, inv_fact, mode)

    def _track_sextupole_cpu(self, beam: Beam, bunch: BunchInfo, turn: int):

        beta0 = bunch.beta
        start = bunch.start_idx
        end = bunch.end_idx

        p = beam.particles
        x = p.x[start:end]
        px = p.px[start:end]
        y = p.y[start:end]
        py = p.py[start:end]
        z = p.z[start:end]
        dp = p.dp[start:end]
        tag = p.tag[start:end]
        if end <= start:
            return

        spin = spin_stepper(beam, bunch, self)
        alive_before = tag > 0

        # chi = q/q0 * m0/m  (for same-species beam, chi = 1)
        chi = 1.0

        mask = (tag > 0).astype(np.float64)

        if not self.is_thick:
            knl, ksl = self.field_errors.combine([0., 0., self.k2l], [0., 0., self.k2sl])
            invalid = _invalid_thin_entry_cpu(p, bunch, knl, ksl)
            if spin is not None:
                spin.multipole_kick(x, px, y, py, dp, knl, ksl)
            self._sextupole_kick_cpu(self.k2l, self.k2sl, x, px, y, py, tag, mask, chi)
            self.field_errors.kick_cpu(x, px, y, py, tag)
            _record_thin_losses_cpu(p, bunch, invalid, self.s, turn)
            return

        if self._sc_nodes:
            step = self._dkd_step_cpu if self.integrator == "uniform" else self._dkd_yoshida4_cpu

            def transport(ds, on_center):
                step(x, px, y, py, z, dp, tag, mask, ds, self.k2, self.k2s, chi, beta0, on_center=on_center)

            run_body_slices(self, beam, bunch, turn, transport)
            return

        if (abs(self.k2l) < const.eps and abs(self.k2sl) < const.eps) and not self.field_errors.active:
            self._drift_exact_cpu(self.length, x, px, y, py, z, dp, tag, mask, beta0)
        else:
            ds = self.length / self.num_slice
            for _ in range(self.num_slice):
                if self.integrator == "uniform":
                    self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds, self.k2, self.k2s, chi, beta0, spin=spin)
                elif self.integrator == "yoshida4":
                    self._dkd_yoshida4_cpu(x, px, y, py, z, dp, tag, mask, ds, self.k2, self.k2s, chi, beta0, spin=spin)

        newly_lost = alive_before & (tag < 0)
        if np.any(newly_lost):
            lost_position = p.lost_position[start:end]
            lost_turn = p.lost_turn[start:end]
            lost_position[newly_lost] = self.s
            lost_turn[newly_lost] = turn

    def _dkd_yoshida4_cpu(self, x, px, y, py, z, dp, tag, mask, ds, k2, k2s, chi, beta0, on_center=None, spin=None):
        """Compose three drift-kick-drift steps with Yoshida coefficients."""
        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z1, k2, k2s, chi, beta0, spin=spin)
        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z0, k2, k2s, chi, beta0, on_center=on_center, spin=spin)
        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z1, k2, k2s, chi, beta0, spin=spin)

    def _dkd_step_cpu(self, x, px, y, py, z, dp, tag, mask, ds, k2, k2s, chi, beta0, on_center=None, spin=None):
        """Apply one drift-kick-drift step; Yoshida composition may use negative ds."""
        self._drift_exact_cpu(ds * 0.5, x, px, y, py, z, dp, tag, mask, beta0)
        if spin is not None:
            normal, skew = np.array([0., 0., k2]), np.array([0., 0., k2s])
            if self.field_errors.active:
                normal, skew = self.field_errors.combine(normal * self.length, skew * self.length)
                normal, skew = normal / self.length, skew / self.length
            spin.multipole_kick(x, px, y, py, dp, normal * ds, skew * ds)
        self._sextupole_kick_cpu(k2 * ds, k2s * ds, x, px, y, py, tag, mask, chi)
        self.field_errors.kick_cpu(x, px, y, py, tag, ds / self.length)
        if on_center is not None:
            on_center()
        self._drift_exact_cpu(ds * 0.5, x, px, y, py, z, dp, tag, mask, beta0)

    def _drift_exact_cpu(self, L, x, px, y, py, z, dp, tag, mask, beta0):
        """Advance live particles in a straight, field-free region."""
        if abs(L) < const.eps:
            return

        momentum_ratio = 1.0 + dp
        pz_sq = momentum_ratio**2 - px**2 - py**2

        valid = pz_sq > 0.0
        alive = tag > 0
        tag[alive & ~valid] = -np.abs(tag[alive & ~valid])
        # Preserve every positive longitudinal momentum; only invalid rows need a safe divisor.
        pz_sq_safe = np.where(valid, pz_sq, 1.0)
        pz = np.sqrt(pz_sq_safe)
        inv_pz = 1.0 / pz

        # Rationalize 1 - beta0/beta * p/pz to retain high-energy time slip.
        inv_gamma_sq = max(0.0, 1.0 - beta0**2)
        transverse_momentum_squared = px * px + py * py
        energy_ratio = np.sqrt(inv_gamma_sq + (1.0 - inv_gamma_sq) * momentum_ratio**2)
        slip = (dp * (2.0 + dp) * inv_gamma_sq - transverse_momentum_squared) / (pz * (pz + energy_ratio))

        # A particle that becomes invalid at this drift exits immediately;
        # do not transport it with the stale entry mask.
        active = alive & valid
        active = slice(None) if np.all(active) else active
        x[active] += np.float64(L) * px[active] * inv_pz[active]
        y[active] += np.float64(L) * py[active] * inv_pz[active]
        z[active] += np.float64(L) * slip[active]

    def _sextupole_kick_cpu(self, k2l_eff, k2sl_eff, x, px, y, py, tag, mask, chi):
        """Apply normal and skew kicks using integrated sextupole strengths."""
        if abs(k2l_eff) < const.eps and abs(k2sl_eff) < const.eps:
            return

        active = tag > 0
        active = slice(None) if np.all(active) else active
        x_live, y_live = x[active], y[active]
        x2 = x_live * x_live
        y2 = y_live * y_live
        xy = x_live * y_live

        if abs(k2l_eff) > const.eps:
            chi_k2l = np.float64(chi * k2l_eff)
            half_chi_k2l = 0.5 * chi_k2l
            px[active] -= half_chi_k2l * (x2 - y2)
            py[active] += chi_k2l * xy

        if abs(k2sl_eff) > const.eps:
            chi_k2sl = np.float64(chi * k2sl_eff)
            half_chi_k2sl = 0.5 * chi_k2sl
            px[active] += chi_k2sl * xy
            py[active] += half_chi_k2sl * (x2 - y2)
