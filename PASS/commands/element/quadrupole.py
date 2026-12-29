from functools import lru_cache
import logging

import numpy as np

from PASS.commands.command import Command
from PASS.commands.element.error import AlignmentErrors, FieldErrors
from PASS.commands.element.fringe import FRINGE_CUDA, _MagnetFringe
from PASS.commands.element.magnet_maps import _GpuBody, _launch_multipole_bunch, _prepare_multipole_coefficients, _invalid_thin_entry_cpu, _record_thin_losses_cpu
from PASS.commands.element.ramping import configure_magnet_ramping, refresh_magnet_strengths, update_magnet_strengths
from PASS.commands.spin.transport import multipole_end, spin_stepper
from PASS.utils.aperture import check_aperture_cpu, check_aperture_gpu
from PASS.utils.slicing import print_element_slicing, configure_element_slicing, run_body_slices, transport_dkd, transport_with_center
from PASS.core.simulation import Simulation
from PASS.core.beam import Beam
from PASS.core.bunch import BunchInfo, advance_reference_time
from PASS.core.particle import ParticlePool
from PASS.core.config import Config
from PASS.utils.logger import set_simple_logging, set_normal_logging, center_string
from PASS.utils.constants import const

logger = logging.getLogger(__name__)


def _matrix_direction_valid(px, py, dp):
    """Test stored momenta in double precision, as in the BMT map."""
    px, py, dp = (value.astype(np.float64, copy=False) for value in (px, py, dp))
    momentum_ratio = 1. + dp
    ps_sq = momentum_ratio**2 - px**2 - py**2
    return (momentum_ratio > 0.) & (ps_sq > 0.) & np.isfinite(ps_sq)


def _guard_matrix_center(p, bunch, on_center):
    """Exclude invalid field-error kicks before a coincident space-charge deposition."""
    if on_center is None:
        return None

    def checked():
        region = slice(bunch.start_idx, bunch.end_idx)
        tag = p.tag[region]
        valid = _matrix_direction_valid(p.px[region], p.py[region], p.dp[region])
        tag[:] = p.xp.where((tag > 0) & ~valid, -tag, tag)
        on_center()

    return checked


def _matrix_midpoint_cpu(u, pu, v, pv, dp, K, length, cos_theta, sin_theta):
    """Evaluate the two transverse momenta halfway along the linear map."""
    u, pu, v, pv, dp, K = (value.astype(np.float64, copy=False) for value in (u, pu, v, pv, dp, K))
    momentum_ratio = 1. + dp
    w = np.sqrt(np.abs(K))
    a = .5 * length * w
    zero = np.abs(K) < 1.e-15
    divisor = np.where(zero, 1., w)
    cf, sf = np.where(zero, 1., np.cos(a)), np.where(zero, .5 * length, np.sin(a) / divisor)
    cd, sd = np.where(zero, 1., np.cosh(a)), np.where(zero, .5 * length, np.sinh(a) / divisor)
    cu, su, cv, sv = (cf, sf, cd, sd) if np.all(K >= 0.) else (cd, sd, cf, sf)
    pum = -K * u * su * momentum_ratio + cu * pu
    pvm = K * v * sv * momentum_ratio + cv * pv
    return cos_theta * pum - sin_theta * pvm, sin_theta * pum + cos_theta * pvm


@Command.register("quadrupole")
class Quadrupole(Command):
    """Track a quadrupole with a linear matrix or exact drift-kick-drift slices."""

    def __init__(self, beam_id: int, sim: Simulation, **command_kwargs):
        kwargs = {k.lower(): v for k, v in command_kwargs.items()}

        self.beam_id = beam_id
        self.s = kwargs["s (m)"]
        self.length = kwargs["length (m)"]
        self.cmd_type = self.__class__.__name__
        self.cmd_name = kwargs["name"]
        self.field_errors = FieldErrors(kwargs)
        self.alignment_errors = AlignmentErrors(kwargs)
        self.fringe_maps = _MagnetFringe(kwargs, order=1)

        configure_magnet_ramping(self, kwargs, order=1)

        if self.length < 0.0:
            raise ValueError(f"The length of Quadrupole {self.cmd_name} is {self.length}, which should be >= 0")
        if self.length > const.eps:
            self.is_thick = True
        else:
            self.is_thick = False

        self.k1l = kwargs.get("k1l", 0.0)
        self.k1sl = kwargs.get("k1sl", 0.0)
        refresh_magnet_strengths(self)
        if self.ramp is None and abs(self.k1l) < const.eps and abs(self.k1sl) < const.eps:
            logger.warning(f"Quadrupole {self.cmd_name} has zero integrated strength (k1l=0, k1sl=0). It will act as a pure drift.")
        if self.ramp is None and abs(self.k1l) > const.eps and abs(self.k1sl) > const.eps:
            logger.warning(
                f"Quadrupole {self.cmd_name} has both normal and skew components (k1l={self.k1l}, k1sl={self.k1sl}). It will act as a combined quadrupole."
            )

        self.model = kwargs.get("model", "adaptive")
        if self.model not in ["adaptive", "drift-kick-drift-exact", "mat-kick-mat"]:
            raise ValueError(
                f"The model of Quadrupole {self.cmd_name} is {self.model}, which should be 'adaptive', 'drift-kick-drift-exact' or 'mat-kick-mat'.")
        if self.model == "adaptive":
            self.model = "mat-kick-mat"

        self.num_slice = kwargs.get("num slices", 1)
        if self.num_slice < 1:
            logger.warning(f"The number of slices of {self.cmd_name} is {self.num_slice}, which should be >= 1. It has been changed to 1 now.")
            self.num_slice = 1

        self.integrator = kwargs.get("integrator", "adaptive")
        if self.integrator not in ["adaptive", "uniform", "yoshida4"]:
            raise ValueError(
                f"The integrator of Quadrupole {self.cmd_name} is {self.integrator}, which should be 'adaptive', 'uniform' or 'yoshida4'.")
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
                    f"IsThick={self.is_thick}, K1L={self.k1l:.6f}, K1SL={self.k1sl:.6f}, "
                    f"NumSlice={self.num_slice:d}, Model={self.model:s}, Integrator={self.integrator:s}, "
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
                    knl, ksl = self.field_errors.combine([0., self.k1l], [0., self.k1sl])
                    multipole_end(self, beam, bunch, True, knl, ksl)
                self.fringe_maps.apply_cpu(self, beam, bunch, turn, True)
                self._track_quadrupole_cpu(beam, bunch, turn)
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
        """Derive per-length strengths and principal-axis matrix parameters."""
        self.k1 = self.k1l / self.length if self.is_thick else 0.
        self.k1s = self.k1sl / self.length if self.is_thick else 0.
        self.is_skew = bool(abs(self.k1s) > const.eps)
        theta = .5 * np.arctan2(-self.k1s, self.k1) if self.is_skew else 0.
        self.cos_theta, self.sin_theta = np.cos(theta), np.sin(theta)
        self.k_eff_base = np.hypot(self.k1, self.k1s) if self.is_skew else self.k1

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
                separate_fringe = self._sc_nodes or (self.model == "mat-kick-mat" and self.field_errors.active)
                if separate_fringe:
                    if getattr(beam.particles, "spin", None) is not None:
                        self._gpu_spin_edge(beam, bunch, True)
                    self.fringe_maps.apply_gpu(self, beam, bunch, turn, True)
                self._track_quadrupole_gpu(beam, bunch, turn)
                if separate_fringe:
                    self.fringe_maps.apply_gpu(self, beam, bunch, turn, False)
                    if getattr(beam.particles, "spin", None) is not None:
                        self._gpu_spin_edge(beam, bunch, False)
        finally:
            self.alignment_errors.exit_frame(self, beam, turn, masks, gpu=True)
        for bunch in beam.bunches:
            check_aperture_gpu(beam, bunch, self.aperture_type, self.aperture_value, self.s, turn)
            if abs(self.length) >= const.eps:
                advance_reference_time(bunch, self.length / (bunch.beta * const.c))
        return True

    def _gpu_spin_edge(self, beam, bunch, entrance):
        if not self.is_thick or self.fringe_maps.kill & (1 if entrance else 2):
            return
        import cupy as cp
        from PASS.commands.element.magnet_maps import _upload_coefficients
        from PASS.commands.spin.gpu_kernel_hooks import poly_device
        kn, ks, fact = _prepare_multipole_coefficients(self, [0., self.k1l], [0., self.k1sl])
        buffers = _upload_coefficients(self, "spin_edge", (kn, ks, fact), beam.particles.dtype, cp.cuda.runtime.getDevice())
        poly_device(beam, bunch, buffers, len(kn) - 1, 1. if entrance else -1., True)

    def _track_quadrupole_gpu(self, beam, bunch, turn):
        if self.is_thick and self.model == "mat-kick-mat":
            if self._sc_nodes or self.field_errors.active:
                from PASS.commands.element.error import _transport_matrix_errors
                body = _GpuBody(self, beam, bunch, turn)

                def matrix(length):
                    _launch_quadrupole_bunch(self,
                                             beam,
                                             bunch,
                                             length=length,
                                             num_slices=1,
                                             include_fringe=False,
                                             turn=turn,
                                             position=body.position if self._sc_nodes else self.s)

                def transport(ds, on_center):
                    if self.field_errors.active:
                        _transport_matrix_errors(
                            matrix,
                            lambda scale: self.field_errors.kick_gpu(beam.particles, bunch.start_idx, bunch.end_idx, scale, beam=beam, bunch=bunch),
                            ds, self.length, self.integrator, _guard_matrix_center(beam.particles, bunch, on_center))
                    else:
                        transport_with_center(matrix, ds, on_center)

                body.run(transport)
                return
            if abs(self.k1l) >= const.eps or abs(self.k1sl) >= const.eps:
                _launch_quadrupole_bunch(self, beam, bunch, turn=turn)
                return
        kn, ks, inv_fact = _prepare_multipole_coefficients(self, np.array([0., self.k1l]), np.array([0., self.k1sl]))
        if self._sc_nodes:
            body = _GpuBody(self, beam, bunch, turn)
            launch = body.multipole_stage(kn, ks, inv_fact)
            body.run(lambda ds, on_center: transport_dkd(launch, self.integrator, ds, on_center))
        else:
            all_zero = abs(self.k1l) < const.eps and abs(self.k1sl) < const.eps and not self.field_errors.active
            mode = 0 if not self.is_thick else 2 if all_zero else 1
            _launch_multipole_bunch(self, beam, bunch, turn, kn, ks, inv_fact, mode)

    def _track_quadrupole_cpu(self, beam: Beam, bunch: BunchInfo, turn: int):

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
            knl, ksl = self.field_errors.combine([0., self.k1l], [0., self.k1sl])
            invalid = _invalid_thin_entry_cpu(p, bunch, knl, ksl)
            if spin is not None:
                spin.multipole_kick(x, px, y, py, dp, knl, ksl)
            self._quadrupole_kick_cpu(self.k1l, self.k1sl, x, px, y, py, tag, mask, chi)
            self.field_errors.kick_cpu(x, px, y, py, tag)
            _record_thin_losses_cpu(p, bunch, invalid, self.s, turn)
            return

        if self._sc_nodes:

            def transport(ds, on_center):
                if self.model == "mat-kick-mat":
                    if self.field_errors.active:
                        on_center = _guard_matrix_center(p, bunch, on_center)
                    self._mat_kick_mat_cpu(x, px, y, py, z, dp, tag, chi, beta0, ds, on_center=on_center)
                else:
                    step = self._dkd_step_cpu if self.integrator == "uniform" else self._dkd_yoshida4_cpu
                    step(x, px, y, py, z, dp, tag, mask, ds, self.k1, self.k1s, chi, beta0, on_center=on_center)

            run_body_slices(self, beam, bunch, turn, transport)
            return

        if (abs(self.k1l) < const.eps and abs(self.k1sl) < const.eps) and not self.field_errors.active:
            self._drift_exact_cpu(self.length, x, px, y, py, z, dp, tag, mask, beta0)
        else:
            if self.model == "mat-kick-mat":
                ds = self.length / self.num_slice
                for _ in range(self.num_slice):
                    self._mat_kick_mat_cpu(x, px, y, py, z, dp, tag, chi, beta0, ds, spin=spin)
            else:  # drift-kick-drift-exact
                ds = self.length / self.num_slice
                for _ in range(self.num_slice):
                    if self.integrator == "uniform":
                        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds, self.k1, self.k1s, chi, beta0, spin=spin)
                    elif self.integrator == "yoshida4":
                        self._dkd_yoshida4_cpu(x, px, y, py, z, dp, tag, mask, ds, self.k1, self.k1s, chi, beta0, spin=spin)

        newly_lost = alive_before & (tag < 0)
        if np.any(newly_lost):
            lost_position = p.lost_position[start:end]
            lost_turn = p.lost_turn[start:end]
            lost_position[newly_lost] = self.s
            lost_turn[newly_lost] = turn

    def _mat_kick_mat_cpu(self, x, px, y, py, z, dp, tag, chi, beta0, ds, on_center=None, spin=None):

        def advance(length):
            self._matrix_cpu(x, px, y, py, z, dp, tag, chi, beta0, length, spin)

        if self.field_errors.active:
            from PASS.commands.element.error import _transport_matrix_errors
            _transport_matrix_errors(advance, lambda scale: self.field_errors.kick_cpu(x, px, y, py, tag, scale, spin=spin, dp=dp), ds, self.length,
                                     self.integrator, on_center)
        else:
            transport_with_center(advance, ds, on_center)

    @np.errstate(invalid="ignore", over="ignore", divide="ignore")
    def _matrix_cpu(self, x, px, y, py, z, dp, tag, chi, beta0, ds, spin):
        """Apply the linear map in the quadrupole's principal axes.

        K includes the particle momentum ratio. The z update uses the path
        length of the linearized trajectory; nonlinear pz terms are omitted."""
        L = ds
        valid = (tag > 0) & _matrix_direction_valid(px, py, dp)
        # A nonpositive momentum must not be used to build the map, even on a dead row.
        momentum_ratio = np.where(valid, 1.0 + dp, 1.0)
        cos_theta, sin_theta, k_eff_base, is_skew = self.cos_theta, self.sin_theta, self.k_eff_base, self.is_skew

        if is_skew:
            u = cos_theta * x + sin_theta * y
            pu = cos_theta * px + sin_theta * py
            v = -sin_theta * x + cos_theta * y
            pv = -sin_theta * px + cos_theta * py
        else:
            u = x
            pu = px
            v = y
            pv = py

        K = k_eff_base * chi / momentum_ratio

        K_zero_u = np.abs(K) < 1e-15
        positive = np.all(K > 0.0)
        negative = np.all(K < 0.0)
        if not np.any(K_zero_u) and (positive or negative):
            # Both planes share |K|; avoid evaluating unused np.where branches.
            sqrt_K = np.sqrt(np.abs(K))
            KL = sqrt_K * L
            if positive:
                Cu, Su = np.cos(KL), np.sin(KL) / sqrt_K
                Cv, Sv = np.cosh(KL), np.sinh(KL) / sqrt_K
            else:
                Cu, Su = np.cosh(KL), np.sinh(KL) / sqrt_K
                Cv, Sv = np.cos(KL), np.sin(KL) / sqrt_K
            K_v = -K
            K_zero_v = K_zero_u
        else:
            K_pos_u = K > 0.0
            K_neg_u = K < 0.0
            sqrt_K = np.sqrt(np.abs(K))
            KL = sqrt_K * L

            Cu = np.where(K_pos_u, np.cos(KL), np.cosh(KL))
            Su = np.where(K_pos_u, np.sin(KL) / np.where(K_zero_u, 1.0, sqrt_K), np.sinh(KL) / np.where(K_zero_u, 1.0, sqrt_K))
            Su = np.where(K_zero_u, L, Su)
            Cu = np.where(K_zero_u, 1.0, Cu)

            K_v = -K
            K_pos_v = K_v > 0.0
            K_neg_v = K_v < 0.0
            K_zero_v = np.abs(K_v) < 1e-15
            sqrt_Kv = np.sqrt(np.abs(K_v))
            KLv = sqrt_Kv * L

            Cv = np.where(K_pos_v, np.cos(KLv), np.cosh(KLv))
            Sv = np.where(K_pos_v, np.sin(KLv) / np.where(K_zero_v, 1.0, sqrt_Kv), np.sinh(KLv) / np.where(K_zero_v, 1.0, sqrt_Kv))
            Sv = np.where(K_zero_v, L, Sv)
            Cv = np.where(K_zero_v, 1.0, Cv)

        slope_u = pu / momentum_ratio
        slope_v = pv / momentum_ratio

        u_new = u * Cu + slope_u * Su
        pu_new = (-K * u * Su + slope_u * Cu) * momentum_ratio

        v_new = v * Cv + slope_v * Sv
        pv_new = (-K_v * v * Sv + slope_v * Cv) * momentum_ratio

        if is_skew:
            x_new = cos_theta * u_new - sin_theta * v_new
            px_new = cos_theta * pu_new - sin_theta * pv_new
            y_new = sin_theta * u_new + cos_theta * v_new
            py_new = sin_theta * pu_new + cos_theta * pv_new
        else:
            x_new = u_new
            px_new = pu_new
            y_new = v_new
            py_new = pv_new

        # Integrate the squared transverse slopes along the matrix trajectory.

        A = -K * u
        B = slope_u
        C_coeff = -K_v * v
        D = slope_v

        path_length_excess = np.zeros_like(x)

        # u-plane path length correction (Kx = K)
        Kx_nonzero = ~K_zero_u
        K_safe_u = np.where(K_zero_u, 1.0, K)
        path_length_excess = np.where(
            Kx_nonzero, path_length_excess + 0.5 * (-(A**2 * Cu * Su) / (2.0 * K_safe_u) + (B**2 * Cu * Su) / 2.0 + (A**2 * L) / (2.0 * K_safe_u) +
                                                    (B**2 * L) / 2.0 - (A * B * Cu**2) / K_safe_u + (A * B) / K_safe_u), path_length_excess)
        path_length_excess = np.where(K_zero_u, path_length_excess + 0.5 * B**2 * L, path_length_excess)

        # v-plane path length correction (Ky = K_v = -K)
        Ky_nonzero = ~K_zero_v
        K_safe_v = np.where(K_zero_v, 1.0, K_v)

        path_length_excess = np.where(
            Ky_nonzero,
            path_length_excess + 0.5 * (-(C_coeff**2 * Cv * Sv) / (2.0 * K_safe_v) + (D**2 * Cv * Sv) / 2.0 + (C_coeff**2 * L) / (2.0 * K_safe_v) +
                                        (D**2 * L) / 2.0 - (C_coeff * D * Cv**2) / K_safe_v + (C_coeff * D) / K_safe_v), path_length_excess)
        path_length_excess = np.where(K_zero_v, path_length_excess + 0.5 * D**2 * L, path_length_excess)

        # Keep the small path excess and velocity correction separate from L.
        inv_gamma_sq = max(0.0, 1.0 - beta0**2)
        beta_ratio_squared_change = -inv_gamma_sq * dp * (2.0 + dp) / momentum_ratio**2
        beta0_over_beta_minus_one = beta_ratio_squared_change / (np.sqrt(1.0 + beta_ratio_squared_change) + 1.0)
        delta_z = -path_length_excess - (L + path_length_excess) * beta0_over_beta_minus_one

        px_new, py_new = px_new.astype(px.dtype, copy=False), py_new.astype(py.dtype, copy=False)
        x_new, y_new, z_new = (value.astype(x.dtype, copy=False) for value in (x_new, y_new, z + delta_z))
        valid &= _matrix_direction_valid(px_new, py_new, dp) & np.isfinite(x_new) & np.isfinite(y_new) & np.isfinite(z_new)
        # In the focusing plane x'² + |K| x² is constant. The defocusing
        # plane's squared slope is convex, so its maximum is at an endpoint.
        # Skip midpoint work for beams safely inside the forward domain.
        bound = slope_u**2 + slope_v**2 + np.abs(K) * (u**2 + v**2) + (pu_new**2 + pv_new**2) / momentum_ratio**2
        if spin is not None or np.any(valid & ~(bound < .5)):
            pxm, pym = _matrix_midpoint_cpu(u, pu, v, pv, dp, K, L, cos_theta, sin_theta)
            valid &= _matrix_direction_valid(pxm, pym, dp)
        lost = (tag > 0) & ~valid
        tag[lost] = -tag[lost]
        if spin is not None and (self.k1 or self.k1s):
            spin.matrix_segment(px, py, dp, pxm, pym)
            spin.matrix_segment(pxm, pym, dp, px_new, py_new)
        active = valid
        active = slice(None) if np.all(active) else active
        x[active] = x_new[active]
        px[active] = px_new[active]
        y[active] = y_new[active]
        py[active] = py_new[active]
        z[active] = z_new[active]

    def _dkd_yoshida4_cpu(self, x, px, y, py, z, dp, tag, mask, ds, k1, k1s, chi, beta0, on_center=None, spin=None):
        """Compose three drift-kick-drift steps with Yoshida coefficients."""
        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z1, k1, k1s, chi, beta0, spin=spin)
        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z0, k1, k1s, chi, beta0, on_center=on_center, spin=spin)
        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z1, k1, k1s, chi, beta0, spin=spin)

    def _dkd_step_cpu(self, x, px, y, py, z, dp, tag, mask, ds, k1, k1s, chi, beta0, on_center=None, spin=None):
        """Apply one drift-kick-drift step; Yoshida composition may use negative ds."""
        self._drift_exact_cpu(ds * 0.5, x, px, y, py, z, dp, tag, mask, beta0)
        if spin is not None:
            normal, skew = np.array([0., k1]), np.array([0., k1s])
            if self.field_errors.active:
                normal, skew = self.field_errors.combine(normal * self.length, skew * self.length)
                normal, skew = normal / self.length, skew / self.length
            spin.multipole_kick(x, px, y, py, dp, normal * ds, skew * ds)
        self._quadrupole_kick_cpu(k1 * ds, k1s * ds, x, px, y, py, tag, mask, chi)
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

    def _quadrupole_kick_cpu(self, k1l_eff, k1sl_eff, x, px, y, py, tag, mask, chi):
        """Apply normal and skew kicks using integrated quadrupole strengths."""
        if abs(k1l_eff) < const.eps and abs(k1sl_eff) < const.eps:
            return

        active = tag > 0
        active = slice(None) if np.all(active) else active
        # Retain float64 coefficient arithmetic for float32 particle arrays.
        chi_k1l = np.float64(chi * k1l_eff)
        px[active] -= chi_k1l * x[active]
        py[active] += chi_k1l * y[active]

        if abs(k1sl_eff) > const.eps:
            chi_k1sl = np.float64(chi * k1sl_eff)
            px[active] += chi_k1sl * y[active]
            py[active] += chi_k1sl * x[active]


CUDA_REAL_PREAMBLE = r'''
#ifndef PASS_USE_FLOAT
#define PASS_USE_FLOAT 0
#endif
#if PASS_USE_FLOAT
using pass_real_t = float;
#else
using pass_real_t = double;
#endif
'''

QUAD_MATRIX_BODY = r'''
__device__ inline bool matrix_direction_valid(
    double px,
    double py,
    double dp
) {
    double momentum_ratio = 1. + dp;
    double ps_sq = momentum_ratio * momentum_ratio - px * px - py * py;
    return momentum_ratio > 0. && ps_sq > 0. && isfinite(ps_sq);
}

__device__ inline void matrix_midpoint(
    double u,
    double pu,
    double v,
    double pv,
    double dp,
    double K,
    double length,
    double ct,
    double st,
    double& pxm,
    double& pym
) {
    double momentum_ratio = 1. + dp, w = sqrt(fabs(K)), a = .5 * length * w;
    double cu, su, cv, sv;
    if (fabs(K) < 1.e-15) {
        cu = cv = 1.;
        su = sv = .5 * length;
    } else if (K > 0.) {
        cu = cos(a);
        su = sin(a) / w;
        cv = cosh(a);
        sv = sinh(a) / w;
    } else {
        cu = cosh(a);
        su = sinh(a) / w;
        cv = cos(a);
        sv = sin(a) / w;
    }
    double pum = -K * u * su * momentum_ratio + cu * pu;
    double pvm = K * v * sv * momentum_ratio + cv * pv;
    pxm = ct * pum - st * pvm;
    pym = st * pum + ct * pvm;
}

extern "C" __global__ void track_quadrupole_matrix(
    pass_real_t* __restrict__ x,
    pass_real_t* __restrict__ px,
    pass_real_t* __restrict__ y,
    pass_real_t* __restrict__ py,
    pass_real_t* __restrict__ z,
    const pass_real_t* __restrict__ dp,
    int* __restrict__ tag,
    float* __restrict__ lost_position,
    int* __restrict__ lost_turn,
    int start_index,
    int end_index,
    pass_real_t beta0,
    pass_real_t reference_beta_gamma,
    pass_real_t inv_gamma,
    pass_real_t ds,
    pass_real_t cos_theta,
    pass_real_t sin_theta,
    pass_real_t k_eff_base,
    int num_slice,
    pass_real_t s_position,
    int turn,
    const pass_real_t* kn,
    const pass_real_t* ks,
    const pass_real_t* inv_fact,
    int order,
    int fringe,
    int frngmax,
    int kill,
    pass_real_t f1,
    pass_real_t f2
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x + start_index;
    if (index >= end_index || tag[index] <= 0)
        return;

    pass_real_t xi = x[index], pxi = px[index];
    pass_real_t yi = y[index], pyi = py[index];
    pass_real_t zi = z[index], dpi = dp[index];
    pass_real_t one = (pass_real_t)1;

#if PASS_SPIN
    if (!(spin_kill & 1))
        sp.quad_edge(xi, pxi, yi, pyi, dpi, spin_k, spin_skew, 1.);
#endif
    if (!pass_fringe(xi, pxi, yi, pyi, zi, dpi, inv_gamma, kn, ks, inv_fact, order, fringe, frngmax, kill, f1, f2, true)) {
        tag[index] = -abs(tag[index]);
        lost_position[index] = s_position - ds * num_slice;
        lost_turn[index] = turn;
        return;
    }

    bool valid = matrix_direction_valid(pxi, pyi, dpi);
    for (int slice = 0; valid && slice < num_slice; ++slice) {
        pass_real_t momentum_ratio = one + dpi;
        pass_real_t u = cos_theta * xi + sin_theta * yi;
        pass_real_t pu = cos_theta * pxi + sin_theta * pyi;
        pass_real_t v = -sin_theta * xi + cos_theta * yi;
        pass_real_t pv = -sin_theta * pxi + cos_theta * pyi;

        pass_real_t K = k_eff_base / momentum_ratio;
        pass_real_t absK = fabs(K);
        pass_real_t sqrtK = sqrt(absK);
        pass_real_t KL = sqrtK * ds;
        pass_real_t Cu, Su;
        if (absK < (pass_real_t)1e-15) {
            Cu = one;
            Su = ds;
        } else if (K > (pass_real_t)0) {
            Cu = cos(KL);
            Su = sin(KL) / sqrtK;
        } else {
            Cu = cosh(KL);
            Su = sinh(KL) / sqrtK;
        }

        pass_real_t Kv = -K;
        pass_real_t absKv = fabs(Kv);
        pass_real_t sqrtKv = sqrt(absKv);
        pass_real_t KLv = sqrtKv * ds;
        pass_real_t Cv, Sv;
        if (absKv < (pass_real_t)1e-15) {
            Cv = one;
            Sv = ds;
        } else if (Kv > (pass_real_t)0) {
            Cv = cos(KLv);
            Sv = sin(KLv) / sqrtKv;
        } else {
            Cv = cosh(KLv);
            Sv = sinh(KLv) / sqrtKv;
        }

        pass_real_t slope_u = pu / momentum_ratio;
        pass_real_t slope_v = pv / momentum_ratio;
        pass_real_t A = -K * u;
        pass_real_t B = slope_u;
        pass_real_t C = -Kv * v;
        pass_real_t D = slope_v;

        pass_real_t path_length_excess = 0;
        if (absK < (pass_real_t)1e-15) {
            path_length_excess += (pass_real_t)0.5 * B * B * ds;
        } else {
            path_length_excess +=
                (pass_real_t)0.5 * (-(A * A * Cu * Su) / ((pass_real_t)2 * K) + (B * B * Cu * Su) / (pass_real_t)2 +
                                    (A * A * ds) / ((pass_real_t)2 * K) + (B * B * ds) / (pass_real_t)2 - (A * B * Cu * Cu) / K + (A * B) / K);
        }
        if (absKv < (pass_real_t)1e-15) {
            path_length_excess += (pass_real_t)0.5 * D * D * ds;
        } else {
            path_length_excess +=
                (pass_real_t)0.5 * (-(C * C * Cv * Sv) / ((pass_real_t)2 * Kv) + (D * D * Cv * Sv) / (pass_real_t)2 +
                                    (C * C * ds) / ((pass_real_t)2 * Kv) + (D * D * ds) / (pass_real_t)2 - (C * D * Cv * Cv) / Kv + (C * D) / Kv);
        }

        pass_real_t un = u * Cu + slope_u * Su;
        pass_real_t pun = (-K * u * Su + slope_u * Cu) * momentum_ratio;
        pass_real_t vn = v * Cv + slope_v * Sv;
        pass_real_t pvn = (-Kv * v * Sv + slope_v * Cv) * momentum_ratio;

        pass_real_t xn = cos_theta * un - sin_theta * vn;
        pass_real_t pxn = cos_theta * pun - sin_theta * pvn;
        pass_real_t yn = sin_theta * un + cos_theta * vn;
        pass_real_t pyn = sin_theta * pun + cos_theta * pvn;

        pass_real_t inv_gamma_sq = inv_gamma * inv_gamma;
        pass_real_t beta_ratio_squared_change = -inv_gamma_sq * dpi * ((pass_real_t)2 + dpi) / (momentum_ratio * momentum_ratio);
        pass_real_t beta0_over_beta_minus_one = beta_ratio_squared_change / (sqrt(one + beta_ratio_squared_change) + one);
        pass_real_t zn = zi + (-path_length_excess - (ds + path_length_excess) * beta0_over_beta_minus_one);
        valid = matrix_direction_valid(pxn, pyn, dpi) && isfinite(xn) && isfinite(yn) && isfinite(zn);
        if (!valid)
            break;

        // Bound squared slopes using the focusing invariant and defocusing endpoint values.
        pass_real_t bound =
            slope_u * slope_u + slope_v * slope_v + absK * (u * u + v * v) + (pun * pun + pvn * pvn) / (momentum_ratio * momentum_ratio);
        if (PASS_SPIN || !(bound < .5)) {
            double pxm, pym;
            matrix_midpoint(u, pu, v, pv, dpi, K, ds, cos_theta, sin_theta, pxm, pym);
            valid = matrix_direction_valid(pxm, pym, dpi);
            if (!valid)
                break;
#if PASS_SPIN
            sp.thin_dipole(pxi, pyi, dpi, pxm - pxi, pym - pyi);
            sp.thin_dipole(pxm, pym, dpi, pxn - pxm, pyn - pym);
#endif
        }
        xi = xn;
        pxi = pxn;
        yi = yn;
        pyi = pyn;
        zi = zn;
    }

    pass_real_t xb = xi, pxb = pxi, yb = yi, pyb = pyi, zb = zi;
    valid = valid && pass_fringe(xi, pxi, yi, pyi, zi, dpi, inv_gamma, kn, ks, inv_fact, order, fringe, frngmax, kill, f1, f2, false);
    if (!valid) {
        xi = xb;
        pxi = pxb;
        yi = yb;
        pyi = pyb;
        zi = zb;
        tag[index] = -abs(tag[index]);
        lost_position[index] = s_position;
        lost_turn[index] = turn;
    }
#if PASS_SPIN
    if (valid && !(spin_kill & 2))
        sp.quad_edge(xi, pxi, yi, pyi, dpi, spin_k, spin_skew, -1.);
#endif
    x[index] = xi;
    px[index] = pxi;
    y[index] = yi;
    py[index] = pyi;
    z[index] = zi;
}
'''


def _quad_spin_source():
    from PASS.commands.spin.gpu_kernel_hooks import SPIN_CUDA, extend_main, readonly_shadow
    s = extend_main(QUAD_MATRIX_BODY, "track_quadrupole_matrix", "index", ", double spin_k, double spin_skew, int spin_kill")
    return SPIN_CUDA + readonly_shadow(s)


@lru_cache(maxsize=None)
def _get_quadrupole_kernel(dtype, fringe_active=False, spin=False):
    try:
        import cupy as cp
    except (ImportError, OSError) as exc:
        raise RuntimeError("GPU quadrupole tracking requires the optional 'gpu' dependencies.") from exc

    dtype = np.dtype(dtype)
    return cp.RawKernel(
        CUDA_REAL_PREAMBLE + FRINGE_CUDA + (_quad_spin_source() if spin else QUAD_MATRIX_BODY),
        "track_quadrupole_matrix",
        options=("--std=c++14", f"-DPASS_USE_FLOAT={int(dtype == np.dtype(np.float32))}", f"-DPASS_ENABLE_FRINGE={int(fringe_active)}",
                 f"-DPASS_SPIN={int(spin)}"),
    )


def _launch_quadrupole_bunch(element, beam, bunch, length=None, num_slices=None, include_fringe=True, turn=0, position=None):
    """Apply the existing matrix kernel to one bunch at the current strengths."""
    import cupy as cp

    from PASS.commands.element.magnet_maps import _upload_coefficients

    n = bunch.end_idx - bunch.start_idx
    if n <= 0:
        return
    length = element.length if length is None else length
    num_slices = element.num_slice if num_slices is None else num_slices
    p = beam.particles
    order = 0
    buffers = (p.x, p.x, p.x)
    fringe_active = False
    if element.fringe_maps.active and include_fringe:
        coefficients = element.fringe_maps.coefficients(element)
        fringe_active = element.fringe_maps.enabled(*coefficients)
        if fringe_active:
            buffers = _upload_coefficients(element, "fringe", coefficients, p.dtype, cp.cuda.runtime.getDevice())
            order = len(coefficients[0]) - 1
    has_spin = getattr(p, 'spin', None) is not None
    kernel = _get_quadrupole_kernel(p.dtype.str, fringe_active)
    real = p.real
    threads = 256
    blocks = (n + threads - 1) // threads
    args = (p.x, p.px, p.y, p.py, p.z, p.dp, p.tag, p.lost_position, p.lost_turn, np.int32(bunch.start_idx), np.int32(bunch.end_idx),
            real(bunch.beta), real(bunch.beta * bunch.gamma), real(1.0 / bunch.gamma), real(length / num_slices), real(element.cos_theta),
            real(element.sin_theta), real(element.k_eff_base), np.int32(num_slices), real(element.s if position is None else position),
            np.int32(turn), *buffers, np.int32(order), *element.fringe_maps.arguments(real, fringe_active))
    if has_spin:
        from PASS.commands.spin.gpu_kernel_hooks import spin_launch_args
        shadow = _get_quadrupole_kernel(p.dtype.str, fringe_active, True)
        shadow((blocks, ), (threads, ), args + spin_launch_args(beam, bunch) +
               (np.float64(element.k1), np.float64(element.k1s), np.int32(element.fringe_maps.kill if include_fringe else 3)))
    kernel((blocks, ), (threads, ), args)
