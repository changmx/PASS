from functools import lru_cache
import logging

import numpy as np

from PASS.commands.command import Command
from PASS.commands.element.error import AlignmentErrors, FieldErrors
from PASS.commands.element.magnet_maps import FORWARD_MOMENTUM_CUDA, _GpuBody, _compile_stage_kernel, _launch_multipole_bunch, _prepare_multipole_coefficients, _invalid_thin_entry_cpu, _record_thin_losses_cpu
from PASS.commands.spin.transport import multipole_polynomial, spin_stepper
from PASS.utils.aperture import check_aperture_cpu, check_aperture_gpu
from PASS.utils.slicing import print_element_slicing, configure_element_slicing, run_body_slices, transport_dkd
from PASS.core.simulation import Simulation
from PASS.core.beam import Beam
from PASS.core.bunch import BunchInfo, advance_reference_time
from PASS.core.particle import ParticlePool
from PASS.core.config import Config
from PASS.utils.logger import set_simple_logging, set_normal_logging, center_string
from PASS.utils.constants import const, _build_yoshida_cuda_constants
from PASS.utils.compute_kinematics import compute_particle_beta

logger = logging.getLogger(__name__)


@Command.register("sbend")
class SBend(Command):
    """Track a sector bend with nonlinear entrance and exit maps.

    The body uses exact drift-kick-drift or rot-kick-rot integration. The latter
    includes curvature in the polar drift. Edge maps reverse the fringe field
    at exit while keeping the wedge field unchanged. See docs/element/dipole."""

    def __init__(self, beam_id: int, sim: Simulation, **command_kwargs):
        kwargs = {k.lower(): v for k, v in command_kwargs.items()}

        self.beam_id = beam_id
        self.s = kwargs["s (m)"]
        self.length = kwargs["length (m)"]
        self.cmd_type = self.__class__.__name__
        self.cmd_name = kwargs["name"]
        self.field_errors = FieldErrors(kwargs)
        self.alignment_errors = AlignmentErrors(kwargs)

        if self.length < 0.0:
            raise ValueError(f"The length of SBend {self.cmd_name} is {self.length}, which should be >= 0")
        if self.length > const.eps:
            self.is_thick = True
        else:
            self.is_thick = False

        self.k0l = kwargs["k0l"]
        if self.is_thick:
            if abs(self.k0l) < const.eps:
                self.rho = 0.0
                self.h = 0.0
                self.k0 = 0.0
            else:
                self.rho = self.length / self.k0l
                self.h = self.k0l / self.length
                self.k0 = self.k0l / self.length
        else:
            self.rho = 0.0
            self.h = 0.0
            self.k0 = 0.0

        self.e1 = kwargs.get("e1 (rad)", 0.0)
        self.e2 = kwargs.get("e2 (rad)", 0.0)
        self.hgap = kwargs.get("hgap (m)", 0.0)
        self.fint = kwargs.get("fint", 0.0)
        self.fintx = kwargs.get("fintx", 0.0)
        if self.fintx <= 0.0:
            self.fintx = self.fint

        self.is_ramping = kwargs.get("is ramping", False)
        self.k0l_ramping_filepath = kwargs.get("k0l ramping file", kwargs.get("k0l ramping filepath"))

        self.num_slice = kwargs.get("num slices", 1)
        if self.num_slice < 1:
            logger.warning(f"The number of slices of {self.cmd_name} is {self.num_slice}, which should be >= 1. It has been changed to 1 now.")
            self.num_slice = 1

        self.model = kwargs.get("model", "adaptive")
        if self.model not in ["adaptive", "drift-kick-drift-exact", "rot-kick-rot"]:
            raise ValueError(
                f"The model of SBend {self.cmd_name} is {self.model}, which should be 'adaptive', 'drift-kick-drift-exact' or 'rot-kick-rot'.")
        if self.model == "adaptive":
            self.model = "rot-kick-rot"

        self.integrator = kwargs.get("integrator", "adaptive")
        if self.integrator not in ["adaptive", "uniform", "yoshida4"]:
            raise ValueError(f"The integrator of SBend {self.cmd_name} is {self.integrator}, which should be 'adaptive', 'uniform' or 'yoshida4'.")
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
                    f"IsThick={self.is_thick}, K0L={self.k0l:.4f}, E1={self.e1:.4f}, E2={self.e2:.4f}, HGap={self.hgap:.4f}, "
                    f"FInt={self.fint:.4f}, FIntX={self.fintx:.4f}, IsFieldError={self.field_errors.enabled}, "
                    f"IsRamping={self.is_ramping}, NumSlice={self.num_slice:d}, Model={self.model:s}, Integrator={self.integrator:s}, "
                    f"ApertureType={self.aperture_type:s}, ApertureValue={self.aperture_value}")
        print_element_slicing(self)
        set_normal_logging()

    def execute_cpu(self, sim):
        beam = sim.beams[self.beam_id]
        turn = sim.state.turn
        masks = self.alignment_errors.enter_frame(self, beam, turn)
        try:
            for bunch in beam.bunches:
                self._track_bend_cpu(beam, bunch, turn)
        finally:
            self.alignment_errors.exit_frame(self, beam, turn, masks)
        for bunch in beam.bunches:
            check_aperture_cpu(beam, bunch, self.aperture_type, self.aperture_value, self.s, turn)
            if abs(self.length) >= const.eps:
                advance_reference_time(bunch, self.length / (bunch.beta * const.c))
        return True

    def execute_gpu(self, sim):
        beam = sim.beams[self.beam_id]
        turn = sim.state.turn
        masks = self.alignment_errors.enter_frame(self, beam, turn, gpu=True)
        try:
            if self.field_errors.active or self._sc_nodes:
                for bunch in beam.bunches:
                    self._track_bend_body_gpu(beam, bunch, turn)
            else:
                launch_dipole(self, sim)
        finally:
            self.alignment_errors.exit_frame(self, beam, turn, masks, gpu=True)
        for bunch in beam.bunches:
            check_aperture_gpu(beam, bunch, self.aperture_type, self.aperture_value, self.s, turn)
            if abs(self.length) >= const.eps:
                advance_reference_time(bunch, self.length / (bunch.beta * const.c))
        return True

    def _track_bend_body_gpu(self, beam, bunch, turn):
        if bunch.end_idx <= bunch.start_idx:
            return
        if not self.is_thick:
            kn, ks, inv_fact = _prepare_multipole_coefficients(self, [self.k0l], [0.0])
            _launch_multipole_bunch(self, beam, bunch, turn, kn, ks, inv_fact, 0)
            return
        body = _GpuBody(self, beam, bunch, turn)
        params = np.array([self.h, self.k0, self.e1, self.e2, self.hgap, self.fint, self.fintx, int(self.model == "rot-kick-rot")])
        has_spin = getattr(beam.particles, "spin", None) is not None
        # The nominal dipole already has its own fringe. Only add the distributed errors here.
        coeff = (params, *_prepare_multipole_coefficients(self, [0.], [0.])) if has_spin else (params, np.zeros(1), np.zeros(1), np.ones(1))
        shadow = _bend_spin_stage_kernel(*body.key) if has_spin else None
        launch_stage = body.stage(_bend_stage_kernel(*body.key), coeff, use_double=True, spin_kernel=shadow)

        def launch(length, action):
            if self.field_errors.active and action in (0, 1):
                # Both models include the spin effect of the field errors in stage 1.
                launch_stage(length, 1)
                self.field_errors.kick_gpu(beam.particles, bunch.start_idx, bunch.end_idx, length / self.length)
                if action == 0:
                    launch_stage(length, 2)
            else:
                launch_stage(length, action)

        launch(0.0, 3)
        body.run(lambda ds, on_center: transport_dkd(launch, self.integrator, ds, on_center))
        launch(0.0, 4)

    def _track_bend_cpu(self, beam: Beam, bunch: BunchInfo, turn: int):
        if bunch.end_idx <= bunch.start_idx:
            return
        spin = spin_stepper(beam, bunch, self)
        if not self.is_thick:
            # Thin lens: there is a field kick but no rotation of the design frame.
            p = beam.particles
            region = slice(bunch.start_idx, bunch.end_idx)
            kn, ks = self.field_errors.combine([self.k0l], [0.])
            invalid = _invalid_thin_entry_cpu(p, bunch, kn, ks)
            if spin is not None:
                spin.multipole_kick(p.x[region], p.px[region], p.y[region], p.py[region], p.dp[region], kn, ks)
            self._thin_kick_cpu(self.k0l, beam, bunch)
            self.field_errors.kick_cpu(p.x[region], p.px[region], p.y[region], p.py[region], p.tag[region])
            _record_thin_losses_cpu(p, bunch, invalid, self.s, turn)
            return

        beta0 = bunch.beta
        gamma0 = bunch.gamma
        start = bunch.start_idx
        end = bunch.end_idx

        p = beam.particles
        x = p.x[start:end]
        px = p.px[start:end]
        y = p.y[start:end]
        py = p.py[start:end]
        stored_z = p.z[start:end]
        # Static maps depend on z only through additive time-of-flight changes.
        # Sum their small increments separately before rounding the stored z once.
        z = stored_z if self._sc_nodes else np.zeros_like(stored_z)
        dp = p.dp[start:end]
        tag = p.tag[start:end]

        # RKR's internal rotations carry a large reference bending momentum.
        # Round only the completed static map, not each cancelling substep.
        precise_rkr = self.model == "rot-kick-rot" and not self._sc_nodes and p.dtype == np.float32
        stored_transverse = (x, px, y, py)
        if precise_rkr:
            x, px, y, py = (coordinate.astype(np.float64) for coordinate in stored_transverse)
            z = np.zeros_like(stored_z, dtype=np.float64)
            dp = dp.astype(np.float64)

        alive_before = tag > 0

        # chi = q/q0 * m0/m  (for same-species beam, chi = 1)
        # PASS currently tracks single-species beams, so chi = 1
        chi = 1.0

        mask = (tag > 0).astype(np.float64)

        self._edge_entry_cpu(x, px, y, py, z, dp, tag, mask, self.e1, self.fint, self.hgap, self.k0, self.h, chi, beta0, gamma0, spin=spin)

        # Absolute errors are distributed over the body in the magnet's local axes.
        error_edges = spin is not None and spin.edges and self.field_errors.active
        if error_edges:
            kn, ks, _ = _prepare_multipole_coefficients(self, [0.], [0.])
            spin.multipole_edge(x, px, y, py, dp, kn, ks, 1.)

        if self._sc_nodes:
            entry_lost = alive_before & (tag <= 0)
            p.lost_position[start:end][entry_lost] = self.s - self.length
            p.lost_turn[start:end][entry_lost] = turn
            if self.model == "rot-kick-rot":
                step = self._rkr_uniform_cpu if self.integrator == "uniform" else self._rkr_yoshida4_cpu
            else:
                step = self._dkd_step_cpu if self.integrator == "uniform" else self._dkd_yoshida4_cpu

            def transport(ds, on_center):
                step(x, px, y, py, z, dp, tag, mask, ds, self.h, self.k0, chi, beta0, on_center=on_center)

            run_body_slices(self, beam, bunch, turn, transport)
            # Preserve body/node loss coordinates; the final block records exit losses only.
            alive_before = tag > 0
        else:
            ds = self.length / self.num_slice
            # Without intervening errors the vertical field and p_y are constant throughout the body.
            uniform_spin = spin is not None and self.model == "rot-kick-rot" and not self.field_errors.active and abs(self.k0) >= const.eps
            if uniform_spin:
                px_body = px.copy()
            for _ in range(self.num_slice):
                if self.model == "drift-kick-drift-exact":
                    if self.integrator == "uniform":
                        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds, self.h, self.k0, chi, beta0, spin=spin)
                    elif self.integrator == "yoshida4":
                        self._dkd_yoshida4_cpu(x, px, y, py, z, dp, tag, mask, ds, self.h, self.k0, chi, beta0, spin=spin)
                elif self.model == "rot-kick-rot":
                    if self.integrator == "uniform":
                        self._rkr_uniform_cpu(x, px, y, py, z, dp, tag, mask, ds, self.h, self.k0, chi, beta0, spin=spin)
                    elif self.integrator == "yoshida4":
                        self._rkr_yoshida4_cpu(x, px, y, py, z, dp, tag, mask, ds, self.h, self.k0, chi, beta0, spin=spin)
            if uniform_spin:
                spin.uniform_segment(1, px_body, py, dp, frame_angle=self.h * self.length, px_final=px)

        if error_edges:
            spin.multipole_edge(x, px, y, py, dp, kn, ks, -1.)
        self._edge_exit_cpu(x, px, y, py, z, dp, tag, mask, self.e2, self.fintx, self.hgap, self.k0, self.h, chi, beta0, gamma0, spin=spin)

        if not self._sc_nodes:
            stored_z += z
        if precise_rkr:
            for stored, calculated in zip(stored_transverse, (x, px, y, py)):
                stored[:] = calculated

        newly_lost = alive_before & (tag < 0)
        if np.any(newly_lost):
            lost_position = p.lost_position[start:end]
            lost_turn = p.lost_turn[start:end]
            lost_position[newly_lost] = self.s
            lost_turn[newly_lost] = turn

    # Entry edge: YRotation(-e1) → DipoleFringe → Wedge(-e1, K0)

    def _edge_entry_cpu(self, x, px, y, py, z, dp, tag, mask, e1, fint, hgap, k0, h, chi, beta0, gamma0, spin=None):
        """Apply entrance rotation, fringe and wedge maps in that order.

        The fringe map retains geometric focusing when fint or hgap is zero."""

        has_angle = abs(e1) > const.eps
        has_fringe = abs(k0) > const.eps

        if not has_angle and not has_fringe:
            return

        if has_angle:
            self._y_rotation_cpu(x, px, y, py, z, dp, tag, mask, -e1, beta0, spin=spin)

        if has_fringe:
            self._dipole_fringe_cpu(x, px, y, py, z, dp, tag, mask, fint, hgap, k0, chi, beta0, spin=spin)

        if has_angle:
            self._wedge_cpu(x, px, y, py, z, dp, tag, mask, -e1, k0, chi, beta0, spin=spin)

    # Exit edge: Wedge(-e2, K0) → DipoleFringe(-K0) → YRotation(-e2)

    def _edge_exit_cpu(self, x, px, y, py, z, dp, tag, mask, e2, fintx, hgap, k0, h, chi, beta0, gamma0, spin=None):
        """Apply exit wedge, fringe and rotation maps in that order.

        Only the fringe uses -k0: the field transition reverses at exit, whereas
        the wedge still rotates through the same uniform magnetic field."""

        has_angle = abs(e2) > const.eps
        # Reverse the fringe field transition at exit.
        k0_fringe = -k0  # for DipoleFringe only
        # DipoleFringe is called whenever k0 != 0, regardless of fint/hgap
        has_fringe = abs(k0_fringe) > const.eps

        if not has_angle and not has_fringe:
            return

        # Wedge(-e2, k0)
        if has_angle:
            self._wedge_cpu(x, px, y, py, z, dp, tag, mask, -e2, k0, chi, beta0, spin=spin)

        # Fringe(-k0)
        if has_fringe:
            self._dipole_fringe_cpu(x, px, y, py, z, dp, tag, mask, fintx, hgap, k0_fringe, chi, beta0, spin=spin)

        if has_angle:
            self._y_rotation_cpu(x, px, y, py, z, dp, tag, mask, -e2, beta0, spin=spin)

    # Reference-frame rotation about the y axis.

    def _y_rotation_cpu(self, x, px, y, py, z, dp, tag, mask, angle, beta0, spin=None):
        """Rotate the reference frame about the y axis.

        Use pz = sqrt((1+dp)**2 - px**2 - py**2) and the exact relativistic
        time factor sqrt((1+dp)**2 + 1/(beta0**2 * gamma0**2))."""
        # Direct physical angle: angle > 0 rotates frame clockwise (viewed from +y).
        # YRotation formula: px' = cos*px - sin*pz  (standard rotation)
        sin_angle = np.sin(angle)
        cos_angle = np.cos(angle)
        tan_angle = np.tan(angle)

        momentum_ratio = 1.0 + dp
        pz_sq = momentum_ratio**2 - px**2 - py**2

        valid = pz_sq > 0.0
        alive = tag > 0
        tag[alive & ~valid] = -np.abs(tag[alive & ~valid])
        pz_sq_safe = np.maximum(pz_sq, const.eps)
        pz = np.sqrt(pz_sq_safe)

        rotation_denominator = 1.0 + tan_angle * px / pz
        safe_rotation_denominator = np.where(np.abs(rotation_denominator) < const.eps, const.eps, rotation_denominator)

        # normalized_energy = 1/beta0 + ptau = sqrt((1+δ)² + 1/(β0²·γ0²))
        gamma0_sq = 1.0 / (1.0 - beta0**2) if beta0 < 1.0 else 1e30
        normalized_energy = np.sqrt(momentum_ratio**2 + 1.0 / (beta0**2 * gamma0_sq))

        x_new = x / (cos_angle * safe_rotation_denominator)
        px_new = cos_angle * px - sin_angle * pz
        y_new = y - tan_angle * x * py / (pz * safe_rotation_denominator)
        z_new = z + beta0 * tan_angle * x * normalized_energy / (pz * safe_rotation_denominator)

        if spin is not None:
            spin.frame(1, -angle)
        # Mask writes directly so lost rows retain their coordinates even when candidates contain NaN.
        active = alive & valid
        np.copyto(x, x_new, where=active)
        np.copyto(px, px_new, where=active)
        np.copyto(y, y_new, where=active)
        np.copyto(z, z_new, where=active)

    # DipoleFringe (nonlinear fringe field)
    # Finite-gap fringe generating function
    # §1.10.9, Eq. 1.194-1.195

    def _dipole_fringe_cpu(self, x, px, y, py, z, dp, tag, mask, fint, hgap, k0, chi, beta0, spin=None):
        """Apply the thin fringe map from the dipole generating function.

        Position corrections start at O(y**2); the vertical momentum kick
        includes linear focusing. See the dipole physics documentation."""
        b0 = k0 * chi  # normalized dipole strength × charge factor

        fh = hgap * fint  # hgap is half-gap, so fh = half_gap * fint
        fsad = 1.0 / (72.0 * fh) if fh > const.eps else 0.0
        k0w = b0

        inv_beta0 = 1.0 / beta0

        momentum_ratio = 1.0 + dp
        momentum_ratio_squared = momentum_ratio**2
        pz_sq = momentum_ratio_squared - px**2 - py**2

        valid = pz_sq > 0.0
        alive = tag > 0
        tag[alive & ~valid] = -np.abs(tag[alive & ~valid])
        pz_sq_safe = np.maximum(pz_sq, const.eps)
        pz = np.sqrt(pz_sq_safe)
        inv_pz = 1.0 / pz
        inverse_abs_momentum_ratio = 1.0 / np.sqrt(momentum_ratio_squared)
        # Exact energy factor: negative_normalized_energy = -(1/beta0 + ptau)
        # Exact: 1/beta0 + ptau = sqrt((1+delta)^2 + 1/(beta0^2 * gamma0^2))
        gamma0_sq = 1.0 / (1.0 - beta0**2) if beta0 < 1.0 else 1e30
        negative_normalized_energy = -np.sqrt(momentum_ratio**2 + 1.0 / (beta0**2 * gamma0_sq))

        c2 = k0w * fh * 2.0
        c3 = k0w**2 * fsad * inverse_abs_momentum_ratio

        slope_x = px * inv_pz
        slope_y = py * inv_pz
        slope_xy = slope_x * slope_y
        one_plus_slope_y_squared = 1.0 + slope_y**2
        slope_x_squared = slope_x**2
        inv_one_plus_slope_y_squared = 1.0 / one_plus_slope_y_squared

        # PTC-compatible generating function: the fringe term is proportional
        # to pz (the slope derivatives below still use 1/pz).
        fi0 = np.arctan(slope_x * inv_one_plus_slope_y_squared) - c2 * (1.0 + slope_x_squared * (1.0 + one_plus_slope_y_squared)) * pz
        cos_fi0 = np.cos(fi0)
        cos_fi0_safe = np.where(np.abs(cos_fi0) < const.eps, const.eps, cos_fi0)
        co2 = k0w / (cos_fi0_safe**2)
        co1 = co2 / (1.0 + (slope_x * inv_one_plus_slope_y_squared)**2) * inv_one_plus_slope_y_squared
        co3 = co2 * c2

        fi1 = co1 - co3 * 2.0 * slope_x * (1.0 + one_plus_slope_y_squared) * pz
        fi2 = -2.0 * co1 * slope_xy * inv_one_plus_slope_y_squared - co3 * 2.0 * slope_x * slope_xy * pz
        fi3 = -co3 * (1.0 + slope_x_squared * (1.0 + one_plus_slope_y_squared))

        kx = fi1 * (1.0 + slope_x_squared) * inv_pz + fi2 * slope_xy * inv_pz - fi3 * slope_x
        ky = fi1 * slope_xy * inv_pz + fi2 * one_plus_slope_y_squared * inv_pz - fi3 * slope_y
        kz = fi1 * negative_normalized_energy * slope_x * (inv_pz**2) + fi2 * negative_normalized_energy * slope_y * (
            inv_pz**2) - fi3 * negative_normalized_energy * inv_pz

        # new_y: solve implicit equation y_f = 2y / (1 + sqrt(1 - 2*ky*y))
        discriminant = 1.0 - 2.0 * ky * y
        discriminant = np.maximum(discriminant, 0.0)
        new_y = 2.0 * y / (1.0 + np.sqrt(discriminant))

        new_x = x + 0.5 * kx * new_y**2
        new_py = py - 4.0 * c3 * new_y**3 - k0w * np.tan(fi0) * new_y
        new_z = z + beta0 * (0.5 * kz * new_y**2 + c3 * new_y**4 * (inverse_abs_momentum_ratio**2) * negative_normalized_energy)

        active = alive & valid
        if spin is not None and spin.edges:
            spin.magnetic_kick(px, (py + new_py) / 2., dp, 0., 0., b0 * (y + new_y) / 2., transverse_kick=False)
        np.copyto(x, new_x, where=active)
        np.copyto(y, new_y, where=active)
        np.copyto(py, new_py, where=active)
        np.copyto(z, new_z, where=active)

    # Wedge (edge angle: geometric rotation + dipole focusing kick)
    # Wedge map in normalized momentum coordinates

    def _wedge_cpu(self, x, px, y, py, z, dp, tag, mask, theta, k0, chi, beta0, spin=None):
        """Apply the wedge rotation in the dipole field.

        With zero field this reduces to a rotation of the reference frame."""
        b1 = k0 * chi

        # The geometric wedge rotation is the inverse of the face rotation.
        if abs(b1) < const.eps:
            self._y_rotation_cpu(x, px, y, py, z, dp, tag, mask, -theta, beta0, spin=spin)
            return

        gamma0 = 1.0 / np.sqrt(1.0 - beta0**2) if beta0 < 1.0 else 1e30
        reference_beta_gamma = beta0 * gamma0
        particle_beta = compute_particle_beta(momentum_ratio=1.0 + dp, reference_beta_gamma=reference_beta_gamma)
        beta_over_beta0 = particle_beta / beta0

        momentum_ratio = 1.0 + dp
        pz_sq = momentum_ratio**2 - px**2 - py**2

        valid = pz_sq > 0.0
        alive = tag > 0
        tag[alive & ~valid] = -np.abs(tag[alive & ~valid])
        pz_sq_safe = np.maximum(pz_sq, const.eps)
        pz = np.sqrt(pz_sq_safe)

        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)

        # new_px: Eq. 1.197
        new_px = px * cos_theta + (pz - b1 * x) * sin_theta

        new_pz_sq = momentum_ratio**2 - new_px**2 - py**2
        new_pz_sq = np.maximum(new_pz_sq, const.eps)
        new_pz = np.sqrt(new_pz_sq)

        # new_x: Eq. 1.196
        denom = new_pz + pz * cos_theta - px * sin_theta
        denom_safe = np.where(np.abs(denom) < const.eps, const.eps, denom)

        new_x = (x * cos_theta + (x * px * np.sin(2.0 * theta) + sin_theta**2 * (2.0 * x * pz - b1 * x**2)) / denom_safe)

        # Evaluate theta + D via its half-angle to retain the small field contribution.
        field_angle = 2. * np.arctan2(b1 * x * sin_theta, denom_safe)
        delta_y = py * field_angle / b1
        path_length = momentum_ratio * field_angle / b1
        if spin is not None:
            spin.uniform_segment(1, px, py, dp, b1 * path_length, theta)

        active = alive & valid
        np.copyto(x, new_x, where=active)
        np.copyto(px, new_px, where=active)
        np.add(y, delta_y, out=y, where=active)
        np.subtract(z, path_length / beta_over_beta0, out=z, where=active)

    def _dkd_yoshida4_cpu(self, x, px, y, py, z, dp, tag, mask, ds, h, k0, chi, beta0, on_center=None, spin=None):
        """Compose three drift-kick-drift steps with Yoshida coefficients."""
        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z1, h, k0, chi, beta0, spin=spin)
        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z0, h, k0, chi, beta0, on_center=on_center, spin=spin)
        self._dkd_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z1, h, k0, chi, beta0, spin=spin)

    def _dkd_step_cpu(self, x, px, y, py, z, dp, tag, mask, ds, h, k0, chi, beta0, on_center=None, spin=None):
        """Apply one drift-kick-drift step; Yoshida composition may use negative ds."""
        self._drift_exact_cpu(ds * 0.5, x, px, y, py, z, dp, tag, mask, beta0)
        if spin is not None:
            # The coincident fields share a single BMT rotation at the total kick midpoint.
            bx, by = 0., chi * k0 * ds * (1. + h * x)
            if self.field_errors.active:
                error = multipole_polynomial(x, y, self.field_errors.knl, self.field_errors.ksl) * (ds / self.length)
                bx, by = error.imag, by + error.real
            px_mid = px + .5 * (h * ds * (1. + dp) - by)
            spin.magnetic_kick(px_mid, py + .5 * bx, dp, bx, by, transverse_kick=False, frame_y=h * ds)
        self._dipole_kick_cpu(ds, x, px, y, py, z, dp, tag, mask, h, k0, chi, beta0)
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
        pz_sq[~valid] = 1.0
        pz = np.sqrt(pz_sq, out=pz_sq)
        inv_pz = 1.0 / pz

        # Rationalize 1 - beta0/beta * p/pz to retain high-energy time slip.
        inv_gamma_sq = max(0.0, 1.0 - beta0**2)
        transverse_momentum_squared = px * px + py * py
        energy_ratio = np.sqrt(inv_gamma_sq + (1.0 - inv_gamma_sq) * momentum_ratio**2)
        slip = (dp * (2.0 + dp) * inv_gamma_sq - transverse_momentum_squared) / (pz * (pz + energy_ratio))

        active = alive & valid
        # Keep contiguous arithmetic for finite drift factors; zero times NaN needs masked writes.
        if np.isfinite(L) and np.all(valid) and np.all(np.isfinite(slip)):
            L_mask = L * active
            x += L_mask * px * inv_pz
            y += L_mask * py * inv_pz
            z += L_mask * slip
        else:
            np.copyto(x, x + np.float64(L) * px * inv_pz, where=active)
            np.copyto(y, y + np.float64(L) * py * inv_pz, where=active)
            np.copyto(z, z + np.float64(L) * slip, where=active)

    def _dipole_kick_cpu(self, L, x, px, y, py, z, dp, tag, mask, h, k0, chi, beta0):
        """Apply curvature, dipole and weak-focusing kicks.

        The longitudinal kick includes the particle-dependent beta0/particle_beta factor."""
        if abs(L) < const.eps:
            return

        momentum_ratio = 1.0 + dp
        active = tag > 0

        # px kick: Eq. 1.189
        np.add(px, np.float64(L) * (h * momentum_ratio - chi * k0 - chi * k0 * h * x), out=px, where=active)

        # Path-length correction uses beta0/particle_beta.
        gamma0 = 1.0 / np.sqrt(1.0 - beta0**2) if beta0 < 1.0 else 1e30
        reference_beta_gamma = beta0 * gamma0
        particle_beta = compute_particle_beta(momentum_ratio=momentum_ratio, reference_beta_gamma=reference_beta_gamma)
        beta0_over_beta = beta0 / particle_beta
        np.subtract(z, np.float64(L) * beta0_over_beta * h * x, out=z, where=active)

    def _polar_drift_cpu(self, L, x, px, y, py, z, dp, tag, mask, beta0, h):
        """Drift in curved coordinates, including the (1 + h*x) Jacobian.

        The caller uses the straight exact drift when h is zero to avoid 1/h."""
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

        rho = 1.0 / h
        bend_angle = h * L
        cos_angle = np.cos(bend_angle)
        sin_angle = np.sin(bend_angle)
        sin_half_angle = np.sin(0.5 * bend_angle)

        inv_pz = 1.0 / pz
        pxt = px * inv_pz
        denom = cos_angle - sin_angle * pxt
        denom_safe = np.where(np.abs(denom) < const.eps, const.eps, denom)
        inverse_rotation_denominator = 1.0 / denom_safe
        pst = (x + rho) * sin_angle * inv_pz * inverse_rotation_denominator

        new_x = (x + rho * (2.0 * sin_half_angle**2 + sin_angle * pxt)) * inverse_rotation_denominator
        new_px = cos_angle * px + sin_angle * pz
        new_y = y + pst * py

        # Particle path length is (1 + dp) * pst.
        inv_gamma_sq = max(0.0, 1.0 - beta0**2)
        beta_ratio_squared_change = -inv_gamma_sq * dp * (2.0 + dp) / momentum_ratio**2
        beta0_over_beta_minus_one = beta_ratio_squared_change / (np.sqrt(1.0 + beta_ratio_squared_change) + 1.0)
        particle_path_length = momentum_ratio * pst

        active = alive & valid
        np.add(z, (L - particle_path_length) - particle_path_length * beta0_over_beta_minus_one, out=z, where=active)

        np.copyto(x, new_x, where=active)
        np.copyto(px, new_px, where=active)
        np.copyto(y, new_y, where=active)

    def _rkr_drift_cpu(self, L, x, px, y, py, z, dp, tag, mask, beta0, h, k0, chi):
        """Compose polar drifts and dipole kicks with Yoshida coefficients.

        Adjacent drifts are merged. For zero curvature, use the straight drift."""
        if abs(L) < const.eps:
            return

        # h = 0 → straight drift (k0 = 0 for sector bends when h = 0)
        if abs(h) < const.eps:
            self._drift_exact_cpu(L, x, px, y, py, z, dp, tag, mask, beta0)
            return

        d1 = const.yoshida_z1 * L * 0.5
        d2 = (const.yoshida_z1 + const.yoshida_z0) * L * 0.5
        k1_w = const.yoshida_z1 * k0 * chi * L
        k0_w = const.yoshida_z0 * k0 * chi * L

        self._polar_drift_cpu(d1, x, px, y, py, z, dp, tag, mask, beta0, h)
        px -= k1_w * (tag > 0).astype(mask.dtype, copy=False)

        self._polar_drift_cpu(d2, x, px, y, py, z, dp, tag, mask, beta0, h)
        px -= k0_w * (tag > 0).astype(mask.dtype, copy=False)

        self._polar_drift_cpu(d2, x, px, y, py, z, dp, tag, mask, beta0, h)
        px -= k1_w * (tag > 0).astype(mask.dtype, copy=False)

        self._polar_drift_cpu(d1, x, px, y, py, z, dp, tag, mask, beta0, h)

    def _rkr_kick_cpu(self, L, x, px, y, py, z, dp, tag, mask, h, k0, chi, beta0):
        """Apply the outer weak-focusing kick; curvature and dipole kicks belong to the inner map."""
        if abs(L) < const.eps:
            return

        active = tag > 0

        # Weak focusing: dpx = -chi * k0 * h * x * L
        np.subtract(px, np.float64(L) * chi * k0 * h * x, out=px, where=active)

    def _rkr_step_cpu(self, x, px, y, py, z, dp, tag, mask, ds, h, k0, chi, beta0, on_center=None, spin=None):
        """Single DKD step for rot-kick-rot model."""

        # Split only the spin sampling. At fixed x and y the momentum kicks commute, spin rotations need not.
        split_spin = spin is not None and self.field_errors.active and abs(k0) >= const.eps
        if split_spin:
            px_in = px.copy()
        self._rkr_drift_cpu(ds * 0.5, x, px, y, py, z, dp, tag, mask, beta0, h, k0, chi)
        self._rkr_kick_cpu(ds, x, px, y, py, z, dp, tag, mask, h, k0, chi, beta0)
        if split_spin:
            half_focus = .5 * ds * chi * k0 * h * x
            px_mid = px + half_focus
            spin.uniform_segment(1, px_in, py, dp, frame_angle=h * ds * .5, px_final=px_mid)
            scale = ds / self.length
            spin.multipole_kick(x, px_mid, y, py, dp, self.field_errors.knl * scale, self.field_errors.ksl * scale)
        self.field_errors.kick_cpu(x, px, y, py, tag, ds / self.length, spin=None if split_spin else spin, dp=dp)
        if on_center is not None:
            on_center()
        if split_spin:
            px_in = px + half_focus
        self._rkr_drift_cpu(ds * 0.5, x, px, y, py, z, dp, tag, mask, beta0, h, k0, chi)
        if split_spin:
            spin.uniform_segment(1, px_in, py, dp, frame_angle=h * ds * .5, px_final=px)

    def _rkr_uniform_cpu(self, x, px, y, py, z, dp, tag, mask, ds, h, k0, chi, beta0, on_center=None, spin=None):
        """Apply one symmetric rot-kick-rot slice."""
        self._rkr_step_cpu(x, px, y, py, z, dp, tag, mask, ds, h, k0, chi, beta0, on_center=on_center, spin=spin)

    def _rkr_yoshida4_cpu(self, x, px, y, py, z, dp, tag, mask, ds, h, k0, chi, beta0, on_center=None, spin=None):
        """Compose three rot-kick-rot steps with Yoshida coefficients."""
        self._rkr_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z1, h, k0, chi, beta0, spin=spin)
        self._rkr_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z0, h, k0, chi, beta0, on_center=on_center, spin=spin)
        self._rkr_step_cpu(x, px, y, py, z, dp, tag, mask, ds * const.yoshida_z1, h, k0, chi, beta0, spin=spin)

    # Thin lens kick (for zero-length bend)

    def _thin_kick_cpu(self, k0l, beam: Beam, bunch: BunchInfo):
        """Apply a thin dipole kick for zero-length bend."""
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

        mask = (tag > 0).astype(np.float64)
        chi = 1.0
        beta0 = bunch.beta

        px -= chi * k0l * mask
        # For thin bend with h: px += h*k0l*(1+dp) but if length=0, h is undefined
        # so we only apply the dipole kick


CUDA_REAL_PREAMBLE = _build_yoshida_cuda_constants() + f'''
#ifndef PASS_USE_FLOAT
#define PASS_USE_FLOAT 0
#endif
#if PASS_USE_FLOAT
using pass_bend_particle_t = float;
#if PASS_DIPOLE_MODEL == 1
// RKR substeps cancel reference-scale rotations; retain their small remainder.
using pass_real_t = double;
#else
using pass_real_t = float;
#endif
// Particle state remains FP32; this type is reserved for the sensitive
// polar-coordinate map where rho+x and pz-related divisions lose FP32 bits.
using pass_high_precision_t = double;
#else
using pass_bend_particle_t = double;
using pass_real_t = double;
using pass_high_precision_t = double;
#endif
#define PASS_EPS ((pass_real_t){const.eps:.17g})
#ifndef PASS_DIPOLE_MODEL
#define PASS_DIPOLE_MODEL 0
#endif
#ifndef PASS_DIPOLE_INTEGRATOR
#define PASS_DIPOLE_INTEGRATOR 0
#endif
#ifndef PASS_DIPOLE_THIN
#define PASS_DIPOLE_THIN 0
#endif
#define PASS_DIPOLE_INLINE __forceinline__
'''

DIPOLE_BODY = FORWARD_MOMENTUM_CUDA + r'''
__device__ PASS_DIPOLE_INLINE bool d_drift(
    pass_real_t& x,
    pass_real_t& px,
    pass_real_t& y,
    pass_real_t& py,
    pass_real_t& z,
    pass_real_t dp,
    int& tag,
    float* lp,
    int* lt,
    int i,
    double L,
    pass_real_t beta0_over_beta,
    pass_real_t reference_beta_gamma,
    pass_real_t s0,
    int turn
) {
    // Match the CPU epsilon guard; exact equality is unsafe for floating-point
    // slice lengths (especially after Yoshida scaling).
    if (fabs(L) < PASS_EPS || tag <= 0)
        return tag > 0;
    pass_real_t momentum_ratio = (pass_real_t)1 + dp;
    pass_real_t pz_squared = momentum_ratio * momentum_ratio - px * px - py * py;
    if (!(pz_squared > (pass_real_t)0)) {
        tag = -abs(tag);
        lp[i] = (float)s0;
        lt[i] = turn;
        return false;
    }
    pass_real_t pz = sqrt(pz_squared);
    pass_real_t inv_pz = (pass_real_t)1 / pz;
    pass_real_t inv_gamma_sq = (pass_real_t)1 / ((pass_real_t)1 + reference_beta_gamma * reference_beta_gamma);
    pass_real_t transverse_momentum_squared = px * px + py * py;
    pass_real_t energy_ratio = sqrt(inv_gamma_sq + ((pass_real_t)1 - inv_gamma_sq) * momentum_ratio * momentum_ratio);
    // Stable even when the physical time slip is much smaller than float epsilon.
    pass_real_t slip = (dp * ((pass_real_t)2 + dp) * inv_gamma_sq - transverse_momentum_squared) / (pz * (pz + energy_ratio));
    x += L * px * inv_pz;
    y += L * py * inv_pz;
    z += L * slip;
    return true;
}

__device__ PASS_DIPOLE_INLINE bool d_yrot(
    pass_real_t& x,
    pass_real_t& px,
    pass_real_t& y,
    pass_real_t& z,
    pass_real_t py,
    pass_real_t dp,
    int& tag,
    float* lp,
    int* lt,
    int i,
    pass_real_t a,
    pass_real_t sin_angle,
    pass_real_t cos_angle,
    pass_real_t beta0,
    pass_real_t time_factor,
    pass_real_t s0,
    int turn
) {
    if (fabs(a) < PASS_EPS || tag <= 0)
        return tag > 0;
    pass_real_t momentum_ratio = (pass_real_t)1 + dp;
    pass_real_t pz_squared = momentum_ratio * momentum_ratio - px * px - py * py;
    if (!(pz_squared > (pass_real_t)0)) {
        tag = -abs(tag);
        lp[i] = (float)s0;
        lt[i] = turn;
        return false;
    }
    pass_real_t pz = sqrt(pz_squared);
    pass_real_t tan_angle = sin_angle / cos_angle;
    pass_real_t rotation_denominator = (pass_real_t)1 + tan_angle * px / pz;
    if (fabs(rotation_denominator) < PASS_EPS)
        rotation_denominator = PASS_EPS;
    pass_real_t xold = x;
    x = xold / (cos_angle * rotation_denominator);
    px = cos_angle * px - sin_angle * pz;
    y = y - tan_angle * xold * py / (pz * rotation_denominator);
    z = z + beta0 * tan_angle * xold * time_factor / (pz * rotation_denominator);
    return true;
}

__device__ PASS_DIPOLE_INLINE bool d_fringe(
    pass_real_t& x,
    pass_real_t& px,
    pass_real_t& y,
    pass_real_t& py,
    pass_real_t& z,
    pass_real_t dp,
    int& tag,
    float* lp,
    int* lt,
    int i,
    pass_real_t fint,
    pass_real_t hgap,
    pass_real_t k0,
    pass_real_t beta0,
    pass_real_t time_factor,
    pass_real_t s0,
    int turn
) {
    if (fabs(k0) < PASS_EPS || tag <= 0)
        return tag > 0;
    pass_real_t dipole_strength = k0;
    pass_real_t fh = hgap * fint;
    pass_real_t fsad = (fh > PASS_EPS) ? (pass_real_t)1 / (72 * fh) : (pass_real_t)0;
    pass_real_t momentum_ratio = (pass_real_t)1 + dp;
    pass_real_t pz_squared = momentum_ratio * momentum_ratio - px * px - py * py;
    if (!(pz_squared > (pass_real_t)0)) {
        tag = -abs(tag);
        lp[i] = (float)s0;
        lt[i] = turn;
        return false;
    }
    pass_real_t pz = sqrt(pz_squared);
    pass_real_t inv_pz = (pass_real_t)1 / pz;
    pass_real_t inverse_abs_momentum_ratio = (pass_real_t)1 / sqrt(momentum_ratio * momentum_ratio);
    time_factor = -time_factor;
    pass_real_t fringe_linear_strength = dipole_strength * fh * 2;
    pass_real_t fringe_cubic_strength = dipole_strength * dipole_strength * fsad * inverse_abs_momentum_ratio;
    pass_real_t slope_x = px * inv_pz;
    pass_real_t slope_y = py * inv_pz;
    pass_real_t slope_xy = slope_x * slope_y;
    pass_real_t one_plus_slope_y_squared = (pass_real_t)1 + slope_y * slope_y;
    pass_real_t slope_x_squared = slope_x * slope_x;
    pass_real_t inv_one_plus_slope_y_squared = (pass_real_t)1 / one_plus_slope_y_squared;
    pass_real_t fringe_angle = atan(slope_x * inv_one_plus_slope_y_squared) -
                               fringe_linear_strength * ((pass_real_t)1 + slope_x_squared * ((pass_real_t)1 + one_plus_slope_y_squared)) * pz;
    pass_real_t sin_fringe_angle, cos_fringe_angle;
    sincos(fringe_angle, &sin_fringe_angle, &cos_fringe_angle);
    if (fabs(cos_fringe_angle) < PASS_EPS)
        cos_fringe_angle = PASS_EPS;
    pass_real_t fringe_second_derivative = dipole_strength / (cos_fringe_angle * cos_fringe_angle);
    pass_real_t fringe_first_derivative = fringe_second_derivative /
                                          ((pass_real_t)1 + (slope_x * inv_one_plus_slope_y_squared) * (slope_x * inv_one_plus_slope_y_squared)) *
                                          inv_one_plus_slope_y_squared;
    pass_real_t fringe_third_derivative = fringe_second_derivative * fringe_linear_strength;
    pass_real_t fringe_x_derivative =
        fringe_first_derivative - fringe_third_derivative * 2 * slope_x * ((pass_real_t)1 + one_plus_slope_y_squared) * pz;
    pass_real_t fringe_xy_derivative =
        -2 * fringe_first_derivative * slope_xy * inv_one_plus_slope_y_squared - fringe_third_derivative * 2 * slope_x * slope_xy * pz;
    pass_real_t fringe_y_derivative = -fringe_third_derivative * ((pass_real_t)1 + slope_x_squared * ((pass_real_t)1 + one_plus_slope_y_squared));
    pass_real_t x_kick =
        fringe_x_derivative * ((pass_real_t)1 + slope_x_squared) * inv_pz + fringe_xy_derivative * slope_xy * inv_pz - fringe_y_derivative * slope_x;
    pass_real_t y_kick =
        fringe_x_derivative * slope_xy * inv_pz + fringe_xy_derivative * one_plus_slope_y_squared * inv_pz - fringe_y_derivative * slope_y;
    pass_real_t z_kick = fringe_x_derivative * time_factor * slope_x * inv_pz * inv_pz +
                         fringe_xy_derivative * time_factor * slope_y * inv_pz * inv_pz - fringe_y_derivative * time_factor * inv_pz;
    pass_real_t y_discriminant = (pass_real_t)1 - 2 * y_kick * y;
    if (y_discriminant < (pass_real_t)0)
        y_discriminant = 0;
    pass_real_t new_y = 2 * y / ((pass_real_t)1 + sqrt(y_discriminant));
    x += (pass_real_t)0.5 * x_kick * new_y * new_y;
    py -= 4 * fringe_cubic_strength * new_y * new_y * new_y + dipole_strength * (sin_fringe_angle / cos_fringe_angle) * new_y;
    y = new_y;
    z += beta0 * ((pass_real_t)0.5 * z_kick * new_y * new_y +
                  fringe_cubic_strength * new_y * new_y * new_y * new_y * (inverse_abs_momentum_ratio * inverse_abs_momentum_ratio) * time_factor);
    return true;
}

__device__ PASS_DIPOLE_INLINE bool d_wedge(
    pass_real_t& x,
    pass_real_t& px,
    pass_real_t& y,
    pass_real_t& z,
    pass_real_t py,
    pass_real_t dp,
    int& tag,
    float* lp,
    int* lt,
    int i,
    pass_real_t theta,
    pass_real_t k0,
    pass_real_t sin_angle,
    pass_real_t cos_angle,
    pass_real_t beta0,
    pass_real_t beta0_over_beta,
    pass_real_t time_factor,
    pass_real_t s0,
    int turn
) {
    if (tag <= 0)
        return false;
    if (fabs(k0) < PASS_EPS)
        return d_yrot(x, px, y, z, py, dp, tag, lp, lt, i, -theta, -sin_angle, cos_angle, beta0, time_factor, s0, turn);
    pass_real_t momentum_ratio = (pass_real_t)1 + dp;
    pass_real_t pz_squared = momentum_ratio * momentum_ratio - px * px - py * py;
    if (!(pz_squared > (pass_real_t)0)) {
        tag = -abs(tag);
        lp[i] = (float)s0;
        lt[i] = turn;
        return false;
    }
    pass_real_t pz = sqrt(pz_squared);
    pass_real_t sin_theta = sin_angle, cos_theta = cos_angle;
    pass_real_t sin_2theta = (pass_real_t)2 * sin_theta * cos_theta;
    pass_real_t new_px = px * cos_theta + (pz - k0 * x) * sin_theta;
    pass_real_t new_pz_squared = momentum_ratio * momentum_ratio - new_px * new_px - py * py;
    if (new_pz_squared < PASS_EPS)
        new_pz_squared = PASS_EPS;
    pass_real_t new_pz = sqrt(new_pz_squared);
    pass_real_t denominator = new_pz + pz * cos_theta - px * sin_theta;
    if (fabs(denominator) < PASS_EPS)
        denominator = PASS_EPS;
    pass_real_t new_x = x * cos_theta + (x * px * sin_2theta + sin_theta * sin_theta * ((pass_real_t)2 * x * pz - k0 * x * x)) / denominator;
    pass_real_t field_angle = (pass_real_t)2 * atan2(k0 * x * sin_theta, denominator);
    x = new_x;
    px = new_px;
    y += py * field_angle / k0;
    z -= momentum_ratio * field_angle / k0 * beta0_over_beta;
    return true;
}

__device__ PASS_DIPOLE_INLINE void d_kick(
    pass_real_t& px,
    pass_real_t& z,
    pass_real_t x,
    pass_real_t dp,
    double L,
    pass_real_t h,
    pass_real_t k0,
    pass_real_t beta0,
    pass_real_t beta0_over_beta
) {
    pass_real_t momentum_ratio = (pass_real_t)1 + dp;
    px += L * (h * momentum_ratio - k0 - k0 * h * x);
    z -= L * beta0_over_beta * h * x;
}

__device__ PASS_DIPOLE_INLINE void d_polar_trig(
    pass_real_t angle,
    pass_real_t& sine,
    pass_real_t& cosine,
    pass_real_t& sin_half_angle
) {
    sincos(angle, &sine, &cosine);
    sin_half_angle = sin((pass_real_t)0.5 * angle);
}

__device__ PASS_DIPOLE_INLINE bool d_polar(
    pass_real_t& x,
    pass_real_t& px,
    pass_real_t& y,
    pass_real_t& z,
    pass_real_t py,
    pass_real_t dp,
    int& tag,
    float* lp,
    int* lt,
    int i,
    double L,
    pass_real_t h,
    pass_real_t rho,
    pass_real_t sin_bend_angle,
    pass_real_t cos_bend_angle,
    pass_real_t sin_half_bend_angle,
    pass_real_t beta0,
    pass_real_t beta0_over_beta,
    pass_real_t reference_beta_gamma,
    pass_real_t s0,
    int turn
) {
    if (fabs(L) < PASS_EPS || tag <= 0)
        return tag > 0;
    if (fabs(h) < PASS_EPS)
        return d_drift(x, px, y, py, z, dp, tag, lp, lt, i, L, beta0_over_beta, reference_beta_gamma, s0, turn);
    pass_high_precision_t xc = (pass_high_precision_t)x;
    pass_high_precision_t pxc = (pass_high_precision_t)px;
    pass_high_precision_t pyc = (pass_high_precision_t)py;
    pass_high_precision_t dpc = (pass_high_precision_t)dp;
    pass_high_precision_t momentum_ratio = (pass_high_precision_t)1 + dpc;
    pass_high_precision_t pz_squared = momentum_ratio * momentum_ratio - pxc * pxc - pyc * pyc;
    if (!(pz_squared > (pass_real_t)0)) {
        tag = -abs(tag);
        lp[i] = (float)s0;
        lt[i] = turn;
        return false;
    }
    pass_high_precision_t pz = sqrt(pz_squared);
    pass_high_precision_t inv_pz = (pass_high_precision_t)1 / pz;
    pass_high_precision_t slope_x = pxc * inv_pz;
    pass_high_precision_t sin_angle = (pass_high_precision_t)sin_bend_angle;
    pass_high_precision_t cos_angle = (pass_high_precision_t)cos_bend_angle;
    pass_high_precision_t rhoc = (pass_high_precision_t)rho;
    pass_high_precision_t denominator = cos_angle - sin_angle * slope_x;
    if (fabs(denominator) < (pass_high_precision_t)PASS_EPS)
        denominator = (pass_high_precision_t)PASS_EPS;
    pass_high_precision_t path_length_factor = (pass_high_precision_t)1 / denominator;
    pass_high_precision_t polar_path_length = (xc + rhoc) * sin_angle * inv_pz * path_length_factor;
    // Match the CPU half-angle identity without subtracting nearby values
    // or dividing by 1 + cos(theta). Reuse the precomputed half-angle sine.
    pass_high_precision_t sin_half_angle_high_precision = (pass_high_precision_t)sin_half_bend_angle;
    pass_high_precision_t one_minus_cos = (pass_high_precision_t)2 * sin_half_angle_high_precision * sin_half_angle_high_precision;
    pass_high_precision_t new_x = (xc + rhoc * (one_minus_cos + sin_angle * slope_x)) * path_length_factor;
    pass_high_precision_t new_px = cos_angle * pxc + sin_angle * pz;
    pass_high_precision_t new_y = (pass_high_precision_t)y + polar_path_length * pyc;
    x = (pass_real_t)new_x;
    px = (pass_real_t)new_px;
    y = (pass_real_t)new_y;
    pass_high_precision_t reference_bg = (pass_high_precision_t)reference_beta_gamma;
    pass_high_precision_t inv_gamma_sq = (pass_high_precision_t)1 / ((pass_high_precision_t)1 + reference_bg * reference_bg);
    pass_high_precision_t beta_ratio_squared_change = -inv_gamma_sq * dpc * ((pass_high_precision_t)2 + dpc) / (momentum_ratio * momentum_ratio);
    pass_high_precision_t beta0_over_beta_minus_one =
        beta_ratio_squared_change / (sqrt((pass_high_precision_t)1 + beta_ratio_squared_change) + (pass_high_precision_t)1);
    pass_high_precision_t particle_path_length = momentum_ratio * polar_path_length;
    z += (pass_real_t)(((pass_high_precision_t)L - particle_path_length) - particle_path_length * beta0_over_beta_minus_one);
    return true;
}

__device__ PASS_DIPOLE_INLINE bool d_rkr_drift(
    pass_real_t& x,
    pass_real_t& px,
    pass_real_t& y,
    pass_real_t& z,
    pass_real_t py,
    pass_real_t dp,
    int& tag,
    float* lp,
    int* lt,
    int i,
    double L,
    pass_real_t h,
    pass_real_t k0,
    pass_real_t beta0,
    pass_real_t beta0_over_beta,
    pass_real_t reference_beta_gamma,
    pass_real_t rho,
    pass_real_t sin_first,
    pass_real_t cos_first,
    pass_real_t sin_half_first,
    pass_real_t sin_middle,
    pass_real_t cos_middle,
    pass_real_t sin_half_middle,
    pass_real_t s0,
    int turn
) {
    if (fabs(L) < PASS_EPS || tag <= 0)
        return tag > 0;
    if (fabs(h) < PASS_EPS)
        return d_drift(x, px, y, py, z, dp, tag, lp, lt, i, L, beta0_over_beta, reference_beta_gamma, s0, turn);
    const double yoshida_z1 = pass_yoshida_z1;
    const double yoshida_z0 = pass_yoshida_z0;
    const double first_polar_drift = yoshida_z1 * L * (pass_real_t)0.5;
    const double middle_polar_drift = (yoshida_z1 + yoshida_z0) * L * (pass_real_t)0.5;
    if (!d_polar(x, px, y, z, py, dp, tag, lp, lt, i, first_polar_drift, h, rho, sin_first, cos_first, sin_half_first, beta0, beta0_over_beta,
                 reference_beta_gamma, s0, turn))
        return false;
    px -= yoshida_z1 * k0 * L;
    if (!d_polar(x, px, y, z, py, dp, tag, lp, lt, i, middle_polar_drift, h, rho, sin_middle, cos_middle, sin_half_middle, beta0, beta0_over_beta,
                 reference_beta_gamma, s0, turn))
        return false;
    px -= yoshida_z0 * k0 * L;
    if (!d_polar(x, px, y, z, py, dp, tag, lp, lt, i, middle_polar_drift, h, rho, sin_middle, cos_middle, sin_half_middle, beta0, beta0_over_beta,
                 reference_beta_gamma, s0, turn))
        return false;
    px -= yoshida_z1 * k0 * L;
    return d_polar(x, px, y, z, py, dp, tag, lp, lt, i, first_polar_drift, h, rho, sin_first, cos_first, sin_half_first, beta0, beta0_over_beta,
                   reference_beta_gamma, s0, turn);
}

__device__ PASS_DIPOLE_INLINE bool d_dkd(
    pass_real_t& x,
    pass_real_t& px,
    pass_real_t& y,
    pass_real_t& z,
    pass_real_t py,
    pass_real_t dp,
    int& tag,
    float* lp,
    int* lt,
    int i,
    double L,
    pass_real_t h,
    pass_real_t k0,
    pass_real_t beta0,
    pass_real_t beta0_over_beta,
    pass_real_t reference_beta_gamma,
    pass_real_t s0,
    int turn
) {
    if (fabs(L) < PASS_EPS || tag <= 0)
        return tag > 0;
    if (!d_drift(x, px, y, py, z, dp, tag, lp, lt, i, L * (pass_real_t)0.5, beta0_over_beta, reference_beta_gamma, s0, turn))
        return false;
    d_kick(px, z, x, dp, L, h, k0, beta0, beta0_over_beta);
    return d_drift(x, px, y, py, z, dp, tag, lp, lt, i, L * (pass_real_t)0.5, beta0_over_beta, reference_beta_gamma, s0, turn);
}

extern "C" __global__ void track_sbend(
    pass_bend_particle_t* x,
    pass_bend_particle_t* px,
    pass_bend_particle_t* y,
    pass_bend_particle_t* py,
    pass_bend_particle_t* z,
    const pass_bend_particle_t* dp,
    int* tag,
    float* lp,
    int* lt,
    int start,
    int end,
    pass_real_t beta0,
    pass_real_t reference_beta_gamma,
    pass_real_t time_factor_sq_const,
    pass_real_t rho_const,
    double ds_const,
    double L,
    pass_real_t k0l,
    pass_real_t h,
    pass_real_t k0,
    pass_real_t e1,
    pass_real_t e2,
    pass_real_t e1_s,
    pass_real_t e1_c,
    pass_real_t e2_s,
    pass_real_t e2_c,
    pass_real_t hgap,
    pass_real_t fint,
    pass_real_t fintx,
    pass_real_t s0,
    int turn,
    int slices,
    int integrator,
    int model,
    int thin
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (i >= end || tag[i] <= 0)
        return;
    pass_real_t xi = x[i], pxi = px[i], yi = y[i], pyi = py[i];
    // Accumulate time-of-flight increments without the potentially large entry z.
    pass_real_t zi = 0, dpi = dp[i];
    int ti = tag[i];
    bool alive = true;
#if PASS_DIPOLE_THIN
    {
        double px_out = (double)pxi - k0l;
        if (!pass_forward_momentum(pxi, pyi, dpi) || !pass_forward_momentum(px_out, pyi, dpi) ||
            !pass_forward_momentum((pass_bend_particle_t)px_out, pyi, dpi)) {
            ti = -abs(ti);
            lp[i] = s0;
            lt[i] = turn;
        }
        pxi -= k0l;
        x[i] = xi;
        px[i] = pxi;
        y[i] = yi;
        py[i] = pyi;
        tag[i] = ti;
        return;
    }
#else
    pass_real_t momentum_ratio_i = (pass_real_t)1 + dpi;
    pass_real_t particle_bg = momentum_ratio_i * reference_beta_gamma;
    pass_real_t particle_beta = particle_bg / sqrt((pass_real_t)1 + particle_bg * particle_bg);
    pass_real_t beta0_over_beta = beta0 / particle_beta;
    pass_real_t rho = rho_const;
    const double ds = ds_const;
    pass_real_t time_factor = sqrt(momentum_ratio_i * momentum_ratio_i + time_factor_sq_const);
#if PASS_DIPOLE_MODEL == 1
    // RKR uses the same polar angles for both drifts around each kick.  Keep
    // these values per particle, but evaluate each distinct angle only once.
    pass_real_t rkr_sf1 = 0, rkr_cf1 = 1, rkr_sm1 = 0, rkr_cm1 = 1;
    pass_real_t rkr_sf0 = 0, rkr_cf0 = 1, rkr_sm0 = 0, rkr_cm0 = 1;
    pass_real_t rkr_shf1 = 0, rkr_shm1 = 0, rkr_shf0 = 0, rkr_shm0 = 0;
    // The polar drift falls back to a straight drift only below the threshold.
    if (fabs(h) >= PASS_EPS) {
        const double rkr_base = h * ds * (pass_real_t)0.25;
        const double z1 = pass_yoshida_z1;
        const double z0 = pass_yoshida_z0;
        if (PASS_DIPOLE_INTEGRATOR == 0) {
            d_polar_trig(rkr_base * z1, rkr_sf1, rkr_cf1, rkr_shf1);
            d_polar_trig(rkr_base * (z1 + z0), rkr_sm1, rkr_cm1, rkr_shm1);
        } else {
            d_polar_trig(rkr_base * z1 * z1, rkr_sf1, rkr_cf1, rkr_shf1);
            d_polar_trig(rkr_base * z1 * (z1 + z0), rkr_sm1, rkr_cm1, rkr_shm1);
            d_polar_trig(rkr_base * z0 * z1, rkr_sf0, rkr_cf0, rkr_shf0);
            d_polar_trig(rkr_base * z0 * (z1 + z0), rkr_sm0, rkr_cm0, rkr_shm0);
        }
    }
#endif
    if (fabs(e1) > PASS_EPS)
        alive = d_yrot(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, -e1, e1_s, e1_c, beta0, time_factor, s0, turn);
    if (alive && fabs(k0) > PASS_EPS)
        alive = d_fringe(xi, pxi, yi, pyi, zi, dpi, ti, lp, lt, i, fint, hgap, k0, beta0, time_factor, s0, turn);
    if (alive && fabs(e1) > PASS_EPS)
        alive = d_wedge(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, -e1, k0, e1_s, e1_c, beta0, beta0_over_beta, time_factor, s0, turn);
#if defined(PASS_BEND_SPIN) && PASS_DIPOLE_MODEL == 1
    const double px_body = pxi;
#endif
    for (int slice_index = 0; slice_index < slices && alive; ++slice_index) {
#if PASS_DIPOLE_MODEL == 0
#if PASS_DIPOLE_INTEGRATOR == 0
        alive = d_dkd(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, ds, h, k0, beta0, beta0_over_beta, reference_beta_gamma, s0, turn);
#else
        alive = d_dkd(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, ds * pass_yoshida_z1, h, k0, beta0, beta0_over_beta, reference_beta_gamma, s0, turn);
        if (alive)
            alive =
                d_dkd(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, ds * pass_yoshida_z0, h, k0, beta0, beta0_over_beta, reference_beta_gamma, s0, turn);
        if (alive)
            alive =
                d_dkd(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, ds * pass_yoshida_z1, h, k0, beta0, beta0_over_beta, reference_beta_gamma, s0, turn);
#endif
#else
#if PASS_DIPOLE_INTEGRATOR == 0
        // RKR outer step; internal polar drift is Yoshida-4.
        double d = ds;
        if (alive)
            alive = d_rkr_drift(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, d * (pass_real_t)0.5, h, k0, beta0, beta0_over_beta, reference_beta_gamma,
                                rho, rkr_sf1, rkr_cf1, rkr_shf1, rkr_sm1, rkr_cm1, rkr_shm1, s0, turn);
        if (alive)
            pxi -= d * k0 * h * xi;
        if (alive)
            alive = d_rkr_drift(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, d * (pass_real_t)0.5, h, k0, beta0, beta0_over_beta, reference_beta_gamma,
                                rho, rkr_sf1, rkr_cf1, rkr_shf1, rkr_sm1, rkr_cm1, rkr_shm1, s0, turn);
#else
        // RKR outer step; internal polar drift is Yoshida-4.
        double d = ds * pass_yoshida_z1;
        if (alive)
            alive = d_rkr_drift(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, d * (pass_real_t)0.5, h, k0, beta0, beta0_over_beta, reference_beta_gamma,
                                rho, rkr_sf1, rkr_cf1, rkr_shf1, rkr_sm1, rkr_cm1, rkr_shm1, s0, turn);
        if (alive)
            pxi -= d * k0 * h * xi;
        if (alive)
            alive = d_rkr_drift(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, d * (pass_real_t)0.5, h, k0, beta0, beta0_over_beta, reference_beta_gamma,
                                rho, rkr_sf1, rkr_cf1, rkr_shf1, rkr_sm1, rkr_cm1, rkr_shm1, s0, turn);

        if (alive) {
            d = ds * pass_yoshida_z0;
            alive = d_rkr_drift(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, d * (pass_real_t)0.5, h, k0, beta0, beta0_over_beta, reference_beta_gamma,
                                rho, rkr_sf0, rkr_cf0, rkr_shf0, rkr_sm0, rkr_cm0, rkr_shm0, s0, turn);
            if (alive) {
                pxi -= d * k0 * h * xi;
                alive = d_rkr_drift(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, d * (pass_real_t)0.5, h, k0, beta0, beta0_over_beta,
                                    reference_beta_gamma, rho, rkr_sf0, rkr_cf0, rkr_shf0, rkr_sm0, rkr_cm0, rkr_shm0, s0, turn);
            }
            d = ds * pass_yoshida_z1;
            if (alive)
                alive = d_rkr_drift(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, d * (pass_real_t)0.5, h, k0, beta0, beta0_over_beta,
                                    reference_beta_gamma, rho, rkr_sf1, rkr_cf1, rkr_shf1, rkr_sm1, rkr_cm1, rkr_shm1, s0, turn);
            if (alive) {
                pxi -= d * k0 * h * xi;
                alive = d_rkr_drift(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, d * (pass_real_t)0.5, h, k0, beta0, beta0_over_beta,
                                    reference_beta_gamma, rho, rkr_sf1, rkr_cf1, rkr_shf1, rkr_sm1, rkr_cm1, rkr_shm1, s0, turn);
            }
        }
#endif
#endif
    }
#if defined(PASS_BEND_SPIN) && PASS_DIPOLE_MODEL == 1
    if (alive && fabs(k0) >= PASS_EPS)
        sp.bend(px_body, pxi, pyi, dpi, h * L);
#endif
    if (fabs(e2) > PASS_EPS)
        alive = d_wedge(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, -e2, k0, e2_s, e2_c, beta0, beta0_over_beta, time_factor, s0, turn);
    if (alive && fabs(k0) > PASS_EPS)
        alive = d_fringe(xi, pxi, yi, pyi, zi, dpi, ti, lp, lt, i, fintx, hgap, -k0, beta0, time_factor, s0, turn);
    if (alive && fabs(e2) > PASS_EPS)
        alive = d_yrot(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, -e2, e2_s, e2_c, beta0, time_factor, s0, turn);
    x[i] = xi;
    px[i] = pxi;
    y[i] = yi;
    py[i] = pyi;
    z[i] += zi;
    tag[i] = ti;
#endif
}
'''


def _spin_dipole_source(source):
    from PASS.commands.spin.gpu_kernel_hooks import add_parameter, replace_once as sub
    # The native orbit functions perform the actual tracking.  Spin samples
    # are inserted at their physical and signed integration nodes.
    source = sub(source, "    return true;\n}\n\n__device__ PASS_DIPOLE_INLINE bool d_fringe",
                 "    sp.rot(0.,-a,0.);\n    return true;\n}\n\n__device__ PASS_DIPOLE_INLINE bool d_fringe")
    source = sub(source, "    x += (pass_real_t)0.5 * x_kick * new_y * new_y;",
                 "    double pyi_before=py, yi_before=y;\n    x += (pass_real_t)0.5 * x_kick * new_y * new_y;")
    source = sub(source, "    y = new_y;\n    z += beta0",
                 "    if(sp.edges) sp.magnetic(px,.5*(pyi_before+py),dp,0.,0.,k0*.5*(yi_before+new_y),false);\n    y = new_y;\n    z += beta0")
    source = sub(source, "    x = new_x;\n    px = new_px;\n    y += py * field_angle",
                 "    sp.uniform_y(px,py,dp,-field_angle,theta-field_angle);\n    x = new_x;\n    px = new_px;\n    y += py * field_angle")
    source = sub(source, "    d_kick(px, z, x, dp, L, h, k0, beta0, beta0_over_beta);",
                 "    sp.bend_dkd(L,h,k0,x,px,py,dp);\n    d_kick(px, z, x, dp, L, h, k0, beta0, beta0_over_beta);")
    source = sub(source, "        pxi -= k0l;", "        sp.thin_dipole(pxi,pyi,dpi,-k0l,0.);\n        pxi -= k0l;")
    for name in ("d_yrot", "d_fringe", "d_wedge", "d_dkd"):
        source = add_parameter(source, name, "PassSpin& sp", "sp")
    return source


@lru_cache(maxsize=None)
def _get_fused_spin_kernel(dtype, model, integrator, thin):
    import cupy as cp
    from PASS.commands.spin.gpu_kernel_hooks import SPIN_CUDA, extend_main, readonly_shadow
    source = readonly_shadow(extend_main(_spin_dipole_source(DIPOLE_BODY), "track_sbend", "i"))
    options = ("--std=c++14", "-DPASS_BEND_SPIN", f"-DPASS_USE_FLOAT={int(np.dtype(dtype).itemsize==4)}", f"-DPASS_DIPOLE_MODEL={model}",
               f"-DPASS_DIPOLE_INTEGRATOR={integrator}", f"-DPASS_DIPOLE_THIN={thin}")
    if np.dtype(dtype).itemsize == 8:
        options += ("--maxrregcount=160", )
    return cp.RawKernel(CUDA_REAL_PREAMBLE + SPIN_CUDA + source, "track_sbend", options=options)


@lru_cache(maxsize=None)
def _get_fused_kernel(dtype, model=0, integrator=0, thin=0):
    """Compile the single-launch map once per particle precision."""
    try:
        import cupy as cp
    except (ImportError, OSError) as exc:
        raise RuntimeError("GPU SBend tracking requires the optional 'gpu' dependencies.") from exc
    dtype = np.dtype(dtype)
    options = (
        "--std=c++14",
        f"-DPASS_USE_FLOAT={int(dtype == np.dtype(np.float32))}",
        f"-DPASS_DIPOLE_MODEL={int(model)}",
        f"-DPASS_DIPOLE_INTEGRATOR={int(integrator)}",
        f"-DPASS_DIPOLE_THIN={int(thin)}",
    )
    if dtype == np.dtype(np.float64):
        options += ("--maxrregcount=160", )
    return cp.RawKernel(CUDA_REAL_PREAMBLE + DIPOLE_BODY, "track_sbend", options=options)


def launch_dipole(element, sim):
    try:
        import cupy as cp
    except (ImportError, OSError) as exc:
        raise RuntimeError("GPU SBend tracking requires the optional 'gpu' dependencies.") from exc
    beam = sim.beams[element.beam_id]
    p = beam.particles
    real = np.float64 if element.model == "rot-kick-rot" else p.real
    threads = 256
    turn = sim.state.turn
    model = 0 if element.model == "drift-kick-drift-exact" else 1
    integrator = 0 if element.integrator == "uniform" else 1
    thin = 0 if element.is_thick else 1
    has_spin = getattr(p, 'spin', None) is not None
    kernel = _get_fused_kernel(p.dtype.str, model, integrator, thin)
    shadow = _get_fused_spin_kernel(p.dtype.str, model, integrator, thin) if has_spin else None
    for b in beam.bunches:
        n = b.end_idx - b.start_idx
        if n > 0:
            blocks = (n + threads - 1) // threads
            args = (p.x, p.px, p.y, p.py, p.z, p.dp, p.tag, p.lost_position, p.lost_turn, np.int32(b.start_idx), np.int32(b.end_idx), real(b.beta),
                    real(b.beta * b.gamma), real(1.0 / ((1.0 + (b.beta * b.gamma)**2) * b.beta**2)),
                    real(1.0 / element.h if abs(element.h) >= const.eps else 0.0), np.float64(element.length / element.num_slice),
                    np.float64(element.length), real(element.k0l), real(element.h), real(element.k0), real(element.e1), real(element.e2),
                    real(np.sin(-element.e1)), real(np.cos(-element.e1)), real(np.sin(-element.e2)), real(np.cos(-element.e2)), real(element.hgap),
                    real(element.fint), real(element.fintx), real(element.s), np.int32(turn), np.int32(element.num_slice),
                    np.int32(0 if element.integrator == "uniform" else 1), np.int32(0 if element.model == "drift-kick-drift-exact" else 1),
                    np.int32(0 if element.is_thick else 1))
            if has_spin:
                from PASS.commands.spin.gpu_kernel_hooks import spin_launch_args
                shadow((blocks, ), (threads, ), args + spin_launch_args(beam, b))
            kernel((blocks, ), (threads, ), args)


_GPU_STAGE_BEND = r"""
pass_real_t h = params[0], k0 = params[1], momentum_ratio = 1 + dpi;
pass_real_t particle_beta_gamma = momentum_ratio * reference_beta_gamma,
            beta0_over_beta = beta0 * sqrt(1 + particle_beta_gamma * particle_beta_gamma) / particle_beta_gamma;
pass_real_t time_factor = sqrt(momentum_ratio * momentum_ratio + 1 / (reference_beta_gamma * reference_beta_gamma));
if (action == 3 || action == 4) {
    pass_real_t e = params[action == 3 ? 2 : 3], sn = sin(-e), cs = cos(-e);
    if (action == 3) {
        if (fabs(e) > PASS_EPS)
            alive = d_yrot(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, -e, sn, cs, beta0, time_factor, s0, turn);
        if (alive && fabs(k0) > PASS_EPS)
            alive = d_fringe(xi, pxi, yi, pyi, zi, dpi, ti, lp, lt, i, params[5], params[4], k0, beta0, time_factor, s0, turn);
        if (alive && fabs(e) > PASS_EPS)
            alive = d_wedge(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, -e, k0, sn, cs, beta0, beta0_over_beta, time_factor, s0, turn);
#ifdef PASS_BEND_SPIN
        if (alive && sp.edges)
            sp.poly(xi, pxi, yi, pyi, dpi, kn, ks, inv, order, 1., true);
#endif
    } else {
#ifdef PASS_BEND_SPIN
        if (sp.edges)
            sp.poly(xi, pxi, yi, pyi, dpi, kn, ks, inv, order, -1., true);
#endif
        if (fabs(e) > PASS_EPS)
            alive = d_wedge(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, -e, k0, sn, cs, beta0, beta0_over_beta, time_factor, s0, turn);
        if (alive && fabs(k0) > PASS_EPS)
            alive = d_fringe(xi, pxi, yi, pyi, zi, dpi, ti, lp, lt, i, params[6], params[4], -k0, beta0, time_factor, s0, turn);
        if (alive && fabs(e) > PASS_EPS)
            alive = d_yrot(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, -e, sn, cs, beta0, time_factor, s0, turn);
    }
} else if (params[7] == 0) {
    if (action != 2) {
        alive = d_drift(xi, pxi, yi, pyi, zi, dpi, ti, lp, lt, i, L / 2, beta0_over_beta, reference_beta_gamma, s0, turn);
        if (alive) {
#ifdef PASS_BEND_SPIN
            sp.poly(xi, pxi, yi, pyi, dpi, kn, ks, inv, order, L, false, false, k0 * L * (1. + h * xi), h * L);
#endif
            d_kick(pxi, zi, xi, dpi, L, h, k0, beta0, beta0_over_beta);
        }
    }
    if (action != 1 && alive)
        d_drift(xi, pxi, yi, pyi, zi, dpi, ti, lp, lt, i, L / 2, beta0_over_beta, reference_beta_gamma, s0, turn);
} else {
#ifdef PASS_BEND_SPIN
    const double px_body = action == 2 ? pxi + .5 * L * k0 * h * xi : pxi;
#endif
    pass_real_t rho = fabs(h) >= PASS_EPS ? 1 / h : 0;
    const double base = h * L / 4.0;
    const double z1 = pass_yoshida_z1, z0 = pass_yoshida_z0;
    pass_real_t sf, cf, shf, sm, cm, shm;
    d_polar_trig(base * z1, sf, cf, shf);
    d_polar_trig(base * (z1 + z0), sm, cm, shm);
    if (action != 2) {
        alive = d_rkr_drift(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, L / 2, h, k0, beta0, beta0_over_beta, reference_beta_gamma, rho, sf, cf, shf,
                            sm, cm, shm, s0, turn);
        if (alive)
            pxi -= L * k0 * h * xi;
    }
    if (action != 1 && alive)
        alive = d_rkr_drift(xi, pxi, yi, zi, pyi, dpi, ti, lp, lt, i, L / 2, h, k0, beta0, beta0_over_beta, reference_beta_gamma, rho, sf, cf, shf,
                            sm, cm, shm, s0, turn);
#ifdef PASS_BEND_SPIN
    if (alive) {
        const double px_end = action == 1 ? pxi + .5 * L * k0 * h * xi : pxi;
        if (fabs(k0) >= PASS_EPS)
            sp.bend(px_body, px_end, pyi, dpi, h * L * (action == 0 ? 1. : .5));
        if (action == 1)
            sp.poly(xi, px_end, yi, pyi, dpi, kn, ks, inv, order, L, false);
    }
#endif
}
"""


@lru_cache(maxsize=None)
def _bend_stage_kernel(dtype, device):
    return _compile_stage_kernel(CUDA_REAL_PREAMBLE + DIPOLE_BODY, _GPU_STAGE_BEND, dtype, device, use_double=True)


@lru_cache(maxsize=None)
def _bend_spin_stage_kernel(dtype, device):
    import cupy as cp
    from PASS.commands.element.magnet_maps import _GPU_STAGE_HEADER, _GPU_STAGE_FOOTER
    from PASS.commands.spin.gpu_kernel_hooks import SPIN_CUDA, extend_main, append_call_argument, readonly_shadow
    element = extend_main(_spin_dipole_source(DIPOLE_BODY), "track_sbend", "i")
    action = _GPU_STAGE_BEND
    for name in ("d_yrot", "d_fringe", "d_wedge"):
        action = append_call_argument(action, name, "sp")
    stage = extend_main(_GPU_STAGE_HEADER + action + _GPU_STAGE_FOOTER, "internal_stage", "i")
    particle = "float" if np.dtype(dtype).itemsize == 4 else "double"
    source = f"typedef {particle} pass_particle_t;\n" + CUDA_REAL_PREAMBLE + SPIN_CUDA + readonly_shadow(element + stage)
    return cp.RawKernel(source, "internal_stage", options=("--std=c++17", "-DPASS_USE_FLOAT=0", "-DPASS_BEND_SPIN"))
