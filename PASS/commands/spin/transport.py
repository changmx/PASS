"""Spin operations at the existing PASS CPU orbital integration nodes."""

import numpy as np

from PASS.commands.spin.bmt import bmt_field_term, rotate_vectors


def multipole_polynomial(x, y, normal, skew, primitive=False):
    """Return By+iBx or its analytic primitive using PASS's 1/n! convention."""
    n = max(len(normal), len(skew))
    xy = np.asarray(x, dtype=np.float64) + 1j * np.asarray(y, dtype=np.float64)
    value = np.zeros_like(xy)
    factor = 1.
    factors = np.ones(n)
    for i in range(1, n):
        factor /= i
        factors[i] = factor
    for i in range(n - 1, -1, -1):
        coefficient = complex(normal[i] if i < len(normal) else 0., skew[i] if i < len(skew) else 0.)
        value = value * xy + coefficient * (factors[i] / (i + 1) if primitive else factors[i])
    return value * xy if primitive else value


def _take(value, live):
    return value if np.ndim(value) == 0 else np.asarray(value)[live]


def _axis_field(axis, amount, n):
    result = np.zeros((n, 3), dtype=np.float64)
    result[:, axis] = amount
    return result


def _kinematics(px, py, dp, reference_beta_gamma):
    momentum_ratio = 1. + np.asarray(dp, dtype=np.float64)
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    ps_sq = momentum_ratio**2 - px**2 - py**2
    # The orbital map owns losses. As on CUDA, invalidate only this spin sample.
    # SpinMonitor and the completion check reject nonfinite spins on surviving rows.
    valid = (momentum_ratio > 0.) & (ps_sq > 0.) & np.isfinite(ps_sq)
    momentum_ratio = np.where(valid, momentum_ratio, np.nan)
    ps = np.sqrt(np.where(valid, ps_sq, np.nan))
    gamma = np.hypot(1., reference_beta_gamma * momentum_ratio)
    beta = np.stack((px, py, ps), axis=-1) * (reference_beta_gamma / gamma)[:, None]
    return momentum_ratio, ps, gamma, beta


def transverse_magnetic_kick(spin, anomaly, reference_beta_gamma, px, py, dp, dpx, dpy):
    """Integrate a fixed-axis transverse dipole kick with normalized momenta."""
    px, py, dpx, dpy = (np.asarray(v, dtype=np.float64) for v in (px, py, dpx, dpy))
    momentum_ratio, ps, gamma, beta = _kinematics(px, py, dp, reference_beta_gamma)
    ps_final_sq = momentum_ratio**2 - (px + dpx)**2 - (py + dpy)**2
    ps_final = np.sqrt(np.where(ps_final_sq > 0., ps_final_sq, np.nan))
    # The half-angle formula preserves the sign and does not subtract two close directions.
    kick = np.hypot(dpx, dpy)
    angle = 2. * np.arctan2(kick, ps + ps_final)
    scale = np.divide(angle, kick, out=np.zeros_like(angle), where=kick != 0.)
    orbit_rotation = np.zeros_like(beta)
    orbit_rotation[:, 0] = -dpy * scale
    orbit_rotation[:, 1] = dpx * scale
    # BMT has a fixed axis in the frame co-rotating with the mechanical momentum.
    projection = gamma / (gamma + 1.) * np.sum(orbit_rotation * beta, axis=1)
    relative_rotation = (anomaly * gamma)[:, None] * (orbit_rotation - projection[:, None] * beta)
    return rotate_vectors(rotate_vectors(spin, relative_rotation), orbit_rotation)


class _SpinStepper:
    """A view onto one bunch; never modifies orbit arrays, tags, or particle time."""

    def __init__(self, vectors, tag, bunch, beam, is_thick):
        self.vectors = vectors
        self.tag = tag
        self.reference_beta_gamma = float(bunch.p0 / bunch.m0)
        self.anomaly = beam.spin_anomaly
        self.edges = beam.spin_config.edge_model == "hard-edge"
        self.is_thick = is_thick

    def frame(self, axis, angle):
        live = self.tag > 0
        if np.any(live) and angle != 0.:
            self.vectors[live] = rotate_vectors(self.vectors[live], _axis_field(axis, angle, np.count_nonzero(live)))

    def magnetic_kick(self, px, py, dp, bx, by, bs=0., *, transverse_kick=True, frame_y=0., solenoid_ks=0., x=0., y=0.):
        """Fields are q-signed integrals normalized to reference |B rho|.

        Use the midpoint mechanical momentum of a thin transverse orbit kick.
        A solenoid's canonical coordinates require its vector-potential offset.
        """
        live = self.tag > 0
        if not np.any(live):
            return
        fx, fy, fs = (_take(v, live) for v in (bx, by, bs))
        pxm, pym = np.asarray(px[live], dtype=np.float64), np.asarray(py[live], dtype=np.float64)
        if solenoid_ks:
            pxm = pxm + 0.5 * solenoid_ks * _take(y, live)
            pym = pym - 0.5 * solenoid_ks * _take(x, live)
        if transverse_kick:
            pxm = pxm - 0.5 * fy
            pym = pym + 0.5 * fx
        _, ps, gamma, beta = _kinematics(pxm, pym, dp[live], self.reference_beta_gamma)
        integrated_b = np.empty((len(gamma), 3), dtype=np.float64)
        integrated_b[:, 0], integrated_b[:, 1], integrated_b[:, 2] = fx, fy, fs
        rotation = -(gamma / ps)[:, None] * bmt_field_term(beta, gamma, self.anomaly, integrated_b)
        rotation[:, 1] += _take(frame_y, live)
        self.vectors[live] = rotate_vectors(self.vectors[live], rotation)

    def multipole_kick(self, x, px, y, py, dp, normal, skew, *, solenoid_ks=0.):
        if not self.is_thick and not np.any(normal[1:]) and not np.any(skew[1:]):
            live = self.tag > 0
            dpx = -normal[0] if len(normal) else 0.
            dpy = skew[0] if len(skew) else 0.
            self.vectors[live] = transverse_magnetic_kick(self.vectors[live], self.anomaly, self.reference_beta_gamma, px[live], py[live], dp[live],
                                                          dpx, dpy)
            return
        field = multipole_polynomial(x, y, normal, skew)
        self.magnetic_kick(px, py, dp, field.imag, field.real, solenoid_ks=solenoid_ks, x=x, y=y)

    def matrix_segment(self, px, py, dp, px_final, py_final):
        """Apply the field integral between two points on the matrix trajectory."""
        live = self.tag > 0
        px_in = np.asarray(px[live], dtype=np.float64)
        py_in = np.asarray(py[live], dtype=np.float64)
        self.vectors[live] = transverse_magnetic_kick(self.vectors[live], self.anomaly, self.reference_beta_gamma, px_in, py_in, dp[live],
                                                      px_final[live] - px_in, py_final[live] - py_in)

    def multipole_edge(self, x, px, y, py, dp, normal, skew, direction):
        """Leading hard-edge longitudinal field from Maxwell continuity."""
        if not self.edges:
            return
        field = multipole_polynomial(x, y, normal, skew, primitive=True)
        self.magnetic_kick(px, py, dp, 0., 0., direction * field.imag, transverse_kick=False)

    def uniform_segment(self, axis, px, py, dp, field_path=None, frame_angle=0., *, px_final=None, solenoid_ks=0., x=0., y=0.):
        """Solve constant-field BMT in the frame co-rotating with the momentum.

        field_path = integral(q B / p0) dℓ (dimensionless). Rotation of the
        momentum is -field_path/(1+δ). For an RKR vertical field use the
        tracked exit momentum, including the weak-focusing kick.
        """
        live = self.tag > 0
        if not np.any(live):
            return
        pxm, pym = np.asarray(px[live], dtype=np.float64), np.asarray(py[live], dtype=np.float64)
        if solenoid_ks:
            pxm = pxm + 0.5 * solenoid_ks * _take(y, live)
            pym = pym - 0.5 * solenoid_ks * _take(x, live)
        momentum_ratio, ps, gamma, beta = _kinematics(pxm, pym, dp[live], self.reference_beta_gamma)
        if px_final is None:
            orbit_angle = -_take(field_path, live) / momentum_ratio
            local_angle = orbit_angle + _take(frame_angle, live)
        else:
            # With constant p_y the two (p_s, p_x) vectors have equal length.
            px_out = np.asarray(px_final[live], dtype=np.float64)
            ps_out_sq = momentum_ratio**2 - px_out**2 - pym**2
            ps_out = np.sqrt(np.where(ps_out_sq > 0., ps_out_sq, np.nan))
            local_angle = 2. * np.arctan2(px_out - pxm, ps + ps_out)
            orbit_angle = local_angle - frame_angle
        axis_vector = _axis_field(axis, 1., len(gamma))
        magnetic = orbit_angle[:, None] * gamma[:, None] * bmt_field_term(beta, gamma, self.anomaly, axis_vector)
        co_rotating = magnetic - _axis_field(axis, orbit_angle, len(gamma))
        transform_back = _axis_field(axis, local_angle, len(gamma))
        self.vectors[live] = rotate_vectors(rotate_vectors(self.vectors[live], co_rotating), transform_back)

    def axial_body(self, length, ks, x, px, y, py, dp):
        if not ks or not length:
            return
        # In a uniform solenoid p_s is constant; dℓ = r ds/p_s.
        live = self.tag > 0
        if not np.any(live):
            return
        ratio, ps, _, _ = _kinematics(px[live] + .5 * ks * y[live], py[live] - .5 * ks * x[live], dp[live], self.reference_beta_gamma)
        path_field = np.zeros(len(self.tag), dtype=np.float64)
        path_field[live] = ks * length * ratio / ps
        self.uniform_segment(2, px, py, dp, path_field, solenoid_ks=ks, x=x, y=y)

    def axial_edge(self, ks, x, px, y, py, dp, direction, normal=(), skew=()):
        if self.edges and (ks or len(normal) or len(skew)):
            bs = multipole_polynomial(x, y, normal, skew, primitive=True).imag if len(normal) or len(skew) else 0.
            self.magnetic_kick(px + .25 * ks * y,
                               py - .25 * ks * x,
                               dp,
                               -.5 * direction * ks * x,
                               -.5 * direction * ks * y,
                               direction * bs,
                               transverse_kick=False)


def spin_stepper(beam, bunch, element):
    vectors = getattr(beam.particles, "spin", None)
    if vectors is None:
        return None
    region = slice(bunch.start_idx, bunch.end_idx)
    return _SpinStepper(vectors[region], beam.particles.tag[region], bunch, beam, element.is_thick)


def multipole_end(element, beam, bunch, entrance, normal, skew):
    """Use finite integrated strengths and the physical length for thick ends."""
    spin = spin_stepper(beam, bunch, element)
    if spin is None or not spin.edges or not element.is_thick:
        return
    fringe_maps = getattr(element, "fringe_maps", None)
    if fringe_maps is not None and fringe_maps.kill & (1 if entrance else 2):
        return
    p = beam.particles
    r = slice(bunch.start_idx, bunch.end_idx)
    normal = np.asarray(normal, dtype=np.float64) / element.length
    skew = np.asarray(skew, dtype=np.float64) / element.length
    if np.any(normal != 0.) or np.any(skew != 0.):
        spin.multipole_edge(p.x[r], p.px[r], p.y[r], p.py[r], p.dp[r], normal, skew, 1. if entrance else -1.)
