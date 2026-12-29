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


def _kinematics(px, py, dp, reference_beta_gamma, name):
    p_ratio = 1. + np.asarray(dp, dtype=np.float64)
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    ps_sq = p_ratio**2 - px**2 - py**2
    if np.any((p_ratio <= 0.) | (ps_sq <= 0.) | (~np.isfinite(ps_sq))):
        raise FloatingPointError(f"{name}: nonphysical momentum in a live spin sample")
    ps = np.sqrt(ps_sq)
    gamma = np.hypot(1., reference_beta_gamma * p_ratio)
    beta = np.stack((px, py, ps), axis=-1) * (reference_beta_gamma / gamma)[:, None]
    return p_ratio, ps, gamma, beta


class _SpinStepper:
    """A view onto one bunch; never modifies orbit arrays, tags, or particle time."""

    def __init__(self, vectors, tag, bunch, beam, name):
        self.vectors = vectors
        self.tag = tag
        self.reference_beta_gamma = float(bunch.p0 / bunch.m0)
        self.beta0 = float(bunch.beta)
        self.anomaly = beam.spin_anomaly
        self.edges = beam.spin_config.edge_model == "hard-edge"
        self.name = name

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
        _, ps, gamma, beta = _kinematics(pxm, pym, dp[live], self.reference_beta_gamma, self.name)
        integrated_b = np.empty((len(gamma), 3), dtype=np.float64)
        integrated_b[:, 0], integrated_b[:, 1], integrated_b[:, 2] = fx, fy, fs
        rotation = -(gamma / ps)[:, None] * bmt_field_term(beta, gamma, self.anomaly, integrated_b)
        rotation[:, 1] += _take(frame_y, live)
        self.vectors[live] = rotate_vectors(self.vectors[live], rotation)

    def multipole_kick(self, x, px, y, py, dp, normal, skew, *, solenoid_ks=0.):
        field = multipole_polynomial(x, y, normal, skew)
        self.magnetic_kick(px, py, dp, field.imag, field.real, solenoid_ks=solenoid_ks, x=x, y=y)

    def multipole_body(self, x, px, y, py, dp, normal, skew):
        """Use the exact native matrix orbit evaluated at its midpoint."""
        field = multipole_polynomial(x, y, normal, skew)
        self.magnetic_kick(px, py, dp, field.imag, field.real, transverse_kick=False)

    def multipole_edge(self, x, px, y, py, dp, normal, skew, direction):
        """Leading hard-edge longitudinal field from Maxwell continuity."""
        if not self.edges:
            return
        field = multipole_polynomial(x, y, normal, skew, primitive=True)
        self.magnetic_kick(px, py, dp, 0., 0., direction * field.imag, transverse_kick=False)

    def uniform_segment(self, axis, px, py, dp, field_path, frame_angle=0., *, solenoid_ks=0., x=0., y=0.):
        """Solve constant-field BMT in the frame co-rotating with the momentum.

        field_path = integral(q B / p0) dℓ (dimensionless). Rotation of the
        momentum is -field_path/(1+δ); the design-frame angle is independent.
        """
        live = self.tag > 0
        if not np.any(live):
            return
        pxm, pym = np.asarray(px[live], dtype=np.float64), np.asarray(py[live], dtype=np.float64)
        if solenoid_ks:
            pxm = pxm + 0.5 * solenoid_ks * _take(y, live)
            pym = pym - 0.5 * solenoid_ks * _take(x, live)
        ratio, _, gamma, beta = _kinematics(pxm, pym, dp[live], self.reference_beta_gamma, self.name)
        orbit_angle = -_take(field_path, live) / ratio
        axis_vector = _axis_field(axis, 1., len(gamma))
        magnetic = orbit_angle[:, None] * gamma[:, None] * bmt_field_term(beta, gamma, self.anomaly, axis_vector)
        co_rotating = magnetic - _axis_field(axis, orbit_angle, len(gamma))
        transform_back = _axis_field(axis, orbit_angle + _take(frame_angle, live), len(gamma))
        self.vectors[live] = rotate_vectors(rotate_vectors(self.vectors[live], co_rotating), transform_back)

    def axial_body(self, length, ks, x, px, y, py, dp):
        if not ks or not length:
            return
        # In a uniform solenoid p_s is constant; dℓ = r ds/p_s.
        live = self.tag > 0
        if not np.any(live):
            return
        ratio, ps, _, _ = _kinematics(px[live] + .5 * ks * y[live], py[live] - .5 * ks * x[live], dp[live], self.reference_beta_gamma, self.name)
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

    def bend_body(self, length, h, k0, px_initial, py_initial, dp, z_initial, z_final):
        """Recover each tracked path length without an additional orbit step."""
        if not k0:
            self.frame(1, h * length)
            return
        bg = self.reference_beta_gamma * (1. + np.asarray(dp, dtype=np.float64))
        beta = bg / np.hypot(1., bg)
        path = (length - (np.asarray(z_final, dtype=np.float64) - z_initial)) * beta / self.beta0
        self.uniform_segment(1, px_initial, py_initial, dp, k0 * path, h * length)


def spin_stepper(beam, bunch, element):
    vectors = getattr(beam.particles, "spin", None)
    if vectors is None:
        return None
    region = slice(bunch.start_idx, bunch.end_idx)
    return _SpinStepper(vectors[region], beam.particles.tag[region], bunch, beam, element.cmd_name)


def multipole_end(element, beam, bunch, entrance, normal, skew):
    """Use finite integrated strengths and the physical length for thick ends."""
    spin = spin_stepper(beam, bunch, element)
    if spin is None or not spin.edges or not element.is_thick:
        return
    if element.fringe_maps.kill & (1 if entrance else 2):
        return
    p = beam.particles
    r = slice(bunch.start_idx, bunch.end_idx)
    normal = np.asarray(normal, dtype=np.float64) / element.length
    skew = np.asarray(skew, dtype=np.float64) / element.length
    if np.any(normal != 0.) or np.any(skew != 0.):
        spin.multipole_edge(p.x[r], p.px[r], p.y[r], p.py[r], p.dp[r], normal, skew, 1. if entrance else -1.)
