"""Thomas–BMT precession and length-preserving rotations.

Rest-frame polarization is expressed in spatial axes carried by the PASS
reference frame. A positive rotation vector acts actively with v cross S.
"""

import numpy as np

from PASS.utils.constants import const


def rotate_vectors(spin, rotation):
    """Apply the exponential of the skew matrix for the given rotation vector."""
    spin = np.asarray(spin, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    angle = np.linalg.norm(rotation, axis=-1, keepdims=True)
    cross = np.cross(rotation, spin)
    return spin + np.sinc(angle / np.pi) * cross + 0.5 * np.sinc(angle / (2. * np.pi))**2 * np.cross(rotation, cross)


def bmt_field_term(beta, gamma, anomaly, magnetic, electric_over_c=None):
    """Thomas–BMT bracket for B and E/c, in the same field units."""
    beta = np.asarray(beta, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)[..., None]
    magnetic = np.asarray(magnetic, dtype=np.float64)
    parallel = np.sum(beta * magnetic, axis=-1, keepdims=True)
    term = (anomaly + 1. / gamma) * magnetic - (anomaly * gamma / (gamma + 1.)) * parallel * beta
    if electric_over_c is not None:
        term -= (anomaly + 1. / (gamma + 1.)) * np.cross(beta, electric_over_c)
    return term


def longitudinal_electric_kick(spin, anomaly, rest_energy, px, py, p_old, p_new):
    """Exact pure E_s kick; momenta and rest energy use compatible units.

    PASS specifies an energy gain, not cavity fields. Hold physical p_x and
    p_y fixed as the native orbit does. The electric BMT axis is fixed along
    beta cross e_s, and its coefficient can be integrated analytically.
    """
    u_x, u_y = px / rest_energy, py / rest_energy
    u_t = np.hypot(u_x, u_y)
    a = np.hypot(1., u_t)
    r0, r1 = p_old / rest_energy, p_new / rest_energy
    b0 = np.sqrt((r0 - u_t) * (r0 + u_t))
    b1 = np.sqrt((r1 - u_t) * (r1 + u_t))
    w0, w1 = np.arcsinh(b0 / a), np.arcsinh(b1 / a)
    t0, t1 = np.tanh(w0 / 2.), np.tanh(w1 / 2.)
    v0, v1 = u_t * t0 / (1. + a), u_t * t1 / (1. + a)
    moment = np.divide(2. * np.arctan2(v1 - v0, 1. + v1 * v0), u_t, out=t1 - t0, where=u_t > 0.)
    angle = anomaly * (w1 - w0) + moment
    theta = np.column_stack((u_y * angle, -u_x * angle, np.zeros(len(angle))))
    return rotate_vectors(spin, theta)


def angular_velocity_si(beta, gamma, anomaly, charge_c, mass_kg, magnetic_t, electric_v_m=None):
    """Rest polarization angular velocity in rad/s with signed SI q and m."""
    if not np.isfinite(mass_kg) or mass_kg <= 0. or not np.isfinite(charge_c):
        raise ValueError("Physical mass must be positive and charge finite")
    electric_over_c = None if electric_v_m is None else np.asarray(electric_v_m) / const.c
    return -(charge_c / mass_kg) * bmt_field_term(beta, gamma, anomaly, magnetic_t, electric_over_c)
