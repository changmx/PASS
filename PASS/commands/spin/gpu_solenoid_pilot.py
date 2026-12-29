"""Native GPU BMT transport for pure aligned uniform-field solenoids."""
from functools import lru_cache
import numpy as np

_CODE = r"""
#if PASS_FLOAT
using orbit_t = float;
#else
using orbit_t = double;
#endif

__device__ void spin_rotate(
    double& sx,
    double& sy,
    double& ss,
    double ax,
    double ay,
    double az
) {
    double a2 = ax * ax + ay * ay + az * az;
    double a = sqrt(a2);
    double t1 = a2 < 1.e-12 ? 1. - a2 / 6. : sin(a) / a;
    double sh = sin(.5 * a);
    double t2 = a2 < 1.e-12 ? .5 - a2 / 24. : 2. * sh * sh / a2;
    double cx = ay * ss - az * sy;
    double cy = az * sx - ax * ss;
    double cz = ax * sy - ay * sx;
    sx += t1 * cx + t2 * (ay * cz - az * cy);
    sy += t1 * cy + t2 * (az * cx - ax * cz);
    ss += t1 * cz + t2 * (ax * cy - ay * cx);
}

__device__ void edge_rotate(
    double& sx,
    double& sy,
    double& ss,
    double x,
    double y,
    double px,
    double py,
    double r,
    double ks,
    double beta_gamma,
    double anomaly,
    double direction
) {
    double ux = px + .25 * ks * y, uy = py - .25 * ks * x;
    double uz2 = r * r - ux * ux - uy * uy;
    if (!(uz2 > 0. && isfinite(uz2))) {
        sx = sy = ss = nan("");
        return;
    }
    double uz = sqrt(uz2), gamma = hypot(1., beta_gamma * r);
    double bx = -.5 * direction * ks * x, by = -.5 * direction * ks * y;
    double vx = beta_gamma * ux / gamma, vy = beta_gamma * uy / gamma, vs = beta_gamma * uz / gamma;
    double parallel = anomaly * gamma / (gamma + 1.) * (vx * bx + vy * by);
    double scale = -gamma / uz, factor = anomaly + 1. / gamma;
    spin_rotate(sx, sy, ss, scale * (factor * bx - parallel * vx), scale * (factor * by - parallel * vy), -scale * parallel * vs);
}

extern "C" __global__ void track_solenoid_spin_pilot(
    const orbit_t* x,
    const orbit_t* px,
    const orbit_t* y,
    const orbit_t* py,
    const orbit_t* dp,
    const int* tag,
    double* spin,
    int start,
    int end,
    double beta_gamma,
    double anomaly,
    double ks,
    double length,
    int stage,
    int use_edges
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (i >= end || tag[i] <= 0)
        return;
    double r = 1. + static_cast<double>(dp[i]);
    double xi = x[i], yi = y[i], pxi = px[i], pyi = py[i];
    double ux = pxi + .5 * ks * yi, uy = pyi - .5 * ks * xi;
    double uz2 = r * r - ux * ux - uy * uy;
    if (!(r > 0. && uz2 > 0. && isfinite(uz2))) {
        spin[3 * i] = spin[3 * i + 1] = spin[3 * i + 2] = nan("");
        return;
    }
    double sx = spin[3 * i], sy = spin[3 * i + 1], ss = spin[3 * i + 2];
    if (use_edges)
        edge_rotate(sx, sy, ss, xi, yi, pxi, pyi, r, ks, beta_gamma, anomaly, stage == 0 ? 1. : -1.);
    if (stage == 0) {
        double uz = sqrt(uz2), gamma = hypot(1., beta_gamma * r);
        double vx = beta_gamma * ux / gamma, vy = beta_gamma * uy / gamma, vs = beta_gamma * uz / gamma;
        double orbit_angle = -ks * length / uz;
        double projection = anomaly * gamma * gamma / (gamma + 1.) * vs;
        spin_rotate(sx, sy, ss, -orbit_angle * projection * vx, -orbit_angle * projection * vy, orbit_angle * (anomaly * gamma - projection * vs));
        spin_rotate(sx, sy, ss, 0., 0., orbit_angle);
    }
    spin[3 * i] = sx;
    spin[3 * i + 1] = sy;
    spin[3 * i + 2] = ss;
}
"""


@lru_cache(maxsize=None)
def _kernel(precision):
    import cupy as cp
    return cp.RawKernel(_CODE, "track_solenoid_spin_pilot", options=("--std=c++14", f"-DPASS_FLOAT={int(np.dtype(precision).itemsize==4)}"))


def solenoid_spin(beam, bunch, ks, length, stage):
    """Run exactly around the existing uniform solenoid orbital launch."""
    p = beam.particles
    start, end = bunch.start_idx, bunch.end_idx
    edges = beam.spin_config.edge_model == "hard-edge"
    if end <= start or (stage == 1 and not edges):
        return
    _kernel(np.dtype(p.dtype).str)(((end - start + 255) // 256, ), (256, ),
                                   (p.x, p.px, p.y, p.py, p.dp, p.tag, p.spin, np.int32(start), np.int32(end), np.float64(bunch.p0 / bunch.m0),
                                    np.float64(beam.spin_anomaly), np.float64(ks), np.float64(length), np.int32(stage), np.int32(edges)))
