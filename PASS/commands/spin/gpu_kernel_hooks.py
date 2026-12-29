"""FP64 spin state and explicit hooks into the native GPU orbital maps.

The no-spin kernel source and argument list are never changed.
"""

SPIN_CUDA = r"""
struct PassSpin {
    double* out;
    double sx, sy, ss, bg, g;
    bool edges;
    __device__ PassSpin(
        double* p,
        int i,
        double bg_,
        double g_,
        int edges_
    )
        : out(p + 3 * i),
          sx(out[0]),
          sy(out[1]),
          ss(out[2]),
          bg(bg_),
          g(g_),
          edges(edges_ != 0) {}
    __device__ ~PassSpin() {
        out[0] = sx;
        out[1] = sy;
        out[2] = ss;
    }

    __device__ void invalid() {
        sx = sy = ss = nan("");
    }
    __device__ void rot(
        double ax,
        double ay,
        double az
    ) {
        double a2 = ax * ax + ay * ay + az * az, a = sqrt(a2);
        double sa = a2 < 1.e-12 ? 1. - a2 / 6. : sin(a) / a;
        double sh = sin(.5 * a), sb = a2 < 1.e-12 ? .5 - a2 / 24. : 2. * sh * sh / a2;
        double cx = ay * ss - az * sy, cy = az * sx - ax * ss, cz = ax * sy - ay * sx;
        sx += sa * cx + sb * (ay * cz - az * cy);
        sy += sa * cy + sb * (az * cx - ax * cz);
        ss += sa * cz + sb * (ax * cy - ay * cx);
    }
    __device__ bool kin(
        double px,
        double py,
        double dp,
        double& ps,
        double& gamma,
        double& vx,
        double& vy,
        double& vs
    ) {
        double r = 1. + dp, psq = r * r - px * px - py * py;
        if (!(r > 0. && psq > 0. && isfinite(psq))) {
            invalid();
            return false;
        }
        ps = sqrt(psq);
        gamma = hypot(1., bg * r);
        double a = bg / gamma;
        vx = a * px;
        vy = a * py;
        vs = a * ps;
        return true;
    }
    __device__ void magnetic(
        double px,
        double py,
        double dp,
        double bx,
        double by,
        double bs,
        bool midpoint,
        double frame_y = 0.
    ) {
        if (midpoint) {
            px -= .5 * by;
            py += .5 * bx;
        }
        double ps, gamma, vx, vy, vs;
        if (!kin(px, py, dp, ps, gamma, vx, vy, vs))
            return;
        double projection = g * gamma / (gamma + 1.) * (bx * vx + by * vy + bs * vs);
        double factor = g + 1. / gamma, scale = -gamma / ps;
        rot(scale * (factor * bx - projection * vx), scale * (factor * by - projection * vy) + frame_y, scale * (factor * bs - projection * vs));
    }
    __device__ void thin_dipole(
        double px,
        double py,
        double dp,
        double dpx,
        double dpy
    ) {
        double ps, gamma, vx, vy, vs;
        if (!kin(px, py, dp, ps, gamma, vx, vy, vs))
            return;
        double momentum_ratio = 1. + dp, px_final = px + dpx, py_final = py + dpy;
        double ps_final_sq = momentum_ratio * momentum_ratio - px_final * px_final - py_final * py_final;
        if (!(ps_final_sq > 0. && isfinite(ps_final_sq))) {
            invalid();
            return;
        }
        double kick = hypot(dpx, dpy);
        if (kick == 0.)
            return;
        double scale = 2. * atan2(kick, ps + sqrt(ps_final_sq)) / kick;
        double ax = -dpy * scale, ay = dpx * scale;
        double projection = gamma / (gamma + 1.) * (ax * vx + ay * vy);
        double factor = g * gamma;
        rot(factor * (ax - projection * vx), factor * (ay - projection * vy), -factor * projection * vs);
        rot(ax, ay, 0.);
    }
    __device__ void uniform_y(
        double px,
        double py,
        double dp,
        double orbit_angle,
        double local_angle
    ) {
        double ps, gamma, vx, vy, vs;
        if (!kin(px, py, dp, ps, gamma, vx, vy, vs))
            return;
        double projection = g * gamma * gamma / (gamma + 1.) * vy;
        rot(-orbit_angle * projection * vx, orbit_angle * (g * gamma - projection * vy), -orbit_angle * projection * vs);
        rot(0., local_angle, 0.);
    }
    __device__ void bend(
        double px,
        double px_out,
        double py,
        double dp,
        double frame_angle
    ) {
        const double momentum_ratio = 1. + dp;
        const double ps_sq = momentum_ratio * momentum_ratio - px * px - py * py;
        const double ps_out_sq = momentum_ratio * momentum_ratio - px_out * px_out - py * py;
        if (!(ps_sq > 0. && ps_out_sq > 0.)) {
            invalid();
            return;
        }
        const double local_angle = 2. * atan2(px_out - px, sqrt(ps_sq) + sqrt(ps_out_sq));
        uniform_y(px, py, dp, local_angle - frame_angle, local_angle);
    }
    __device__ void bend_dkd(
        double L,
        double h,
        double k,
        double x,
        double px,
        double py,
        double dp
    ) {
        double by = k * L * (1. + h * x), pxm = px + .5 * (h * L * (1. + dp) - by);
        magnetic(pxm, py, dp, 0., by, 0., false, h * L);
    }
    template <class T>
    __device__ void poly(
        double x,
        double px,
        double y,
        double py,
        double dp,
        const T* kn,
        const T* ks,
        const T* inv,
        int order,
        double scale,
        bool primitive,
        bool thin = false
    ) {
        double re = 0., im = 0.;
        bool pure_dipole = thin;
        for (int n = order; n >= 0; --n) {
            if (n > 0 && (kn[n] != 0. || ks[n] != 0.))
                pure_dipole = false;
            double f = (double)inv[n] * scale / (primitive ? n + 1. : 1.);
            double v = re * x - im * y + (double)kn[n] * f;
            im = re * y + im * x + (double)ks[n] * f;
            re = v;
        }
        if (primitive)
            magnetic(px, py, dp, 0., 0., re * y + im * x, false);
        else if (pure_dipole)
            thin_dipole(px, py, dp, -re, im);
        else
            magnetic(px, py, dp, im, re, 0., true);
    }
    __device__ void quad_edge(
        double x,
        double px,
        double y,
        double py,
        double dp,
        double k,
        double skew,
        double direction
    ) {
        if (edges)
            magnetic(px, py, dp, 0., 0., direction * (k * x * y + .5 * skew * (x * x - y * y)), false);
    }
    __device__ void quad_body(
        double u,
        double pu,
        double v,
        double pv,
        double dp,
        double ct,
        double st,
        double K,
        double L,
        double px,
        double py,
        double px_final,
        double py_final
    ) {
        double r = 1. + dp, w = sqrt(fabs(K)), a = w * L * .5;
        double cu, su, cv, sv;
        if (fabs(K) < 1.e-15) {
            cu = cv = 1.;
            su = sv = .5 * L;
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
        double pum = -K * u * su * r + cu * pu, pvm = K * v * sv * r + cv * pv;
        double pxm = ct * pum - st * pvm, pym = st * pum + ct * pvm;
        thin_dipole(px, py, dp, pxm - px, pym - py);
        thin_dipole(pxm, pym, dp, px_final - pxm, py_final - pym);
    }
    __device__ void electric(
        double px,
        double py,
        double m,
        double po,
        double pn
    ) {
        double ux = px / m, uy = py / m, ut = hypot(ux, uy), a = hypot(1., ut);
        double r0 = po / m, r1 = pn / m;
        if (!(r0 >= ut && r1 >= ut)) {
            invalid();
            return;
        }
        double w0 = asinh(sqrt((r0 - ut) * (r0 + ut)) / a), w1 = asinh(sqrt((r1 - ut) * (r1 + ut)) / a);
        double t0 = tanh(.5 * w0), t1 = tanh(.5 * w1);
        double v0 = ut * t0 / (1. + a), v1 = ut * t1 / (1. + a);
        double mom = ut > 0. ? 2. * atan2(v1 - v0, 1. + v0 * v1) / ut : t1 - t0;
        double a0 = g * (w1 - w0) + mom;
        rot(uy * a0, -ux * a0, 0.);
    }
};
"""


def replace_once(source, old, new):
    n = source.count(old)
    if n != 1:
        raise ValueError(f"Spin CUDA injection expected one hook, found {n}: {old[:90]!r}")
    return source.replace(old, new)


def add_parameter(source, name, parameter, argument):
    """Match balanced parameter lists for one known CUDA function."""
    import re
    found = list(re.finditer(r"\b" + name + r"\(", source))
    ndef = 0
    for match in reversed(found):
        j = match.end()
        depth = 1
        while depth:
            depth += (source[j] == "(") - (source[j] == ")")
            j += 1
        is_definition = source[j:].lstrip().startswith("{")
        if is_definition:
            ndef += 1
        source = source[:j - 1] + (", " + (parameter if is_definition else argument)) + source[j - 1:]
    if ndef != 1:
        raise ValueError(f"Expected one definition of {name}, got {ndef}")
    return source


def spin_launch_args(beam, bunch):
    import numpy as np
    return (beam.particles.spin, np.float64(bunch.p0 / bunch.m0), np.float64(beam.spin_anomaly), np.int32(beam.spin_config.edge_model == "hard-edge"))


def extend_main(source, name, index, extra=""):
    # The original kernel parameter list is preserved; append independent
    # FP64 spin state arguments. Construction is after the live-mask guard.
    import re
    m = re.search(r'extern "C" __global__ void ' + name + r'\(', source)
    if m is None:
        raise ValueError(name)
    j = m.end()
    depth = 1
    while depth:
        depth += (source[j] == "(") - (source[j] == ")")
        j += 1
    source = source[:j - 1] + ", double* spins,double spin_bg,double spin_G,int spin_edges" + extra + source[j - 1:]
    guard = f"if ({index} >= end"
    i = source.index(guard, j)
    k = source.index("return;", i) + len("return;")
    source = source[:k] + f"\n    PassSpin sp(spins,{index},spin_bg,spin_G,spin_edges);" + source[k:]
    return source


def readonly_shadow(source):
    """The native orbital launch is separate and unchanged.

    Reproduce its integration nodes in thread-local registers for BMT.
    No orbital coordinate, tag or loss record is written by this kernel.
    """
    import re
    pattern = r"\b(?:x|px|y|py|z|dp|tag|lp|lt|lost_position|lost_turn)\s*\[\s*(?:i|index)\s*\]\s*(?:\+=|-=|=(?!=))[^;]*;"
    result, n = re.subn(pattern, "(void)0;", source)
    if n < 3:
        raise RuntimeError(f"Expected native orbit writes, found {n}")
    return result


def append_call_argument(source, name, argument):
    import re
    for match in reversed(list(re.finditer(r"\b" + name + r"\(", source))):
        j = match.end()
        depth = 1
        while depth:
            depth += (source[j] == "(") - (source[j] == ")")
            j += 1
        source = source[:j - 1] + ", " + argument + source[j - 1:]
    return source


from functools import lru_cache


@lru_cache(maxsize=None)
def _poly_device_kernel(dtype, device):
    import cupy as cp
    import numpy as np
    ctype = "float" if np.dtype(dtype).itemsize == 4 else "double"
    code = "using orbit_t=" + ctype + ";\n"
    code += SPIN_CUDA + r"""
extern "C" __global__ void spin_poly(
    const orbit_t* x,
    const orbit_t* px,
    const orbit_t* y,
    const orbit_t* py,
    const orbit_t* dp,
    const int* tag,
    int start,
    int end,
    const orbit_t* kn,
    const orbit_t* ks,
    const orbit_t* inv,
    int order,
    double scale,
    int primitive,
    double* spins,
    double bg,
    double G,
    int edges
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (i >= end || tag[i] <= 0)
        return;
    PassSpin sp(spins, i, bg, G, edges);
    if (!primitive || edges)
        sp.poly(x[i], px[i], y[i], py[i], dp[i], kn, ks, inv, order, scale, primitive != 0);
}
"""
    return cp.RawKernel(code, "spin_poly", options=("--std=c++14", ))


def poly_device(beam, bunch, buffers, order, scale, primitive=False):
    import cupy as cp
    import numpy as np
    p = beam.particles
    if getattr(p, "spin", None) is None or bunch.end_idx <= bunch.start_idx:
        return
    args = (p.x, p.px, p.y, p.py, p.dp, p.tag, np.int32(bunch.start_idx), np.int32(
        bunch.end_idx), *buffers, np.int32(order), np.float64(scale), np.int32(primitive)) + spin_launch_args(beam, bunch)
    _poly_device_kernel(p.dtype.str, cp.cuda.runtime.getDevice())(((bunch.end_idx - bunch.start_idx + 255) // 256, ), (256, ), args)
