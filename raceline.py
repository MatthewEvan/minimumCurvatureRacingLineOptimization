import os
import time
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import lsq_linear

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = next((os.path.join(HERE, d) for d in ("racetrack-database", "racetrack-database-master",
             os.path.join("racetrack-database-master", "racetrack-database-master"))
             if os.path.isdir(os.path.join(HERE, d, "tracks"))), None)
if DATA is None:
    raise SystemExit("Folder racetrack-database tidak ditemukan. Taruh di folder yang sama dengan raceline.py")


def load_track(name):
    t = np.loadtxt(f"{DATA}/tracks/{name}.csv", delimiter=",", comments="#")
    r = np.loadtxt(f"{DATA}/racelines/{name}.csv", delimiter=",", comments="#")
    return t[:, :2], t[:, 2], t[:, 3], r


def normals(c):
    t = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    return t @ R.T


def second_diff_matrix(n, sparse=False):
    if sparse:
        e = np.ones(n)
        D = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1], format="lil")
        D[0, n - 1] = 1
        D[n - 1, 0] = 1
        return D.tocsr()
    D = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    D[0, -1] = 1
    D[-1, 0] = 1
    return D


def build_system(c, nv, sparse=False):
    n = len(c)
    D = second_diff_matrix(n, sparse)
    if sparse:
        A = sp.vstack([D @ sp.diags(nv[:, 0]), D @ sp.diags(nv[:, 1])]).tocsr()
    else:
        A = np.vstack([D * nv[:, 0][None, :], D * nv[:, 1][None, :]])
    b = np.concatenate([D @ c[:, 0], D @ c[:, 1]])
    return A, b


def bounds(wr, wl, margin):
    return -(wr - margin), (wl - margin)


def solve_unconstrained(A, b, method="lu"):
    if method == "lu":
        M = A.T @ A
        lu, piv = sla.lu_factor(M)
        return sla.lu_solve((lu, piv), -A.T @ b)
    if method == "cholesky":
        M = A.T @ A
        cf = sla.cho_factor(M)
        return sla.cho_solve(cf, -A.T @ b)
    if method == "qr":
        Q, R = np.linalg.qr(A, mode="reduced")
        return sla.solve_triangular(R, -Q.T @ b)
    if method == "sparse_lu":
        M = (A.T @ A).tocsc()
        return spla.splu(M).solve(-(A.T @ b))
    raise ValueError(method)


def solve_clamped(A, b, lo, hi, max_iter=100, log=None):
    n = A.shape[1]
    M = A.T @ A
    g0 = A.T @ b
    alpha = np.zeros(n)
    fixed = np.zeros(n, dtype=bool)
    val = np.zeros(n)
    for it in range(1, max_iter + 1):
        free = ~fixed
        rhs = -g0[free] - M[np.ix_(free, fixed)] @ val[fixed]
        alpha = val.copy()
        alpha[free] = sla.solve(M[np.ix_(free, free)], rhs, assume_a="pos")
        viol_hi = free & (alpha > hi + 1e-9)
        viol_lo = free & (alpha < lo - 1e-9)
        nviol = int(viol_hi.sum() + viol_lo.sum())

        grad = M @ alpha + g0
        release = fixed & (((alpha >= hi - 1e-9) & (grad > 1e-9)) | ((alpha <= lo + 1e-9) & (grad < -1e-9)))
        if log is not None:
            log.append((it, nviol, int(fixed.sum()), int(release.sum())))
        if nviol == 0 and release.sum() == 0:
            return alpha, it
        if nviol > 0:
            fixed |= viol_hi | viol_lo
            val[viol_hi] = hi[viol_hi]
            val[viol_lo] = lo[viol_lo]
        else:
            fixed &= ~release
    return alpha, max_iter


def solve_bvls(A, b, lo, hi):
    res = lsq_linear(A, -b, bounds=(lo, hi), method="bvls", lsmr_tol="auto")
    return res.x


def menger_curvature(p):
    a = p - np.roll(p, 1, axis=0)
    bb = np.roll(p, -1, axis=0) - p
    cc = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    cross = a[:, 0] * bb[:, 1] - a[:, 1] * bb[:, 0]
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(bb, axis=1) * np.linalg.norm(cc, axis=1)
    return 2 * cross / den


def arclength(p):
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    return seg, np.concatenate([[0], np.cumsum(seg)[:-1]]), seg.sum()


VEH = dict(m=800.0, P=750e3, mu=1.6, kdf=0.0052, kdrag=0.00109, g=9.81, vmax=95.0)


def speed_profile(p, veh=VEH):
    seg, s, L = arclength(p)
    k = np.abs(menger_curvature(p))
    g, mu, kdf = veh["g"], veh["mu"], veh["kdf"]

    v_lim = np.full(len(p), veh["vmax"])
    ok = k > mu * kdf
    v_lim[ok] = np.minimum(veh["vmax"], np.sqrt(mu * g / (k[ok] - mu * kdf)))
    n = len(p)
    v = v_lim.copy()
    for _ in range(2):
        for i in range(n):
            j = (i + 1) % n
            vi = v[i]
            a = min(veh["P"] / (veh["m"] * max(vi, 1.0)), mu * (g + kdf * vi**2)) - veh["kdrag"] * vi**2
            v[j] = min(v[j], np.sqrt(max(vi**2 + 2 * max(a, 0) * seg[i], 0)))
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            vj = v[j]
            a = mu * (g + kdf * vj**2) + veh["kdrag"] * vj**2
            v[i] = min(v[i], np.sqrt(vj**2 + 2 * a * seg[i]))
    t = np.sum(seg / (0.5 * (v + np.roll(v, -1))))
    return s, v, t, v_lim


def offsets_of(c, nv, line, window=60):
    q0 = line
    e = np.roll(line, -1, axis=0) - line
    al = np.full(len(c), np.nan)
    m = len(line)
    for i in range(len(c)):
        n_ = nv[i]
        j0 = int(round(i * m / len(c)))
        idx = np.arange(j0 - window, j0 + window + 1) % m
        e_ = e[idx]
        det = -n_[0] * e_[:, 1] + n_[1] * e_[:, 0]
        r = q0[idx] - c[i]
        t = (-r[:, 0] * e_[:, 1] + r[:, 1] * e_[:, 0]) / det
        s = (n_[0] * r[:, 1] - n_[1] * r[:, 0]) / det
        ok = (s >= 0) & (s <= 1) & np.isfinite(t) & (np.abs(t) < 30)
        if ok.any():
            al[i] = t[ok][np.argmin(np.abs(t[ok]))]
    return al


def objective(A, b, alpha):
    r = A @ alpha + b
    return float(r @ r)


def admm_box_qp(A, b, lo, hi, rho=0.003, tol=1e-6, max_iter=50000, z0=None, hist=None):
    A = sp.csr_matrix(A)
    n = A.shape[1]
    M = (A.T @ A + rho * sp.eye(n)).tocsc()
    lu = spla.splu(M)
    g = A.T @ b
    z = np.zeros(n) if z0 is None else np.clip(z0, lo, hi)
    u = np.zeros(n)
    for k in range(1, max_iter + 1):
        x = lu.solve(rho * (z - u) - g)
        zo = z
        z = np.clip(x + u, lo, hi)
        u += x - z
        rp = np.linalg.norm(x - z)
        rd = rho * np.linalg.norm(z - zo)
        if hist is not None and (k % 25 == 0 or k == 1):
            r = A @ z + b
            hist.append((k, float(r @ r), rp, rd))
        if rp < tol and rd < tol:
            break
    return z, k


def resample(p, n):
    seg, s, L = arclength(p)
    pp = np.vstack([p, p[:1]])
    ss = np.concatenate([s, [L]])
    t = np.linspace(0, L, n, endpoint=False)
    return np.column_stack([np.interp(t, ss, pp[:, 0]), np.interp(t, ss, pp[:, 1])])


def boundaries(c, wr, wl):
    nv = normals(c)
    return c + wl[:, None] * nv, c - wr[:, None] * nv


def optimize_line(c, wr, wl, margin=1.0, n_outer=5, rho=0.003, log=None):
    left, right = boundaries(c, wr, wl)
    ref = c.copy()
    lo, hi = bounds(wr, wl, margin)
    total_admm = 0
    for it in range(n_outer):
        nv = normals(ref)
        if it > 0:
            dl = offsets_of(ref, nv, left)
            dr = -offsets_of(ref, nv, right)
            lo, hi = -(dr - margin), (dl - margin)
        A, b = build_system(ref, nv, sparse=True)
        alpha, k = admm_box_qp(A, b, lo, hi, rho=rho)
        total_admm += k
        p = ref + alpha[:, None] * nv
        kap = menger_curvature(p)
        if log is not None:
            log.append(dict(outer=it + 1, admm_iter=k, sumk2=float(np.sum(kap**2)),
                            maxk=float(np.abs(kap).max()), max_step=float(np.abs(alpha).max() if it > 0 else np.nan)))
        ref = resample(p, len(c))
    return ref, total_admm


def dist_to_polyline(p, line):
    q0 = line
    e = np.roll(line, -1, axis=0) - line
    ee = np.sum(e * e, axis=1)
    out = np.empty(len(p))
    for i, x in enumerate(p):
        t = np.clip(((x - q0) * e).sum(1) / ee, 0, 1)
        d = q0 + t[:, None] * e - x
        out[i] = np.sqrt((d * d).sum(1).min())
    return out
