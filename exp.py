import json, time
import numpy as np, scipy.linalg as sla, scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.optimize import lsq_linear
from raceline import *

R = {}

c, wr, wl, ref = load_track("Monza"); nv = normals(c); n = len(c)
A, b = build_system(c, nv); lo, hi = bounds(wr, wl, 1.0)
a_unc = solve_unconstrained(A, b, "cholesky")
M = A.T @ A; g0 = A.T @ b
fixed = np.zeros(n, bool); val = np.zeros(n)
for it in range(1, 60):
    free = ~fixed; a = val.copy()
    a[free] = sla.solve(M[np.ix_(free, free)], -g0[free] - M[np.ix_(free, fixed)] @ val[fixed], assume_a="pos")
    vh = free & (a > hi); vl = free & (a < lo)
    if not (vh | vl).any(): break
    fixed |= vh | vl; val[vh] = hi[vh]; val[vl] = lo[vl]
a_clamp, clamp_it = a, it
hist = {}
t0 = time.perf_counter(); a_admm, k_admm = admm_box_qp(A, b, lo, hi, rho=0.003); t_admm = time.perf_counter() - t0
t0 = time.perf_counter(); r_trf = lsq_linear(A, -b, bounds=(lo, hi), method="trf", tol=1e-12, max_iter=5000); t_trf = time.perf_counter() - t0
R["E1"] = dict(
    n=n, L=arclength(c)[2],
    unc=dict(obj=objective(A, b, a_unc), viol=int(np.sum((a_unc > hi) | (a_unc < lo))), maxabs=float(np.abs(a_unc).max())),
    clamp=dict(obj=objective(A, b, a_clamp), iters=clamp_it, nfixed=int(fixed.sum())),
    admm=dict(obj=objective(A, b, a_admm), iters=k_admm, time=t_admm),
    trf=dict(obj=objective(A, b, r_trf.x), time=t_trf),
    center_obj=objective(A, b, np.zeros(n)))
np.savez("e1_monza.npz", c=c, nv=nv, wr=wr, wl=wl, a_unc=a_unc, a_clamp=a_clamp, a_admm=a_admm)
print("E1", json.dumps(R["E1"], indent=1))


conv = {}
fstar = R["E1"]["trf"]["obj"]
for rho in [0.001, 0.003, 0.01, 0.03]:
    h = []; admm_box_qp(A, b, lo, hi, rho=rho, max_iter=20000, hist=h)
    conv[str(rho)] = [(k, f - fstar) for k, f, _, _ in h]
json.dump(conv, open("admm_conv.json", "w"))


log = []
t0 = time.perf_counter(); p, tot = optimize_line(c, wr, wl, 1.0, n_outer=6, log=log); t_opt = time.perf_counter() - t0
R["E2"] = dict(log=log, time=t_opt, admm_total=tot)
s_c, v_c, T_c, _ = speed_profile(c); s_p, v_p, T_p, _ = speed_profile(p); s_r, v_r, T_r, _ = speed_profile(ref)
k_c, k_p, k_r = menger_curvature(c), menger_curvature(p), menger_curvature(ref)
d_ref = dist_to_polyline(p, ref)
R["E2"].update(T_center=T_c, T_ours=T_p, T_ref=T_r, L_center=arclength(c)[2], L_ours=arclength(p)[2], L_ref=arclength(ref)[2],
               sk_center=float(np.sum(k_c**2)), sk_ours=float(np.sum(k_p**2)), sk_ref=float(np.sum(k_r**2)),
               mk_center=float(np.abs(k_c).max()), mk_ours=float(np.abs(k_p).max()), mk_ref=float(np.abs(k_r).max()),
               rms_ref=float(np.sqrt(np.mean(d_ref**2))), max_ref=float(d_ref.max()),
               vmin_c=float(v_c.min()*3.6), vmin_p=float(v_p.min()*3.6))
np.savez("e2_monza.npz", p=p, ref=ref, s_c=s_c, v_c=v_c, s_p=s_p, v_p=v_p, s_r=s_r, v_r=v_r, k_c=k_c, k_p=k_p, k_r=k_r)
print("E2", json.dumps({k: v for k, v in R["E2"].items() if k != "log"}, indent=1))


rows = []
for name in ["Monza", "Spa", "Silverstone", "Suzuka", "Budapest", "Sakhir", "Catalunya", "YasMarina"]:
    c3, wr3, wl3, ref3 = load_track(name)
    t0 = time.perf_counter(); p3, tot3 = optimize_line(c3, wr3, wl3, 1.0, n_outer=5); tt = time.perf_counter() - t0
    kc, kp = menger_curvature(c3), menger_curvature(p3)
    _, _, Tc, _ = speed_profile(c3); _, _, Tp, _ = speed_profile(p3); _, _, Tr, _ = speed_profile(ref3)
    d3 = dist_to_polyline(p3, ref3)
    rows.append(dict(track=name, n=len(c3), L=arclength(c3)[2], sk_c=float(np.sum(kc**2)), sk_p=float(np.sum(kp**2)),
                     Tc=Tc, Tp=Tp, Tr=Tr, rms=float(np.sqrt(np.mean(d3**2))), time=tt, admm=tot3))
    print(rows[-1])
R["E3"] = rows

rho = 0.003
num = []
for nn in [500, 1000, 2000, 4000]:
    cc = resample(c, nn); nvv = normals(cc)
    As, bs = build_system(cc, nvv, sparse=True); Ad = As.toarray()
    Ms = (As.T @ As + rho * sp.eye(nn)).tocsc(); Md = Ms.toarray(); rhs = -(As.T @ bs)
    out = dict(n=nn)
    def tm(f, rep=3):
        best = 1e9
        for _ in range(rep):
            t0 = time.perf_counter(); x = f(); best = min(best, time.perf_counter() - t0)
        return best, x
    out["lu"], x_lu = tm(lambda: sla.lu_solve(sla.lu_factor(Md), rhs))
    out["chol"], x_ch = tm(lambda: sla.cho_solve(sla.cho_factor(Md), rhs))
    Aaug = np.vstack([Ad, np.sqrt(rho) * np.eye(nn)]); baug = np.concatenate([-bs, np.zeros(nn)])
    def qr():
        Q, Rr = np.linalg.qr(Aaug, mode="reduced"); return sla.solve_triangular(Rr, Q.T @ baug)
    out["qr"], x_qr = tm(qr, rep=1 if nn >= 2000 else 3)
    out["splu"], x_sp = tm(lambda: spla.splu(Ms).solve(rhs))
    lu_f = spla.splu(Ms)
    out["splu_solve_only"], _ = tm(lambda: lu_f.solve(rhs), rep=20)
    out["nnz"] = int(Ms.nnz); out["density"] = Ms.nnz / nn**2
    out["diff_qr_lu"] = float(np.abs(x_qr - x_lu).max())
    if nn <= 2000:
        out["condA"] = float(np.linalg.cond(Aaug)); out["condM"] = float(np.linalg.cond(Md))
        out["condAtA_norho"] = float(np.linalg.cond(Ad.T @ Ad))
    num.append(out); print(out)
R["E4"] = num

marg = []
for m in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    pm, _ = optimize_line(c, wr, wl, m, n_outer=5)
    _, _, Tm, _ = speed_profile(pm)
    marg.append(dict(margin=m, T=Tm, sk=float(np.sum(menger_curvature(pm)**2))))
    print(marg[-1])
R["E5"] = marg
json.dump(R, open("results.json", "w"), indent=1, default=float)
