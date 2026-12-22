import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from raceline import *

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "lines.linewidth": 1.0, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "stix"})
import os; os.makedirs("fig", exist_ok=True)
COL, FULL = 3.37, 7.0
from matplotlib.ticker import FuncFormatter, ScalarFormatter
class KomaFmt(ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos)
def koma(ax):
    for a in (ax.xaxis, ax.yaxis):
        if a.get_scale() == "linear":
            a.set_major_formatter(KomaFmt())
def fk(x, d=2):
    return f"{x:.{d}f}"
C_CEN, C_OUR, C_REF, C_BND, C_BAD = "#8a8a8a", "#c0392b", "#1f5fa8", "#333333", "#e69f00"
R = json.load(open("results.json"))
e1 = np.load("e1_monza.npz"); e2 = np.load("e2_monza.npz")
c, nv, wr, wl = e1["c"], e1["nv"], e1["wr"], e1["wl"]
left, right = boundaries(c, wr, wl)
p, ref = e2["p"], e2["ref"]

def track(ax, lw=0.6):
    ax.plot(*np.vstack([left, left[:1]]).T, color=C_BND, lw=lw)
    ax.plot(*np.vstack([right, right[:1]]).T, color=C_BND, lw=lw)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)

# Gambar 1
fig, ax = plt.subplots(figsize=(COL, 2.3))
i0, i1 = 1024, 1056
sl = slice(i0, i1)
ax.fill(np.concatenate([left[sl, 0], right[sl][::-1, 0]]), np.concatenate([left[sl, 1], right[sl][::-1, 1]]), color="#eeeeee", lw=0)
ax.plot(*left[sl].T, color=C_BND, lw=0.8); ax.plot(*right[sl].T, color=C_BND, lw=0.8)
ax.plot(*c[sl].T, "o-", color=C_CEN, ms=2, lw=0.8, label=r"centerline $\mathbf{c}_i$")
ax.plot(*p[sl].T, "-", color=C_OUR, lw=1.3, label=r"racing line $\mathbf{p}_i$")
for i in range(i0 + 2, i1, 5):
    ax.add_patch(FancyArrowPatch(c[i], c[i] + 8 * nv[i], arrowstyle="-|>", mutation_scale=7, color=C_REF, lw=0.9))
i = i0 + 14
alpha_i = (p[i] - c[i]) @ nv[i]
ax.plot(*np.array([c[i], c[i] + alpha_i * nv[i]]).T, ":", color="k", lw=0.8)
ax.annotate(r"$\alpha_i\,\mathbf{n}_i$", c[i] + 0.5 * alpha_i * nv[i], xytext=(-32, 14), textcoords="offset points", fontsize=8)
ax.plot([], [], color=C_REF, label=r"normal vector $\mathbf{n}_i$")
ax.set_aspect("equal"); ax.axis("off"); ax.legend(loc="upper left", frameon=False)
fig.tight_layout(pad=0.2); fig.savefig("fig/fig1_konsep.png"); plt.close(fig)

# Gambar 2
fig = plt.figure(figsize=(COL, 3.0))
gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1, 1], wspace=0.04, hspace=0.14)
ax = fig.add_subplot(gs[:, 0]); track(ax, 0.5)
ax.plot(*np.vstack([c, c[:1]]).T, color=C_CEN, lw=0.6, ls="--", label="centerline")
ax.plot(*np.vstack([p, p[:1]]).T, color=C_OUR, lw=0.9, label="optimized")
zooms = [("Variante del Rettifilo", 172, 212), ("Variante della Roggia", 416, 454), ("Variante Ascari", 776, 842), ("Curva Parabolica", 1008, 1066)]
for k, (nm, a, bnd) in enumerate(zooms):
    seg = np.r_[a:bnd]
    xs, ys = c[seg, 0], c[seg, 1]
    pad = 15
    ax.add_patch(plt.Rectangle((xs.min() - pad, ys.min() - pad), np.ptp(xs) + 2 * pad, np.ptp(ys) + 2 * pad, fill=False, ec="k", lw=0.5))
    ax.annotate(str(k + 1), (xs.max() + pad, ys.max() + pad), fontsize=6)
    axz = fig.add_subplot(gs[k // 2, 1 + k % 2])
    sl = np.r_[a - 10:bnd + 10] % len(c)
    axz.fill(np.concatenate([left[sl, 0], right[sl][::-1, 0]]), np.concatenate([left[sl, 1], right[sl][::-1, 1]]), color="#eeeeee", lw=0)
    axz.plot(*left[sl].T, color=C_BND, lw=0.6); axz.plot(*right[sl].T, color=C_BND, lw=0.6)
    axz.plot(*c[sl].T, color=C_CEN, lw=0.7, ls="--")
    axz.plot(*ref[np.r_[a - 10:bnd + 10] % len(ref)].T, color=C_REF, lw=0.9, ls="-.")
    axz.plot(*p[sl].T, color=C_OUR, lw=1.1)
    axz.set_aspect("equal"); axz.set_xticks([]); axz.set_yticks([])
    axz.set_title(f"({k+1}) {nm.split()[-1]}", fontsize=6.5, pad=1.5)
    for s in axz.spines.values(): s.set_visible(True); s.set_linewidth(0.4); s.set_color("#999999")
h = [plt.Line2D([], [], color=C_CEN, ls="--"), plt.Line2D([], [], color=C_OUR), plt.Line2D([], [], color=C_REF, ls="-."), plt.Line2D([], [], color=C_BND)]
fig.legend(h, ["centerline", "this paper", "TUMFTM racing line [8]", "track boundary"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.05), fontsize=6.5)
fig.savefig("fig/fig2_monza.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# Gambar 3
fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.4))
titles = [f"(a) No bounds\nobjective {fk(R['E1']['unc']['obj'],1)}, off-track points: {R['E1']['unc']['viol']}",
          f"(b) Naive clamping\nobjective {fk(R['E1']['clamp']['obj'],1)}",
          f"(c) ADMM with one LU factorization\nobjective {fk(R['E1']['admm']['obj'])}"]
for ax, key, t in zip(axs, ["a_unc", "a_clamp", "a_admm"], titles):
    q = c + e1[key][:, None] * nv
    track(ax, 0.5)
    ax.plot(*np.vstack([q, q[:1]]).T, color=C_BAD if key != "a_admm" else C_OUR, lw=0.9)
    ax.set_title(t, fontsize=7.5)
fig.tight_layout(pad=0.3); fig.savefig("fig/fig3_batas.png"); plt.close(fig)

# Gambar 4
fig, axs = plt.subplots(2, 1, figsize=(COL, 3.4), sharex=True)
sc = arclength(c)[1]; sp_ = arclength(p)[1]; sr = arclength(ref)[1]
axs[0].plot(sc, np.abs(e2["k_c"]), color=C_CEN, lw=0.7, label="centerline")
axs[0].plot(sr, np.abs(e2["k_r"]), color=C_REF, lw=0.7, ls="-.", label="TUMFTM [8]")
axs[0].plot(sp_, np.abs(e2["k_p"]), color=C_OUR, lw=0.9, label="this paper")
axs[0].set_ylabel(r"$|\kappa|$ (1/m)"); axs[0].legend(frameon=False, loc="upper center", ncol=3)
axs[0].set_ylim(0, 0.115)
axs[1].plot(e2["s_c"], e2["v_c"] * 3.6, color=C_CEN, lw=0.7, label=f"centerline ({fk(R['E2']['T_center'])} s)")
axs[1].plot(e2["s_p"], e2["v_p"] * 3.6, color=C_OUR, lw=0.9, label=f"this paper ({fk(R['E2']['T_ours'])} s)")
axs[1].set_ylabel("speed (km/h)"); axs[1].set_xlabel("distance (m)"); axs[1].legend(frameon=False, loc="lower right")
koma(axs[0]); koma(axs[1]); fig.tight_layout(pad=0.3); fig.savefig("fig/fig4_profil.png"); plt.close(fig)

# Gambar 5
conv = json.load(open("admm_conv.json"))
fig, ax = plt.subplots(figsize=(COL, 2.0))
for rho, st in zip(conv, ["-", "--", "-.", ":"]):
    a = np.array(conv[rho]); ax.semilogy(a[:, 0], np.maximum(a[:, 1], 1e-10), st, color="k", lw=0.8, label=rf"$\rho={rho}$")
koma(ax); ax.set_xlabel("ADMM iteration"); ax.set_ylabel(r"$f(\mathbf{z}_k)-f^\star$"); ax.legend(frameon=False, ncol=2); ax.set_xlim(0, 20000)
fig.tight_layout(pad=0.3); fig.savefig("fig/fig5_admm.png"); plt.close(fig)

# Gambar 6
num = R["E4"]; nn = [d["n"] for d in num]
fig, ax = plt.subplots(figsize=(COL, 2.2))
for key, lab, st in [("qr", "dense QR", "s-"), ("lu", "dense LU", "o-"), ("chol", "dense Cholesky", "^-"), ("splu", "sparse LU", "d-"), ("splu_solve_only", "sparse LU (substitution only)", "x--")]:
    ax.loglog(nn, [d[key] for d in num], st, ms=3, lw=0.8, color="k" if key != "splu" else C_OUR, label=lab)
ax.set_xticks(nn); ax.set_xticks([], minor=True); ax.set_xticklabels([str(x) for x in nn]); ax.set_xlabel("number of points $n$"); ax.set_ylabel("time (s)"); ax.set_ylim(5e-6, 5e4); ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
fig.tight_layout(pad=0.3); fig.savefig("fig/fig6_waktu.png"); plt.close(fig)

# Gambar 7
mg = R["E5"]
fig, ax = plt.subplots(figsize=(COL, 1.8))
ax.plot([d["margin"] for d in mg], [d["T"] for d in mg], "o-", color=C_OUR, ms=3)
ax.axhline(R["E2"]["T_center"], color=C_CEN, ls="--", lw=0.8); ax.text(0.5, R["E2"]["T_center"] - 1.2, "centerline", color=C_CEN, fontsize=7)
ax.set_xlabel("margin from track boundary, $m$ (m)"); ax.set_ylabel("lap time (s)")
koma(ax); fig.tight_layout(pad=0.3); fig.savefig("fig/fig7_margin.png"); plt.close(fig)
print("ok")
