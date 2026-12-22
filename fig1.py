"""Membuat Figure 1 saja (konsep pergeseran titik, Curva Parabolica, Monza)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from raceline import *

os.makedirs("fig", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8, "legend.fontsize": 7, "savefig.dpi": 300, "mathtext.fontset": "stix"})
COL = 3.37
C_CEN, C_OUR, C_REF, C_BND = "#8a8a8a", "#c0392b", "#1f5fa8", "#333333"

c, wr, wl, ref = load_track("Monza")         
nv = normals(c)                               
left, right = boundaries(c, wr, wl)           
print("Menghitung garis balap Monza...")
p, _ = optimize_line(c, wr, wl, 1.0, n_outer=6)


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

print("Selesai: fig/fig1_konsep.png")
