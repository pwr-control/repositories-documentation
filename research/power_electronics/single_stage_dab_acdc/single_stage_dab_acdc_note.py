#!/usr/bin/env python3
"""
single_stage_dab_acdc_note.py - figures and numbers of single_stage_dab_acdc.tex that are not in the model folder.

The note reviews D. Sha, D. Zhang, J. Zhang, "A Single-Stage Dual-Active-Bridge AC-DC Converter Employing Mode
Transition Based on Real-Time Calculation", IEEE TPEL 36(9), 2021, with the model single_stage_dab_acdc of
pwr-control/modelization-and-control (foundations_of_power_electronics/theory_analysis_dab/single_stage_dab_acdc).
Most figures and numbers come from the scripts of that folder (claude_analysis/ssdab_runs.py, ssdab_figures.py;
copies in figures/). This script adds:
  figures/waveforms_lossless.pdf  one switching period in mode 1 and in mode 2 (lossless, Table I of the paper)
  figures/edge_current.pdf        current of the primary at its edges against the grid angle (twin of the model,
                                  1 kW), with the margin (7) of the paper and the dead-time condition of the note
and prints the numbers of the note to single_stage_dab_acdc_note_output.txt.

The twin is imported from the model folder: by default ../../../../modelization-and-control/... (the two
repositories side by side), or the folder given as first argument. Needs numpy, matplotlib, numba.
Run time about one minute.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, "..", "..", "..", "..", "modelization-and-control", "foundations_of_power_electronics",
    "theory_analysis_dab", "single_stage_dab_acdc")
sys.path.insert(0, os.path.join(os.path.abspath(MODEL), "claude_analysis"))
import ssdab_twin as T                                                    # noqa: E402

FIG = os.path.join(HERE, "figures")
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.2, "axes.titlesize": 9,
    "axes.titlecolor": INK, "text.color": INK, "figure.dpi": 100, "savefig.dpi": 160})
LOG = []


def say(s=""):
    print(s)
    LOG.append(s)


p = T.default_param()
d = T.derived(p)
Lk, n, fs, td, Vdc, V1 = p["Lk"], p["n"], p["fs"], p["t_dead"], p["vdc_ref"], d["V1"]
Z, nV = d["Z"], p["n"]*p["vdc_ref"]


# ------------------------------------------------------------------------------------------- 1. margins
say("1. ZVS margin of the primary: (7) of the paper and the dead-time condition")
say(f"   t_dead^2/(4 Lk) = {td**2/(4*Lk)*1e9:.3f} nF: (7) with this Ceq_ac is the dead-time condition of mode 2")
for deg in (45.0, 55.0, 90.0):
    va = V1*np.sin(np.radians(deg))
    ip7 = va*np.sqrt(1.0e-9/Lk)
    ip7b = va*np.sqrt(4.1e-9/Lk)
    m1 = (va/2 + nV)*td/Lk
    m2 = va/2*td/Lk
    say(f"   {deg:4.0f} deg, |vac| {va:5.1f} V: (7) 1.0 nF {ip7:.2f} A, 4.1 nF {ip7b:.2f} A; dead time: mode 2 "
        f"{m2:.2f} A, mode 1 {m1:.2f} A = {m1/va:.4f} |vac|")
say(f"   2 Qoss/t_dead of the primary (2 x 200 pF linear): charge {2*200e-12*V1:.2e} C at the peak, edge in "
    f"{2*200e-12*V1*np.sin(np.radians(55))/2.5*1e9:.0f} ns with 2.5 A at 55 deg")


# ------------------------------------------------------------------------------------------- 2. lossless waveforms
def wave(x, y, vac, N=4000):
    """One switching period (t in units of Ts), lossless, Lm left out (as Table I of the paper)."""
    t = (np.arange(N) + 0.5)/N
    vab = np.where(t < 0.5, vac/2, -vac/2)
    win = lambda a, width: (((t - a) % 1.0) < width).astype(float)
    vs = nV*(win(0.5 - y, x + y) - win(1.0 - y, x + y))
    i = np.cumsum((vab - vs)/Lk)/(N*fs)
    i -= i.mean()
    return t, vab, vs, i


A1k = 0.0812                                  # A of the twin at 1 kW (steady state)
fig, ax = plt.subplots(2, 2, figsize=(7.6, 4.6), sharex=True, gridspec_kw=dict(hspace=0.15, wspace=0.25))
say("\n2. Lossless switching periods at 1 kW (A = 0.0812, margin of the paper, Ceq_ac 1.0 nF)")
for j, deg in enumerate((50.0, 30.0)):
    s = np.sin(np.radians(deg))
    va = V1*s
    x, y, md = T.modulation(A1k, s, va, Vdc, Z, Lk, n, 1.0e-9, 10.0, 0.0, td)
    t, vab, vs, i = wave(x, y, va)
    tt = t*10.0                               # us
    ax[0, j].plot(tt, vab, color=S1, label="$v_{ab}$")
    ax[0, j].plot(tt, vs, color=S2, label="$n\\,v_{cd}$")
    ax[1, j].plot(tt, i, color=S1, label="$i_{Lk}$ (lossless)")
    i0 = np.interp(0.0, t, i, period=1.0)
    ax[1, j].plot([0], [i0], "o", color=INK, ms=4)
    ax[1, j].annotate(f"$i_0$ = {i0:.1f} A", (0, i0), xytext=(6, -12), textcoords="offset points", color=INK)
    ax[0, j].set_title(f"{deg:.0f} deg, mode {md}: x = {x:.3f}, y = {y:.3f}", loc="left")
    ax[1, j].set_xlabel("time [$\\mu$s]")
    say(f"   {deg:4.0f} deg: mode {md}, x {x:.4f}, y {y:.4f}, positive secondary pulse from {(0.5 - y)*10:.2f} to "
        f"{(0.5 + x)*10:.2f} us, i0 = {i0:.2f} A (target -Ip of (7) = {-va*np.sqrt(1e-9/Lk):.2f} A)")
ax[0, 0].set_ylabel("voltage [V]")
ax[1, 0].set_ylabel("current [A]")
ax[0, 1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
ax[1, 1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.savefig(os.path.join(FIG, "waveforms_lossless.pdf"), bbox_inches="tight")
plt.close(fig)


# ------------------------------------------------------------------------------------------- 3. edge currents
def edge_currents(r, t0=0.08, t1=0.1):
    """Current of the primary just before each of its edges, signed so that positive helps ZVS, against the
    grid angle; the mode of the control period and the dead-time condition of that mode."""
    L, C = r["log"], r["clog"]
    t = L["t"]
    tc, Ts = r["p"]["tc"], 1.0/r["p"]["fs"]
    out = []
    k0, k1 = int(np.ceil(t0/Ts*2)), int(np.floor(t1/Ts*2)) - 1
    for k in range(k0, k1):
        te = k*Ts/2                                   # edge of the primary (start or middle of the period)
        j = np.searchsorted(t, te - tc - 1e-12)       # sample one step before the edge
        if j <= 0 or abs(t[j] - (te - tc)) > 1e-12:
            continue
        jn = np.searchsorted(t, te + 0.4e-6)          # vab after the edge (after the dead time)
        sgn = np.sign(L["vab"][jn])
        if sgn == 0 or abs(L["vac"][j]) < 20:
            continue
        ic = -sgn*L["iLk"][j]
        jc = max(np.searchsorted(C["t"], te) - 1, 0)
        md = C["mode"][jc]
        va = abs(L["vac"][j])
        req = (va/2 + (nV if md == 1 else 0.0))*td/Lk
        th = (2*np.pi*50*te) % np.pi
        out.append((np.degrees(min(th, np.pi - th)), ic, va, md, req, 1.0 if th < np.pi/2 else 0.0))
    return np.array(out)


say("\n3. Current of the primary at its edges, twin at 1 kW, 0.08-0.10 s (one grid period, every edge)")
res = {}
for key, kw in (("paper", {}), ("dt", dict(zvs_dt=1.0))):
    r = T.run(t_end=0.1, R_load1=3.6, dec=40, t_fine=(0.08, 0.1), **kw)
    E = edge_currents(r)
    res[key] = E
    below = E[:, 1] < E[:, 4]
    m1 = E[:, 3] == 1
    say(f"   {key:5s}: {len(E)} edges, current below the dead-time condition at {100*below.mean():.1f} % of them "
        f"(mode 1: {100*below[m1].mean():.1f} %, mode 2: {100*below[~m1].mean():.1f} %); below between "
        f"{E[below, 0].min():.1f} and {E[below, 0].max():.1f} deg" if below.any() else f"   {key}: none below")
    for rise, lbl in ((1.0, "after the zero crossing"), (0.0, "before the zero crossing")):
        Er = E[E[:, 5] == rise]
        for deg in (30, 47, 50, 55, 60, 70, 89):
            jj = np.argmin(np.abs(Er[:, 0] - deg))
            say(f"      {lbl}, {Er[jj, 0]:5.1f} deg: mode {Er[jj, 3]:.0f}, current at the edge {Er[jj, 1]:6.2f} A, "
                f"dead-time condition {Er[jj, 4]:5.2f} A, (7) with 1.0 nF {Er[jj, 2]*np.sqrt(1e-9/Lk):5.2f} A")

fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True, gridspec_kw=dict(wspace=0.08))
for j, (key, ttl) in enumerate((("paper", "margin of the paper (model)"), ("dt", "dead-time margin in mode 1"))):
    E = res[key]
    for rise, col, lbl in ((1.0, S1, "at the edge, after the zero crossing"), (0.0, S3, "at the edge, before the zero crossing")):
        Er = E[E[:, 5] == rise]
        ax[j].plot(Er[:, 0], Er[:, 1], ".", ms=2.0, color=col, label=lbl, alpha=0.8, rasterized=True)
    Er = E[E[:, 5] == 0.0]
    o = np.argsort(Er[:, 0])
    ax[j].plot(Er[o, 0], Er[o, 4], "-", color=S2, lw=1.4, label="dead-time condition")
    ax[j].plot(Er[o, 0], Er[o, 2]*np.sqrt(1e-9/Lk), "--", color=INK2, lw=1.0, label="(7) with 1.0 nF")
    ax[j].set_title(f"1 kW, {ttl}", loc="left")
    ax[j].set_xlabel("grid angle from the zero crossing [deg]")
    ax[j].set_xlim(0, 90)
ax[0].set_ylabel("current at the edge [A]\n(positive: towards ZVS)")
h, lb = ax[0].get_legend_handles_labels()
fig.legend(h, lb, loc="upper center", ncol=2, markerscale=3, bbox_to_anchor=(0.5, 1.13))
fig.savefig(os.path.join(FIG, "edge_current.pdf"), bbox_inches="tight")
plt.close(fig)

with open(os.path.join(HERE, "single_stage_dab_acdc_note_output.txt"), "w") as fh:
    fh.write("\n".join(LOG) + "\n")
