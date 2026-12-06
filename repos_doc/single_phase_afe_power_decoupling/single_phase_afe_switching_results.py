"""Figures and numbers of the switching model single_phase_afe for the note single_phase_afe_power_decoupling rev. 01.

The data are five runs of the Simulink model (modelization-and-control, foundations_of_power_electronics/
single_phase_afe_with_active_power_decoupling, dev 3bec8f9, MATLAB R2026b, 1.25 s) made with sim/doc_run.m.
The buffer halves are both 7.2 mF (design value) in every run:

    sym             no disturbance, balancing variant 1 (MATLAB Function np_balancing_ctrl, default)
    sym_v1_dist     u1 - u2 = 100 V at t = 0 and 1 kOhm across the lower half, variant 1
    sym_v0_dist     same disturbance, variant 0 (dclink_balancing: PI on (u1 - u2)*sign(lpf(i)), tau_i = 20 ms)
    sym_v0_tau_ts   same disturbance, variant 0 with tau_i = ts (the filter is one sample of delay)
    sym_open        same disturbance, variant 0 with kp = ki = 0 (no balancing at all)

Each run is saved by doc_run.m as res_<case>.mat (-v7, about 13 MB, not tracked in git). Run from this folder:

    python3 single_phase_afe_switching_results.py [folder with the res_*.mat files, default sim_data]

Output: figures/single_phase_afe_sw_*.pdf (vector, signals reduced to the minimum and maximum of short bins)
and figures/single_phase_afe_switching_results.txt (the numbers quoted in the note).
Python 3 with numpy, scipy, matplotlib.
"""
import os
import sys

import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'sim_data')
FIG = os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)

F_GRID = 50.0
UDC_NOM = 1239.4            # [V] base of the DC-link and buffer voltages (param.afe.hw.udc_nom)
IB_BASE = 750.0             # [A] base of the buffer current (param.afe.buffer.ibez)
T_APD = 0.5                 # [s] the ripple loop is enabled at this time (param.afe.ctrl.apd.t_enable)

# line colors: neutral ink for the first series, then the validated categorical slots 1-3 (blue, orange, aqua);
# every series also has its own line style, so the figures stay readable in gray-scale print
INK = '#191919'
C1, C2, C3 = '#257de0', '#f47230', '#00b894'
GRID = '#d9d9d9'
plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.linewidth': 0.6, 'axes.edgecolor': '#666666', 'xtick.color': '#444444', 'ytick.color': '#444444',
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'legend.frameon': False,
    'lines.linewidth': 0.8, 'figure.dpi': 110, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'pdf.fonttype': 42,
})
W_FULL = 6.3                # [in] text width of the note (16 cm)

OUT = []


def say(s=''):
    print(s)
    OUT.append(s)


def load(case):
    r = sio.loadmat(os.path.join(DATA, 'res_%s.mat' % case), squeeze_me=True, struct_as_record=False)
    d = {k: r[k] for k in ('t', 'udc', 'ub', 'ib', 'iph', 'ts', 'm_buf', 'i_ac_ref', 'i_dc_ref', 'i_ref', 'udc_pu',
                           'id_ref')}
    d['ig'] = np.atleast_2d(r['ig'])
    d['ug'] = np.atleast_2d(r['ug'])
    lg = r['log']
    d['tu'] = np.ravel(lg.u1_buffer.t)
    d['u1'] = np.ravel(lg.u1_buffer.x)
    d['u2'] = np.ravel(lg.u2_buffer.x)
    m12 = np.array(lg.m12_balancing.x)
    if m12.shape[0] == 2 and m12.shape[1] != 2:
        m12 = m12.T
    d['tm'] = np.ravel(lg.m12_balancing.t)
    d['m'] = m12[:, 0]
    d['c'] = m12[:, 1]
    for name in ('ripple_d', 'ripple_q', 'ripple_ud', 'ripple_uq'):
        e = getattr(lg, name)
        d[name] = np.ravel(e.x)
        d['t_' + name] = np.ravel(e.t)
    return d


def window(t, t0, t1):
    return (t >= t0) & (t < t1)


def harmonic(t, x, f):
    """Complex amplitude of the component at f over a whole number of periods (x sampled uniformly)."""
    return 2.0*np.mean(x*np.exp(-2j*np.pi*f*t))


def thd(t, x, f1, n_max=50):
    a1 = abs(harmonic(t, x, f1))
    h = np.array([abs(harmonic(t, x, k*f1)) for k in range(2, n_max + 1)])
    return np.sqrt(np.sum(h**2))/a1, a1, h


def minmax(t, x, nbins=3000):
    """Keep the minimum and the maximum of each bin: the envelope of a switching signal survives the reduction."""
    n = len(t)
    if n <= 2*nbins:
        return t, x
    edges = np.linspace(0, n, nbins + 1).astype(int)
    tt, xx = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = x[a:b]
        i0, i1 = np.argmin(seg), np.argmax(seg)
        for i in sorted((i0, i1)):
            tt.append(t[a + i])
            xx.append(seg[i])
    return np.array(tt), np.array(xx)


def ripple_amplitude(t, x, f, t_step):
    """Amplitude of the component at f over consecutive windows of one period of f... t_step long."""
    t0, ta, amp = t[0], [], []
    while t0 + t_step <= t[-1] + 1e-12:
        s = window(t, t0, t0 + t_step)
        ta.append(t0 + t_step/2)
        amp.append(abs(harmonic(t[s], x[s], f)))
        t0 += t_step
    return np.array(ta), np.array(amp)


def panel_label(ax, s):
    ax.text(0.005, 0.97, s, transform=ax.transAxes, va='top', ha='left', fontsize=8, fontweight='bold',
            bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85))


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'))
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
# 1. nominal run (sym): numbers before and after the ripple loop is enabled
# ---------------------------------------------------------------------------------------------------------------
S = load('sym')
t = S['t']
u_ab = S['ug'][:, 0] - S['ug'][:, 1]
i_grid = -S['ig'][:, 0]                          # current into the grid (ig is positive from the grid into the AFE)
ub = S['ub']

say('single_phase_afe, switching model (dev 3bec8f9), runs of sim/doc_run.m, buffer halves 7.2 mF + 7.2 mF')
say()
say('1. start-up of the run sym (DC link from 0 V, buffer halves precharged to 750 V each)')
k = np.argmax(S['udc']); say('   DC link: maximum %.0f V at %.1f ms' % (S['udc'][k], t[k]*1e3))
k = np.argmax(ub); say('   buffer: maximum %.0f V at %.1f ms' % (ub[k], t[k]*1e3))
k = np.argmax(np.abs(S['ib'])); say('   buffer current: largest %.0f A at %.2f ms' % (S['ib'][k], t[k]*1e3))
s = window(t, 0, 0.1)
k = np.argmax(np.abs(S['ig'][s, 0])); say('   grid current phase a: largest %.0f A at %.1f ms' % (S['ig'][s, 0][k], t[s][k]*1e3))
k = np.argmax(np.abs(S['iph'][s])); say('   bridge current: largest %.0f A at %.1f ms' % (S['iph'][s][k], t[s][k]*1e3))
for tq in (0.2, 0.3, 0.4, 0.5):
    s = window(t, tq - 0.01, tq)
    say('   buffer mean over the 10 ms before %.1f s: %.0f V' % (tq, np.mean(ub[s])))

say()
say('2. steady state of the run sym: 5 grid periods before (0.40-0.50 s) and after (1.15-1.25 s) the ripple loop')
rows = []
for name, (t0, t1) in (('before', (0.40, 0.50)), ('after', (1.15, 1.25))):
    s = window(t, t0, t1)
    tt = t[s]
    r = {}
    r['udc_mean'] = np.mean(S['udc'][s])
    r['udc_pp'] = np.ptp(S['udc'][s])
    r['udc_100'] = abs(harmonic(tt, S['udc'][s], 2*F_GRID))
    r['ub_mean'] = np.mean(ub[s])
    r['ub_pp'] = np.ptp(ub[s])
    r['ub_100'] = abs(harmonic(tt, ub[s], 2*F_GRID))
    r['ib_100'] = abs(harmonic(tt, S['ib'][s], 2*F_GRID))
    r['ib_rms'] = np.sqrt(np.mean(S['ib'][s]**2))
    r['ib_pk'] = np.max(np.abs(S['ib'][s]))
    th, a1, h = thd(tt, i_grid[s], F_GRID)
    r['ig_rms'] = np.sqrt(np.mean(i_grid[s]**2))
    r['ig_1'] = a1
    r['ig_thd'] = th*100
    r['ig_h3'] = h[1]/a1*100
    r['ig_h'] = h/a1*100                          # harmonics 2..50 in % of the fundamental
    U1 = harmonic(tt, u_ab[s], F_GRID)
    I1 = harmonic(tt, i_grid[s], F_GRID)
    r['p_grid'] = np.mean(u_ab[s]*i_grid[s])
    r['cos_phi'] = np.cos(np.angle(I1/U1))
    sm = window(S['ts'], t0, t1)
    r['m_buf'] = np.mean(S['m_buf'][sm])
    rows.append((name, r))
    say('   %-6s udc mean %.1f V, pk-pk %.1f V, 100 Hz amplitude %.1f V (%.2f %% of udc_nom)' % (
        name, r['udc_mean'], r['udc_pp'], r['udc_100'], r['udc_100']/UDC_NOM*100))
    say('          buffer mean %.1f V, pk-pk %.1f V, 100 Hz amplitude %.1f V; buffer current 100 Hz %.1f A, '
        'rms %.1f A, peak %.1f A' % (r['ub_mean'], r['ub_pp'], r['ub_100'], r['ib_100'], r['ib_rms'], r['ib_pk']))
    say('          current into the grid: rms %.1f A, fundamental %.1f A, THD %.2f %%, 3rd harmonic %.2f %%; '
        'P %.1f kW, cos phi %.3f; buffer modulation m %.3f' % (r['ig_rms'], r['ig_1'], r['ig_thd'], r['ig_h3'],
                                                             r['p_grid']/1e3, r['cos_phi'], r['m_buf']))
STEADY = dict(rows)

say('   harmonics of the current into the grid, %% of the fundamental (2nd to 9th): before %s; after %s' % (
    ', '.join('%.2f' % x for x in STEADY['before']['ig_h'][:8]), ', '.join('%.2f' % x for x in STEADY['after']['ig_h'][:8])))

# 100 Hz amplitude of udc period by period (window 10 ms = one period of the ripple... of 50 Hz: 1/f_grid = 20 ms)
ta, a_udc = ripple_amplitude(t, S['udc'], 2*F_GRID, 1/F_GRID)
_, a_ub = ripple_amplitude(t, ub, 2*F_GRID, 1/F_GRID)
for frac in (0.5, 0.9):
    a0 = np.mean(a_udc[(ta > 0.40) & (ta < T_APD)])
    a_end = np.mean(a_udc[ta > 1.15])
    target = a0 - frac*(a0 - a_end)
    after = (ta > T_APD) & (a_udc <= target)
    if np.any(after):
        say('   %.0f %% of the 100 Hz ripple of udc removed %.0f ms after the enable' % (frac*100, (ta[after][0] - T_APD)*1e3))
say('   100 Hz amplitude of udc over the last 20 ms: %.2f V' % a_udc[-1])

# ---------------------------------------------------------------------------------------------------------------
# 2. figures of the nominal run
# ---------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(W_FULL, 6.4), sharex=True)
tt, x = minmax(t, S['udc']); ax[0].plot(tt, x, color=INK, lw=0.5)
ax[0].axhline(UDC_NOM, color='#888888', lw=0.6, ls='--')
ax[0].set_ylabel('$u_\\mathrm{dc}$ [V]')
tt, x = minmax(t, ub); ax[1].plot(tt, x, color=INK, lw=0.5)
ax[1].axhline(1500, color='#888888', lw=0.6, ls='--')
ax[1].set_ylabel('$u_1 + u_2$ [V]')
tt, x = minmax(t, S['ib']); ax[2].plot(tt, x, color=INK, lw=0.4)
ax[2].set_ylabel('$i_\\mathrm{b}$ [A]')
tt, x = minmax(t, i_grid); ax[3].plot(tt, x, color=INK, lw=0.4)
ax[3].set_ylabel('$-i_a$ [A]')
ax[3].set_xlabel('t [s]')
ax[0].set_ylim(0, 1900)
ax[1].set_ylim(1150, 1950)
for a, lab in zip(ax, ('(a)', '(b)', '(c)', '(d)')):
    a.axvline(T_APD, color=C1, lw=0.8, ls='-.')
    panel_label(a, lab)
ax[0].text(T_APD + 0.01, 300, 'ripple loop on', color=INK, fontsize=7.5)
ax[0].set_xlim(0, 1.25)
fig.align_ylabels(ax)
fig.tight_layout(h_pad=0.4)
savefig(fig, 'single_phase_afe_sw_overview')

fig, ax = plt.subplots(4, 2, figsize=(W_FULL, 6.0), sharex='col', sharey='row')
for col, (t0, title) in enumerate(((0.46, 'before: 0.46 to 0.50 s'), (1.21, 'after: 1.21 to 1.25 s'))):
    s = window(t, t0, t0 + 0.04)
    tz = (t[s] - t0)*1e3
    ax[0, col].plot(tz, S['udc'][s], color=INK, lw=0.6)
    ax[1, col].plot(tz, ub[s], color=INK, lw=0.6)
    ax[2, col].plot(tz, S['ib'][s], color=INK, lw=0.5)
    ax[3, col].plot(tz, i_grid[s], color=INK, lw=0.5)
    ax[0, col].set_title(title, fontsize=8)
    ax[3, col].set_xlabel('t [ms]')
ax[0, 0].set_ylabel('$u_\\mathrm{dc}$ [V]')
ax[1, 0].set_ylabel('$u_1 + u_2$ [V]')
ax[2, 0].set_ylabel('$i_\\mathrm{b}$ [A]')
ax[3, 0].set_ylabel('$-i_a$ [A]')
for i, lab in enumerate(('(a)', '(b)', '(c)', '(d)')):
    panel_label(ax[i, 0], lab)
ax[0, 0].set_xlim(0, 40)
fig.align_ylabels(ax[:, 0])
fig.tight_layout(h_pad=0.4, w_pad=0.6)
savefig(fig, 'single_phase_afe_sw_zoom')

fig, ax = plt.subplots(3, 1, figsize=(W_FULL, 4.8), sharex=True)
ax[0].plot(ta, a_udc, color=INK, lw=0.9, marker='o', ms=2.2, label='$u_\\mathrm{dc}$')
ax[0].plot(ta, a_ub, color=C1, lw=0.9, ls='--', marker='s', ms=2.2, label='$u_1 + u_2$')
ax[0].set_ylabel('100 Hz amplitude [V]')
ax[0].legend(loc='upper right', ncol=2)
td = S['t_ripple_d']
ax[1].plot(td, S['ripple_d'], color=INK, lw=0.6, label='$d$')
ax[1].plot(td, S['ripple_q'], color=C1, lw=0.6, ls='--', label='$q$')
ax[1].set_ylabel('detected ripple [pu]')
ax[1].legend(loc='upper right', ncol=2)
tu_ = S['t_ripple_ud']
ax[2].plot(tu_, S['ripple_ud']*IB_BASE, color=INK, lw=0.8, label='$u_d$')
ax[2].plot(tu_, S['ripple_uq']*IB_BASE, color=C1, lw=0.8, ls='--', label='$u_q$')
ax[2].plot(tu_, np.hypot(S['ripple_ud'], S['ripple_uq'])*IB_BASE, color=C2, lw=0.8, ls=':', label='$|u|$')
ax[2].set_ylabel('PI output [A]')
ax[2].set_xlabel('t [s]')
ax[2].legend(loc='lower left', ncol=3)
for a, lab in zip(ax, ('(a)', '(b)', '(c)')):
    a.axvline(T_APD, color='#888888', lw=0.6, ls='-.')
    panel_label(a, lab)
ax[0].set_xlim(0.4, 1.25)
s = window(td, 0.4, 1.25)
ax[1].set_ylim(1.15*np.min([S['ripple_d'][s].min(), S['ripple_q'][s].min()]),
               1.15*np.max([S['ripple_d'][s].max(), S['ripple_q'][s].max()]))
fig.align_ylabels(ax)
fig.tight_layout(h_pad=0.4)
savefig(fig, 'single_phase_afe_sw_ripple_loop')
s = window(tu_, 1.2, 1.25)
say('   PI output of the ripple loop over 1.20-1.25 s: u_d %.1f A, u_q %.1f A, |u| %.1f A' % (
    np.mean(S['ripple_ud'][s])*IB_BASE, np.mean(S['ripple_uq'][s])*IB_BASE,
    np.mean(np.hypot(S['ripple_ud'][s], S['ripple_uq'][s]))*IB_BASE))

# grid current harmonics before and after (bars, 2nd to 15th); the 2 px white edge separates adjacent bars and the
# hatch keeps the two series apart in gray-scale print
fig, ax = plt.subplots(1, 1, figsize=(W_FULL, 2.3))
hn = np.arange(2, 16)
wb = 0.38
hb = STEADY['before']['ig_h'][:len(hn)]
ha = STEADY['after']['ig_h'][:len(hn)]
ax.bar(hn - wb/2, hb, wb, color=INK, edgecolor='white', linewidth=0.8,
       label='before, 0.40 to 0.50 s: THD %.1f %%' % STEADY['before']['ig_thd'])
ax.bar(hn + wb/2, ha, wb, color=C1, edgecolor='white', linewidth=0.8, hatch='////',
       label='after, 1.15 to 1.25 s: THD %.1f %%' % STEADY['after']['ig_thd'])
ax.annotate('%.1f %%' % hb[1], xy=(3 - wb/2, hb[1]), xytext=(0, 2), textcoords='offset points', ha='center',
            va='bottom', fontsize=7, color=INK)
ax.annotate('%.1f %%' % ha[1], xy=(3 + wb, ha[1]), xytext=(2, 0), textcoords='offset points', ha='left',
            va='center', fontsize=7, color=INK)
ax.set_axisbelow(True)
ax.set_xticks(hn)
ax.set_xlim(1.4, 15.6)
ax.set_ylim(0, 1.18*max(hb.max(), ha.max()))
ax.grid(axis='x', visible=False)
ax.set_xlabel('harmonic order')
ax.set_ylabel('[% of the fundamental]')
ax.legend(loc='upper right')
fig.tight_layout()
savefig(fig, 'single_phase_afe_sw_harmonics')

# ---------------------------------------------------------------------------------------------------------------
# 3. neutral-point balancing: the four disturbed runs
# ---------------------------------------------------------------------------------------------------------------
say()
say('3. neutral point: u1 - u2 = 100 V at t = 0 and 1 kOhm across the lower half (mean over 10 ms windows)')
CASES = (('sym_open', 'no balancing', INK, ':'),
         ('sym_v0_dist', 'variant 0, $\\tau_i$ = 20 ms', C2, '--'),
         ('sym_v0_tau_ts', 'variant 0, $\\tau_i = t_\\mathrm{s}$', C3, '-.'),
         ('sym_v1_dist', 'variant 1 (default)', C1, '-'))
NP = {}
for case, label, color, ls in CASES:
    d = load(case)
    du = d['u1'] - d['u2']
    NP[case] = (d['tu'], du, d)
    vals = []
    for tq in (0.1, 0.3, 0.5, 0.6, 0.8, 1.0, 1.25):
        s = window(d['tu'], tq - 0.01, tq)
        vals.append(np.mean(du[s]))
    say('   %-14s ' % case + ', '.join('%.2f s: %.1f V' % (tq, v) for tq, v in zip((0.1, 0.3, 0.5, 0.6, 0.8, 1.0, 1.25), vals)))

# balance of the neutral point: C_half*d(u1 - u2)/dt = (current of the bleeders) + mean(2*c*sign(m)*i)
C_HALF = 7.2e-3
say('   average current that the bridge pushes against the drift, mean(2 c sign(m) i) over 1.20-1.22 s:')
for case, label, color, ls in CASES:
    tu, du, d = NP[case]
    tm = d['tm']
    idx = np.clip(np.searchsorted(tm, d['t'], side='right') - 1, 0, len(tm) - 1)
    i_bal = 2*d['c'][idx]*np.sign(d['m'][idx])*d['ib']
    s = window(d['t'], 1.20, 1.22)
    su = window(tu, 1.20, 1.22)
    slope = np.polyfit(tu[su], du[su], 1)[0]
    i_res = np.mean(d['u2'][su]/(1/(1/1e3 + 1/1e4)) - d['u1'][su]/1e4)
    say('   %-14s %+.2f A; resistors (1 kOhm || 10 kOhm below, 10 kOhm above) %+.2f A; '
        'C_half d(u1 - u2)/dt = %+.2f A' % (case, np.mean(i_bal[s]), i_res, C_HALF*slope))

# phase of the offset c of variant 0 against the buffer current (fundamental at 100 Hz)
say('   variant 0: the offset c is -kp (u1 - u2) sign(i_f) plus a small integral part; phase of -c against i_b:')
for case in ('sym_v0_dist', 'sym_v0_tau_ts'):
    tu, du, d = NP[case]
    s = window(d['t'], 1.05, 1.25)
    I = harmonic(d['t'][s], d['ib'][s], 2*F_GRID)
    sc = window(d['tm'], 1.05, 1.25)
    Cc = harmonic(d['tm'][sc], d['c'][sc], 2*F_GRID)
    say('   %-14s -c lags i_b by %.1f deg' % (case, -np.degrees(np.angle(-Cc/I))))
say('   a first-order filter with tau = 20 ms lags 100 Hz by %.1f deg; one sample at ts = 100 us adds 3.6 deg'
    % np.degrees(np.arctan(2*np.pi*100*0.02)))

fig, ax = plt.subplots(1, 1, figsize=(W_FULL, 3.0))
ends = []
for case, label, color, ls in CASES:
    tu, du, d = NP[case]
    tt, x = minmax(tu, du, 2500)
    ax.plot(tt, x, color=color, lw=1.0, ls=ls, label=label)
    ends.append([np.mean(du[tu > tu[-1] - 0.01]), label])
# direct labels at the right end, pushed apart where the end values are closer than 16 V
ends.sort(key=lambda e: e[0])
for k in range(1, len(ends)):
    ends[k][0] = max(ends[k][0], ends[k - 1][0] + 16)
for y, label in ends:
    ax.annotate(label, xy=(1.25, y), xytext=(4, 0), textcoords='offset points', va='center', fontsize=7,
                color=INK, annotation_clip=False)
ax.axvline(T_APD, color='#888888', lw=0.6, ls='-.')
ax.text(T_APD + 0.01, 222, 'ripple loop on', fontsize=7.5)
ax.axhline(0, color='#888888', lw=0.5)
ax.set_xlim(0, 1.25)
ax.set_ylim(-20, 250)
ax.set_xlabel('t [s]')
ax.set_ylabel('$u_1 - u_2$ [V]')
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=4, borderaxespad=0.0, handlelength=2.6)
fig.tight_layout()
savefig(fig, 'single_phase_afe_sw_np_balancing')

fig, ax = plt.subplots(1, 1, figsize=(W_FULL, 2.4))
t0 = 1.20
for case, label, color, ls, lw in (('sym_v0_dist', '$-c$, variant 0, $\\tau_i$ = 20 ms', C2, '--', 1.0),
                                    ('sym_v0_tau_ts', '$-c$, variant 0, $\\tau_i = t_\\mathrm{s}$', C3, '-.', 1.0)):
    tu, du, d = NP[case]
    s = window(d['tm'], t0, t0 + 0.02)
    cc = -d['c'][s]
    ax.step((d['tm'][s] - t0)*1e3, cc/np.max(np.abs(cc)), where='post', color=color, lw=lw, ls=ls, label=label)
tu, du, d = NP['sym_v0_dist']
s = window(d['t'], t0, t0 + 0.02)
ib = d['ib'][s]
ax.plot((d['t'][s] - t0)*1e3, ib/np.max(np.abs(ib)), color=INK, lw=0.8, label='buffer current $i_\\mathrm{b}$')
ax.axhline(0, color='#888888', lw=0.5)
ax.set_xlim(0, 20)
ax.set_ylim(-1.25, 1.55)
ax.set_xlabel('t - 1.20 s [ms]')
ax.set_ylabel('divided by the peak')
ax.legend(loc='upper center', ncol=3)
fig.tight_layout()
savefig(fig, 'single_phase_afe_sw_np_phase')

with open(os.path.join(FIG, 'single_phase_afe_switching_results.txt'), 'w') as f:
    f.write('\n'.join(OUT) + '\n')
print('figures and numbers written to', FIG)
