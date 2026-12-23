#!/usr/bin/env python3
"""Numbers and figures of the guide fuse_sizing.tex.

    python3 fuse_sizing.py [--library <root of a clone of pwr-control/library>]

It defines the fuses FX of the guide, which do not exist, and the example (six-pulse thyristor rectifier on
690 V); it does the sizing by hand, step by step, and the same short circuit with the block fuse of the
library. The equations of the block are not typed again here: check_fuse.py of the library reads them from
fuse.ssc and solves the circuit. The parameters of the block come from a copy in Python of fuse_fit.m. What
Simscape gave is read from ../matlab: fuse_example_output.txt (printed by fuse_example.m), waveforms.txt and
runs.txt; it is compared with the results of this script and used in the figures and in the tables.

Written files: ../values.tex (the numbers of the text), ../figures/fig_*.pdf, results.txt (the results and the
checks). It needs numpy, scipy and matplotlib; about a minute. By default the library is the clone that holds this
folder, for the copy of the guide in library/documentation, or else the one next to this repository.
"""
import argparse
import importlib.util
import math
import os
import re
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, nnls

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, 'figures')
MAT = os.path.join(ROOT, 'matlab')

# ============================================================================================ 1. the fuses FX
# Invented data, with the shape and the size of those of real square-body fuses aR for 1000 V a.c.
# rated current [A]: pre-arcing I2t, total I2t at 1000 V [A^2*s], power loss at the rated current [W]
FX = {630: (55e3, 340e3, 145), 710: (78e3, 480e3, 155), 800: (110e3, 680e3, 165), 900: (155e3, 960e3, 180),
      1000: (210e3, 1.3e6, 190), 1100: (280e3, 1.75e6, 205), 1250: (400e3, 2.5e6, 225), 1400: (560e3, 3.5e6, 245)}
UN_FX = 1000.0                                                      # rated voltage [V RMS]
IC_FX = 200e3                                                       # breaking capacity [A RMS]
T_AA = 100.0                                                        # the fuse must not melt after a longer time [s]
# time-current curve of FX-1000: melting time [s], current [A RMS]
T = np.array([0.1, 0.3, 1, 2, 3, 5, 7, 10, 20, 40, 70, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6])*1e-3
I1000 = np.array([46, 27, 15.9, 12.3, 10.75, 9.25, 8.5, 7.9, 7.1, 6.5, 6.15, 5.95, 5.3, 4.55, 3.85, 3.15, 2.6, 2.1,
                  1.8, 1.6])*1e3
# working voltage [V RMS], factor of the total I2t, peak arc voltage [V]
VOLT = np.array([500.0, 600, 700, 800, 900, 1000])
K_V = np.array([0.54, 0.62, 0.70, 0.79, 0.89, 1.0])
U_PEAK = np.array([1220.0, 1380, 1540, 1700, 1850, 2000])


def curve_points(In):
    """Points of the time-current curve of FX-In. Between FX-1000 and the others the current changes with the root
    of the pre-arcing I2t for the short times, with the rated current for the long ones."""
    if In == 1000:
        return I1000
    s = np.clip((2 - np.log10(T))/5, 0, 1)                          # 1 up to 1 ms, 0 from 100 s on
    q = I1000*math.sqrt(FX[In][0]/FX[1000][0])**s*(In/1000)**(1 - s)
    return np.array([float('%.3g' % v) for v in q])


def curve(In, t):
    """Current of the time-current curve at the time t, straight between the points on the logarithmic scales."""
    return np.exp(np.interp(np.log(t), np.log(T), np.log(curve_points(In))))


# ============================================================================================== 2. the example
F = 50.0                    # Hz
W0 = 2*math.pi*F
UG = 690.0                  # V    rated voltage of the transformer, line to line
S_TR = 1000e3               # VA   rated power
VCC, ER = 0.06, 0.01        # -    short-circuit voltage, resistive part (load losses 10 kW)
DU, DZ = 0.10, 0.10         # -    tolerance of the voltage, tolerance of vcc (IEC 60076-1, below 10 %)
SK_MIN = 100e6              # VA   smallest short-circuit power of the network upstream
ID = 1000.0                 # A    d.c. current of the rectifier
ID_OV, T_OV = 1500.0, 60.0  # A, s overload, a few times a day
T_AMB, KT = 50.0, 0.85      # degC, -  air around the fuse, derating
I_TSM = 16e3                # A    thyristor, half-wave of 10 ms, hot
V_RRM = 2200.0              # V
RULE = 0.85                 # -    constant arc voltage over the peak arc voltage of the datasheet

I_TR = S_TR/(math.sqrt(3)*UG)
PF = ER/VCC
I2T_SCR = I_TSM**2/2*10e-3
E_MAX, E_MIN = (1 + DU)*UG, (1 - DU)*UG
IK3 = {'nom': I_TR/VCC, 'max': I_TR*(1 + DU)/((1 - DZ)*VCC), 'min': I_TR*(1 - DU)/((1 + DZ)*VCC + S_TR/SK_MIN)}
IK2 = {k: math.sqrt(3)/2*v for k, v in IK3.items()}
K_E = 0.75                  # factor of the total I2t at 759 V, as read on the graph
UP_E = 1630.0               # peak arc voltage at 759 V, as read on the graph


def limit(tc):
    """I2t of the thyristor for a pulse that lasts tc: below 10 ms it goes down with the root of the time."""
    return I2T_SCR*math.sqrt(min(tc/10e-3, 1.0))


# ================================================================================================= 3. by hand
def fault_current(E, Ip, t, th=0.0):
    """Short circuit of an R-L circuit closed th degrees after the zero of the voltage."""
    X, R = math.sqrt(1 - PF**2)*E/Ip, PF*E/Ip
    ph, a = math.atan2(X, R), math.radians(th)
    return math.sqrt(2)*Ip*(np.sin(W0*t + a - ph) - math.sin(a - ph)*np.exp(-R/X*W0*t))


def rms_from_start(E, Ip, t):
    """RMS value of the current from the start of the short circuit to the times t."""
    x = np.linspace(0, t[-1], 20001)
    q = fault_current(E, Ip, x)**2
    return np.sqrt(np.interp(t, x, np.concatenate([[0], np.cumsum((q[1:] + q[:-1])/2*x[1])]))/t)


def by_hand(E, Ip, In, U_arc, th=0.0, dt=1e-6):
    """RMS value from the start of the fault against the curve, then the arc at constant voltage (as by_hand of
    fuse_example.m)."""
    L, R = math.sqrt(1 - PF**2)*E/Ip/W0, PF*E/Ip
    t = np.arange(1, 40001)*dt
    i = fault_current(E, Ip, t, th)
    W = np.cumsum((np.append(0, i[:-1])**2 + i**2)/2*dt)
    k = int(np.argmax(np.sqrt(W/t) >= curve(In, np.maximum(t, T[0]))))
    s, y = np.sign(i[k]), [abs(i[k])]
    while y[-1] > 0:
        n = k + len(y)
        y.append(max(y[-1] + dt/L*(s*math.sqrt(2)*E*math.sin(W0*n*dt + math.radians(th)) - R*y[-1] - U_arc), 0))
    y = np.array(y)
    d = dict(tm=t[k], im=y[0], W_pre=W[k], tc=t[k] + (len(y) - 1)*dt)
    d['W_arc'] = float(np.sum((y[1:]**2 + y[:-1]**2)/2*dt))
    d['W_tot'] = d['W_pre'] + d['W_arc']
    d['E_arc'] = float(U_arc*np.sum((y[1:] + y[:-1])/2*dt))
    d['t'] = np.concatenate([[0], t[:k + 1], t[k] + np.arange(1, len(y))*dt])
    d['i'] = np.concatenate([[0], i[:k + 1], s*y[1:]])
    d['W'] = np.concatenate([[0], np.cumsum((d['i'][1:]**2 + d['i'][:-1]**2)/2*dt)])
    return d


# ============================================================================================== 4. the block
def find_library():
    """Root of the clone of the library: the one that holds this folder, or the one next to this repository."""
    up = os.path.normpath(os.path.join(ROOT, '..', '..', '..'))
    return up if os.path.isdir(os.path.join(up, 'library', 'foundation')) else os.path.join(up, 'library')


def load_check(library):
    path = os.path.join(library, 'library', 'foundation', 'semiconductors', '+fuse', 'check_fuse.py')
    if not os.path.exists(path):
        sys.exit('fuse_sizing.py: %s not found; give the clone of pwr-control/library with --library' % path)
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('check_fuse', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, m.read_ssc(os.path.join(os.path.dirname(path), 'fuse.ssc'))['par']


def fuse_fit(cf, default, In, E, I2t_tot, how='short', Ic=100e3, n=7):
    """The same steps as fuse_fit.m: cells on the curve and on nine short circuits, then the arc voltage."""
    pre, _, P = FX[In]
    I = curve_points(In)
    x = np.arange(0, 0.02, 1e-5)
    ph = math.acos(0.15)
    i = math.sqrt(2)*(np.sin(W0*x - ph) + math.sin(ph)*np.exp(-W0*x*0.15/math.sqrt(1 - 0.15**2)))
    m = int(np.argmax(i[1:] < 0)) + 1
    x, q = x[:m], i[:m]**2
    W = np.concatenate([[0], np.cumsum((q[1:] + q[:-1])/2*1e-5)])
    melt = np.where(x < T[0], pre, np.exp(np.interp(np.log(np.maximum(x, T[0])), np.log(T), np.log(I)))**2*x)
    shorts = []
    for Ip in np.geomspace(0.8*np.interp(math.log(0.01), np.log(T), I), Ic, 9) if how == 'short' else []:
        hit = Ip**2*W[1:] >= melt[1:]
        if hit.any():
            j = int(np.argmax(hit)) + 1
            g = np.full(j + 1, 1e-5)
            g[[0, j]] = 0.5e-5
            shorts.append((x[:j + 1] - x[j], Ip**2*q[:j + 1]*g))
    on = T > 0.0399 if how == 'short' else T > 0
    best = None
    for t1 in np.geomspace(1e-4, 3e-3, 20):
        for tn in np.geomspace(T[-1]/50, T[-1]/2, 16):
            tau = np.geomspace(t1, tn, n)
            H = [(g @ np.exp(np.outer(d, 1/tau)))/tau/In**2 for d, g in shorts]
            A = np.vstack([(I[on, None]/In)**2*(1 - np.exp(-np.outer(T[on], 1/tau)))] + H + [pre/In**2/tau])
            a = nnls(A, np.ones(len(A)))[0]
            err = np.abs(1/np.sqrt(A @ a) - 1).max()
            if best is None or err < best[0]:
                best = (err, a, tau)
    p = dict(default, In=float(In), R=P/In**2, a=best[1], tau=best[2])
    if I2t_tot:
        p['U_arc'] = arc_voltage(cf, p, E, I2t_tot, Ic)
    return p, best[0]


def block_waveforms(cf, p, d, E, Ip, t):
    """State, current, voltage, heating and I2t of the block at the times t, from the exact solution d."""
    Z = E/Ip
    L = math.sqrt(1 - PF**2)*Z/W0
    e = cf.current(math.sqrt(2)*E, 0.0, PF*Z + p['R'], L, 0.0, 0.0)
    g = cf.current(math.sqrt(2)*E, 0.0, PF*Z + p['R_arc'], L, W0*d['tm'], d['im'], p['U_arc'])
    st = (t >= d['tm'])*1 + (t >= d['tc'])*1
    i = np.where(st == 0, e(t), np.where(st == 1, g(np.maximum(t - d['tm'], 0)), 0.0))
    v = np.where(st == 0, p['R']*i, np.where(st == 1, p['U_arc'] + p['R_arc']*i, math.sqrt(2)*E*np.sin(W0*t)))
    x = e.cells(np.minimum(t, d['tm']), p, 0*p['a'])
    w = np.where(st == 0, x.sum(-1), np.nan)
    W = np.where(st == 0, e.square_integral(np.minimum(t, d['tm'])),
                 d['Wpre'] + g.square_integral(np.clip(t - d['tm'], 0, d['tc'] - d['tm'])))
    return np.column_stack([1e3*t, st, 1e-3*i, v, w, 1e-6*W])


def arc_voltage(cf, p, E, I2t_tot, Ic=100e3):
    """Constant arc voltage for which the clearing test of the datasheet gives I2t_tot, as in fuse_fit.m. The
    search is on the worst case of the test, found again until it does not change."""
    U, case = 2*E, None
    while True:
        d = cf.clearing_test(dict(p, U_arc=U), E, Ic)
        if (d['Ip'], d['th']) == case:
            return U
        case = d['Ip'], d['th']
        U = brentq(lambda u: cf.solve(dict(p, U_arc=u), E, *case, 0.012)['Wtot'] - I2t_tot, 1.2*E, 4*E, xtol=0.1)


def dc_short_circuit(p, U_arc, dt=4e-6, T=0.03):
    """Short circuit of the d.c. terminals, largest fault: the three lines are shorted, one fuse in each. Largest
    I2t of a half-wave in a line, the one of a thyristor, with the voltage at the start at 0 to 355 degrees.
    Euler steps; the melting as in the block, the arc at the constant voltage U_arc."""
    th = np.radians(np.arange(0, 360, 5.0))[:, None]
    Z = E_MAX/math.sqrt(3)/IK3['max']
    R, L = Z*PF, Z*math.sqrt(1 - PF**2)/W0
    shift, decay = np.array([0, -2*math.pi/3, 2*math.pi/3]), np.exp(-dt/p['tau'])
    i, W, best, sign = (np.zeros((len(th), 3)) for _ in range(4))
    x, st = np.zeros((len(th), 3, len(p['a']))), np.zeros((len(th), 3), int)            # 0 intact, 1 arc, 2 open
    for m in range(int(T/dt)):
        on = st < 2
        n = on.sum(1, keepdims=True)
        f = np.where(on, math.sqrt(2/3)*E_MAX*np.sin(W0*m*dt + th + shift) - (st == 1)*U_arc*np.sign(i) - R*i, 0)
        j = np.where(on & (n >= 2), i + dt/L*(f - f.sum(1, keepdims=True)/np.maximum(n, 1)), 0)
        out = (st == 1) & (i*j <= 0)                                # the arc goes out when its current is zero
        st[out] = 2
        j[out] = 0
        on = st < 2
        n = on.sum(1, keepdims=True)
        j = np.where(on & (n >= 2), j - j.sum(1, keepdims=True)/np.maximum(n, 1), 0)
        s = np.sign(j)
        W = np.where((s != sign) & (s != 0), 0, W) + j**2*dt        # a new half-wave starts again from zero
        sign = np.where(s != 0, s, sign)
        best = np.maximum(best, W)
        x = x*decay + p['a']*(1 - decay)*((j/p['In'])**2)[:, :, None]
        st[(st == 0) & (x.sum(2) >= 1)] = 1
        i = j
    return best.max()


# ================================================================================================ 5. figures
INK, GREY, LIGHT = '#000000', '#6e6e6e', '#a8a8a8'
TEXT, TEXT2 = '#1a1a1a', '#555555'
plt.rcParams.update({
    'font.size': 8.5, 'font.family': 'sans-serif', 'axes.titlesize': 8.5, 'axes.labelsize': 8.5, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.grid': True, 'grid.color': '#e0e0e0', 'grid.linewidth': 0.6,
    'axes.edgecolor': '#8c8c8c', 'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.labelcolor': TEXT, 'text.color': TEXT, 'lines.linewidth': 1.3,
    'legend.frameon': False, 'pdf.fonttype': 42})
WIDTH = 6.3
DASH, DOT = (0, (4, 1.6)), (0, (1, 1.6))
number = FuncFormatter(lambda v, _: '%g' % v)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), metadata={'CreationDate': None})
    plt.close(fig)


def loglog(ax):
    ax.set_xscale('log')
    ax.set_yscale('log')
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(number)
        a.set_minor_formatter(NullFormatter())


def fig_fault(h):
    """What happens in a short circuit: current, voltages, I2t (by hand, FX-1000, largest fault)."""
    t = np.linspace(0, 20e-3, 2001)
    i = fault_current(E_MAX, IK2['max'], t)
    tm, tc = 1e3*h['tm'], 1e3*h['tc']
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(WIDTH, 4.7), sharex=True,
                                     gridspec_kw={'height_ratios': [1.25, 1, 1]})
    for a in (a1, a2, a3):
        a.axvspan(tm, tc, color='#e9e9e9', lw=0, zorder=0)
        a.set_xlim(0, 20)
    a1.plot(1e3*t, 1e-3*i, color=GREY, ls=DASH)
    a1.plot(1e3*h['t'], 1e-3*h['i'], color=INK, lw=1.7)
    a1.plot([tc, 20], [0, 0], color=INK, lw=1.7)
    a1.plot([tm], [1e-3*h['im']], marker='o', ms=5, mfc='white', mec=INK, mew=1.1, ls='none', zorder=5)
    a1.set_ylim(0, 1.18e-3*i.max())
    a1.set_ylabel('current (kA)')
    a1.text(tm/2, 1.05e-3*i.max(), 'melting', ha='center', va='center')
    a1.text((tm + tc)/2, 1.05e-3*i.max(), 'arc', ha='center', va='center')
    a1.text((tc + 20)/2, 1.05e-3*i.max(), 'open', ha='center', va='center')
    a1.text(14.3, 0.80e-3*i.max(), 'without the fuse', color=TEXT2, fontsize=8)
    a1.text(tc - 0.35, 0.30e-3*i.max(), 'with the fuse', fontsize=8, ha='left')
    u = math.sqrt(2)*E_MAX*np.sin(W0*t)
    U = RULE*UP_E
    a2.plot(1e3*t, 1e-3*u, color=GREY, ls=DASH)
    q = t >= h['tc']
    a2.plot([0, tm, tm, tc, tc], [0, 0, 1e-3*U, 1e-3*U, 1e-3*u[q][0]], color=INK, lw=1.7)
    a2.plot(1e3*t[q], 1e-3*u[q], color=INK, lw=1.7)
    a2.set_ylabel('voltage (kV)')
    a2.set_ylim(-1.3, 1.75)
    a2.text(0.9, 0.78, 'source', color=TEXT2, fontsize=8, ha='center')
    a2.text(tc + 0.25, 1.25, 'fuse', fontsize=8)
    a3.plot(1e3*h['t'], 1e-6*h['W'], color=INK, lw=1.7)
    a3.plot([tc, 20], [1e-6*h['W_tot']]*2, color=INK, lw=1.7)
    a3.set_ylim(0, 1.35)
    a3.set_ylabel('$I^2t$ (10$^6$ A$^2$s)')
    a3.set_xlabel('time from the start of the short circuit (ms)')
    a3.plot([tm, 20], [1e-6*h['W_pre']]*2, color=GREY, lw=0.9, ls=DOT)
    x = 13.0
    for lo, hi, what in ((0, h['W_pre'], 'pre-arcing $I^2t$'), (h['W_pre'], h['W_tot'], 'arc $I^2t$')):
        a3.annotate('', (x, 1e-6*lo), (x, 1e-6*hi), arrowprops=dict(arrowstyle='<->', color=INK, lw=0.8, shrinkA=0,
                                                                    shrinkB=0))
        a3.text(x + 0.3, 0.5e-6*(lo + hi), what, va='center', fontsize=8)
    a3.text(19.8, 1e-6*h['W_tot'] + 0.05, 'total $I^2t$', ha='right', fontsize=8)
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.5)
    save(fig, 'fig_fault.pdf')


def fig_curves():
    """Time-current curves of the family."""
    fig, ax = plt.subplots(figsize=(WIDTH, 5.2))
    tt = np.geomspace(1e-4, 1e3, 400)
    for In in FX:
        c = np.exp(PchipInterpolator(np.log(T), np.log(curve_points(In)))(np.log(tt)))/1e3     # drawn smooth
        w = 1.9 if In == 1000 else 1.0
        col = INK if In == 1000 else GREY
        ax.plot(c[tt <= T_AA], tt[tt <= T_AA], color=col, lw=w)
        ax.plot(c[tt >= T_AA], tt[tt >= T_AA], color=col, lw=w, ls=DOT)
        ax.text(c[-1], 1.25e3, '%d A' % In, rotation=90, fontsize=7, ha='center', va='bottom',
                fontweight='bold' if In == 1000 else 'normal')
    loglog(ax)
    ax.set_xlim(0.7, 100)
    ax.set_ylim(1e-4, 1e3)
    ax.set_xlabel('prospective current, RMS (kA)')
    ax.set_ylabel('melting time (s)')
    ax.plot([7.9, 7.9, 0.7], [1e-4, 1e-2, 1e-2], color=INK, lw=0.8, ls=DASH)
    ax.plot([7.9], [1e-2], marker='o', ms=5, mfc='white', mec=INK, mew=1.1, zorder=5)
    ax.annotate('FX-1000: a constant current\nof 7.9 kA melts it in 10 ms', (7.9, 1e-2), xytext=(16, 3.5e-2),
                fontsize=8, va='center', arrowprops=dict(arrowstyle='-', color=TEXT2, lw=0.6, shrinkB=4))
    ax.annotate('dotted part: the fuse melts but may\nnot be able to break the current', (2.0, 170), xytext=(7, 220),
                fontsize=8, va='center', arrowprops=dict(arrowstyle='-', color=TEXT2, lw=0.6, shrinkB=2))
    fig.tight_layout()
    fig.subplots_adjust(top=0.90)
    save(fig, 'fig_curves.pdf')


def fig_voltage():
    """Factor of the total I2t and peak arc voltage against the working voltage."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    for a, y, v in ((a1, K_V, K_E), (a2, U_PEAK, UP_E)):
        a.plot(VOLT, y, color=INK, lw=1.5)
        a.set_xlim(500, 1000)
        lo = a.get_ylim()[0]
        a.plot([E_MAX, E_MAX, 500], [lo, v, v], color=INK, lw=0.8, ls=DASH)
        a.plot([E_MAX], [v], marker='o', ms=5, mfc='white', mec=INK, mew=1.1, zorder=5)
        a.set_ylim(lo, None)
        a.set_xlabel('working voltage, RMS (V)')
    a1.set_ylabel('factor $K$ of the total $I^2t$')
    a2.set_ylabel('peak arc voltage (V)')
    a1.text(515, K_E + 0.012, '%.2f' % K_E, fontsize=8)
    a2.text(515, UP_E + 18, '%.0f V' % UP_E, fontsize=8)
    a1.text(E_MAX + 8, a1.get_ylim()[0] + 0.02, '%.0f V' % E_MAX, fontsize=8)
    a2.text(E_MAX + 8, a2.get_ylim()[0] + 25, '%.0f V' % E_MAX, fontsize=8)
    fig.tight_layout(w_pad=2)
    save(fig, 'fig_voltage.pdf')


def fig_window(In_min):
    """Which ratings fit: total I2t at 759 V against the rated current."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    x = np.array(list(FX))
    y = np.array([K_E*FX[k][1] for k in FX])/1e6
    lim = I2T_SCR/1e6
    ax.axvspan(550, In_min, color='#e6e6e6', lw=0, zorder=0)
    ax.axhspan(lim, 5, color='#e6e6e6', lw=0, zorder=0)
    ax.axvline(In_min, color=INK, lw=0.9, ls=DASH)
    ax.axhline(lim, color=INK, lw=0.9, ls=DASH)
    ok = (x >= In_min) & (y < lim)
    ax.plot(x[~ok], y[~ok], ls='none', marker='o', ms=5.5, mfc='white', mec=INK, mew=1.0, zorder=4)
    ax.plot(x[ok], y[ok], ls='none', marker='o', ms=7, mfc=INK, mec=INK, zorder=5)
    for a, b in zip(x, y):
        left = a == 900
        ax.annotate('FX-%d' % a, (a, b), xytext=(-6, 5) if left else (6, -10), textcoords='offset points',
                    fontsize=7.5, ha='right' if left else 'left')
    ax.set_yscale('log')
    ax.set_xlim(550, 1500)
    ax.set_ylim(0.2, 4)
    ax.set_yticks([0.2, 0.5, 1, 2, 4])
    ax.yaxis.set_major_formatter(number)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('rated current of the fuse (A)')
    ax.set_ylabel('total $I^2t$ at %.0f V (10$^6$ A$^2$s)' % E_MAX)
    ax.text(In_min - 8, 3.2, 'too small for\nthe load current', fontsize=8, ha='right', va='center')
    ax.text(In_min + 8, 3.2, 'too much $I^2t$\nfor the thyristor', fontsize=8, ha='left', va='center')
    fig.tight_layout()
    save(fig, 'fig_window.pdf')


def fig_melting(h, g):
    """RMS value from the start of the fault on the time-current curves."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    tt = np.geomspace(1e-3, 0.1, 200)
    for In, ls, y, x, side in ((900, DOT, 80, 4.6, 'right'), (1000, '-', 40, 10, 'left'),
                               (1100, DOT, 80, 10, 'left')):
        ax.plot(curve(In, tt)/1e3, 1e3*tt, color=INK if In == 1000 else GREY, lw=1.7 if In == 1000 else 1.2, ls=ls,
                label='time-current curve' if In == 1000 else None)
        ax.annotate('FX-%d' % In, (curve(In, y*1e-3)/1e3, y), xytext=(x, y), fontsize=8, ha=side, va='center',
                    arrowprops=dict(arrowstyle='-', color=TEXT2, lw=0.6, shrinkB=1))
    t = np.geomspace(1e-3, 15e-3, 300)
    for d, E, Ip, where in ((h, E_MAX, IK2['max'], (13.5, 3.9)), (g, E_MIN, IK2['min'], (3.0, 11))):
        r = rms_from_start(E, Ip, t)/1e3
        on = t <= d['tm']
        ax.plot(r[on], 1e3*t[on], color=INK, lw=1.3, ls=DASH,
                label='RMS value of the current from the start of the fault' if d is h else None)
        ax.plot(r[~on], 1e3*t[~on], color=LIGHT, lw=1.0, ls=DASH)
        rm = math.sqrt(d['W_pre']/d['tm'])/1e3
        ax.plot([rm], [1e3*d['tm']], marker='o', ms=5.5, mfc='white', mec=INK, mew=1.1, zorder=5)
        ax.annotate('melts after %.1f ms' % (1e3*d['tm']), (rm, 1e3*d['tm']), xytext=where, fontsize=8, va='center',
                    arrowprops=dict(arrowstyle='-', color=TEXT2, lw=0.6, shrinkB=4))
    loglog(ax)
    ax.set_xlim(1, 30)
    ax.set_ylim(1, 100)
    ax.set_xticks([1, 2, 5, 10, 20, 30])
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100])
    ax.text(2.6, 1.85, 'largest fault', fontsize=8, ha='left', va='center')
    ax.text(1.9, 3.6, 'smallest fault', fontsize=8, ha='right', va='center')
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 1.13), ncol=2, fontsize=8, handlelength=3)
    ax.set_xlabel('current, RMS (kA)')
    ax.set_ylabel('time (ms)')
    fig.tight_layout()
    save(fig, 'fig_melting.pdf')


def fig_choices(cf, ps, pc):
    """The two choices of fuse_fit: error of the melting current, constant current and short circuits."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.75))
    tt = np.geomspace(1e-3, 1e3, 121)
    Ip = np.geomspace(6.5e3, 100e3, 25)
    hand = [by_hand(E_MAX, q, 1000, RULE*UP_E)['im'] for q in Ip]
    out = {}
    for p, name, st in ((ps, "'short'", dict(color=INK, ls='-', marker='o', mfc=INK, mec='white', mew=0.5)),
                        (pc, "'curve'", dict(color=GREY, ls=DASH, marker='s', mfc='white', mec=GREY, mew=0.9))):
        e1 = 100*(cf.melting_current(p, tt)/curve(1000, tt) - 1)
        e2 = [100*(cf.solve(p, E_MAX, q, 0.0, 0.03, pf=PF)['im']/m - 1) for q, m in zip(Ip, hand)]
        a1.plot(1e3*tt, e1, markevery=(5, 20), ms=4.5, label=name, **st)
        a2.plot(Ip/1e3, e2, markevery=(2, 5), ms=4.5, label=name, **st)
        out[name] = (e1, np.array(e2))
    for a in (a1, a2):
        a.axhline(0, color=INK, lw=0.7)
        a.set_xscale('log')
        a.xaxis.set_major_formatter(number)
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_ylim(-30, 30)
    a1.set_xlim(1, 1e6)
    a1.set_xticks([1, 10, 100, 1e3, 1e4, 1e5, 1e6])
    a1.set_xticklabels(['1 ms', '', '0.1 s', '', '10 s', '', '1000 s'])
    a2.set_xticks([7, 10, 20, 50, 100])
    a1.set_xlabel('melting time')
    a2.set_xlabel('prospective current, RMS (kA)')
    a1.set_ylabel('melting current,\nagainst the curve (%)')
    a2.set_ylabel('current at the melting,\nagainst Step 6 (%)')
    a1.set_title('(a) constant current', loc='left')
    a2.set_title('(b) short circuit', loc='left')
    a1.legend(loc='lower right')
    fig.tight_layout(w_pad=1.5)
    save(fig, 'fig_choices.pdf')
    return tt, Ip, out


def fig_block(h, sim, lim):
    """The example with the block: current, heating, I2t against the limit of the thyristor."""
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(WIDTH, 4.3), sharex=True)
    t = 1e3*h['t']
    a1.plot(sim['t'], sim['i'], color=INK, lw=1.6, label='block in Simscape')
    a1.plot(t, 1e-3*h['i'], color=GREY, ls=DASH, label='by hand')
    m = int(np.argmax(sim['w'] >= 0.9999)) + 1                      # after the melting w has no meaning
    a2.plot(sim['t'][:m], sim['w'][:m], color=INK, lw=1.6)
    a2.axhline(1, color=INK, lw=0.9, ls=DOT)
    a3.plot(sim['t'], sim['W'], color=INK, lw=1.6)
    a3.plot(np.append(t, 12), 1e-6*np.append(h['W'], h['W_tot']), color=GREY, ls=DASH)
    a3.axhline(1e-6*lim, color=INK, lw=0.9, ls=DOT)
    a3.text(0.15, 1e-6*lim + 0.04, 'limit of the thyristor', fontsize=8)
    a2.text(0.15, 0.93, 'melts at 1', fontsize=8, va='top')
    a1.legend(loc='upper left')
    a1.set_ylabel('current (kA)')
    a2.set_ylabel('heating $w$')
    a3.set_ylabel('$I^2t$ (10$^6$ A$^2$s)')
    a3.set_xlabel('time from the start of the short circuit (ms)')
    a1.set_xlim(0, 12)
    a1.set_ylim(0, 22)
    a2.set_ylim(0, 1.15)
    a3.set_ylim(0, 1.55)
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.5)
    save(fig, 'fig_block.pdf')


# =================================================================================================== 6. main
class Report:
    """What the script prints, also in results.txt."""

    def __init__(self):
        self.lines, self.failed = [], 0

    def __call__(self, text=''):
        print(text)
        self.lines.append(text)

    def check(self, what, ok):
        self.failed += not ok
        self('  %-96s %s' % (what, 'PASS' if ok else 'FAIL'))


def num(v, digits=0):
    return '%.*f' % (digits, v*(1 + 1e-9))                          # 1312.5 becomes 1313


def read_runs():
    """Runs in Simscape: name, melting time [ms], end of the arc [ms], current at the melting [kA], total I2t
    [1000 A^2*s]."""
    out = {}
    with open(os.path.join(MAT, 'runs.txt'), encoding='utf-8') as f:
        for line in f:
            if line.strip() and not line.startswith('%'):
                q = line.split()
                out[q[0]] = [float(v) for v in q[1:]]
    return out


def compare_with_matlab(say, h, g, b, bm, p):
    """The numbers printed by fuse_example.m against those of this script, to the last digit printed."""
    with open(os.path.join(MAT, 'fuse_example_output.txt'), encoding='utf-8') as f:
        text = f.read()
    k = 1e-3
    lines = (('melting time [ms]', 1e3*h['tm'], 1e3*b['tm']), ('current at the melting [kA]', k*h['im'], k*b['im']),
             ('end of the arc [ms]', 1e3*h['tc'], 1e3*b['tc']),
             ('pre-arcing I2t [1000 A^2*s]', k*h['W_pre'], k*b['Wpre']),
             ('total I2t [1000 A^2*s]', k*h['W_tot'], k*b['Wtot']), ('limit of the thyristor', k*limit(h['tc'])),
             ('melting time [ms]', 1e3*g['tm'], 1e3*bm['tm']), ('U_arc =', p['U_arc']))
    at, worst = 0, 0
    for what, *mine in lines:
        m = re.compile(re.escape(what) + r'((?: +[0-9.]+)+)').search(text, 0 if what == 'U_arc =' else at)
        if not m:
            return say.check('fuse_example_output.txt: line "%s" not found' % what, False)
        at = m.end()
        for a, v in zip(m.group(1).split(), mine):
            worst = max(worst, abs(float(a) - v)/10**-len(a.partition('.')[2]))
    say.check('fuse_example.m in MATLAB prints the numbers of this script, within %.1f of the last digit' % worst,
              worst <= 1.5)


def main():
    ap = argparse.ArgumentParser(description='Numbers and figures of fuse_sizing.tex')
    ap.add_argument('--library', default=find_library(),
                    help='root of a clone of pwr-control/library')
    cf, default = load_check(ap.parse_args().library)
    os.makedirs(FIG, exist_ok=True)
    say = Report()
    V = {}                                                          # macros of values.tex
    k = 1e-3

    # ------------------------------------------------------------------------------------------ load current
    I_line = math.sqrt(2/3)*ID
    In_min = I_line/KT
    I_ov = math.sqrt(2/3)*ID_OV
    I60 = {In: float(curve(In, T_OV)) for In in FX}
    say('Example: %.0f V, %.0f kVA, vcc %.0f %%, power factor of the short circuit %.3f'
        % (UG, S_TR*k, 100*VCC, PF))
    say('Load: %.0f A RMS in the line, rated current at least %.0f A; overload %.0f A for %.0f s, melting %.0f A'
        % (I_line, In_min, I_ov, T_OV, I60[1000]))
    for q in IK3:
        say('Short circuit, %s: three-phase %.2f kA, line to line %.2f kA' % (q, IK3[q]*k, IK2[q]*k))
    X = math.sqrt(1 - PF**2)*E_MAX/IK2['max']
    V.update(vUn=num(UG), vEmax=num(E_MAX), vEmin=num(E_MIN), vS=num(S_TR*k), vVcc=num(100*VCC), vItr=num(I_TR),
             vXR=num(math.sqrt(1 - PF**2)/PF, 1), vSkMin=num(SK_MIN*1e-6), vId=num(ID), vIdOv=num(ID_OV),
             vTov=num(T_OV), vIline=num(I_line), vKt=num(KT, 2), vTamb=num(T_AMB), vInMin=num(In_min), vIov=num(I_ov),
             vIsixty=num(round(I60[1000], -1)), vIovLim=num(0.6*I60[1000]), vIthy=num(ID/math.sqrt(3)),
             vInMinThy=num(ID/math.sqrt(3)/KT), vIkThree=num(IK3['max']*k, 1), vIkMax=num(IK2['max']*k, 1),
             vIkMin=num(IK2['min']*k, 1), vTdc=num(1e3*X/(W0*PF*E_MAX/IK2['max']), 1),
             vPhi=num(math.degrees(math.acos(PF)), 1), vL=num(1e6*X/W0), vR=num(1e3*PF*E_MAX/IK2['max'], 1),
             vItsm=num(I_TSM*k), vVrrm=num(V_RRM), vLim=num(I2T_SCR*k), vLimNine=num(limit(9e-3)*k), vK=num(K_E, 2),
             vUpk=num(UP_E), vUhand=num(RULE*UP_E), vRule=num(RULE, 2))

    # ------------------------------------------------------------------------------------------- by hand
    U = RULE*UP_E
    say('\nBy hand, largest fault %.0f V, %.2f kA, arc %.0f V (I2t in 1000 A^2*s)' % (E_MAX, IK2['max']*k, U))
    H = {}
    for In in FX:
        d = H[In] = by_hand(E_MAX, IK2['max'], In, U)
        say('  FX-%-4d  datasheet %6.0f | melts %.2f ms %.1f kA, pre-arcing %4.0f, arc %4.0f, total %4.0f, '
            'end %.2f ms, limit %4.0f' % (In, K_E*FX[In][1]*k, 1e3*d['tm'], d['im']*k, d['W_pre']*k, d['W_arc']*k,
                                          d['W_tot']*k, 1e3*d['tc'], limit(d['tc'])*k))
    h = H[1000]
    g = by_hand(E_MIN, IK2['min'], 1000, U)
    say('  smallest fault %.0f V, %.2f kA: FX-1000 melts after %.2f ms' % (E_MIN, IK2['min']*k, 1e3*g['tm']))
    sheet = by_hand(E_MAX, IK2['max'], 1000, U, dt=1e-4)
    say('  the same in a spreadsheet, a row every 0.1 ms: melts %.1f ms, total %.0f'
        % (1e3*sheet['tm'], sheet['W_tot']*k))
    wrong = float(np.exp(np.interp(-math.log(IK2['max']), -np.log(I1000), np.log(T))))
    say('  the curve read at %.1f kA gives %.1f ms: wrong, the current is not constant' % (IK2['max']*k, 1e3*wrong))
    V.update(vHtm=num(1e3*h['tm'], 2), vHim=num(h['im']*k, 1), vHrms=num(k*math.sqrt(h['W_pre']/h['tm']), 1),
             vHpre=num(h['W_pre']*k), vHarc=num(h['W_arc']*k), vHtot=num(h['W_tot']*k), vHtc=num(1e3*h['tc'], 2),
             vHlim=num(limit(h['tc'])*k), vHmargin=num(100*(1 - h['W_tot']/limit(h['tc']))), vWrong=num(1e3*wrong, 1),
             vSheet=num(sheet['W_tot']*k), vGtm=num(1e3*g['tm'], 1), vDsTot=num(K_E*FX[1000][1]*k),
             vDsPair=num(4*K_E*FX[630][1]*k), vDsBig=num(K_E*FX[1250][1]*k), vDsThy=num(K_E*FX[710][1]*k),
             vLoss=num(FX[1000][2]*(I_line/1000)**2))
    V['rowsFamily'] = [(('FX-%d' % In), num(v[0]*k), num(v[1]*k), num(K_E*v[1]*k), num(v[2]))
                       for In, v in FX.items()]
    V['rowsFault'] = []
    for ms in sorted(list(range(1, 10)) + [1e3*h['tm'], 1e3*h['tc']]):
        t = ms*1e-3
        i, W = np.interp(t, h['t'], h['i'])*k, np.interp(t, h['t'], h['W'])
        melt = t <= h['tm']
        V['rowsFault'].append((num(ms, 2), 'melting' if melt else 'arc', '%.1f' % abs(i),
                               *(('\\textbf{%s}' if t == h['tm'] else '%s') % num(k*v, 1) if melt else ''
                                 for v in (math.sqrt(W/t), curve(1000, t))), num(W*k)))
    points = [('\\SI{%g}{\\%s}' % ((1e3*t, 'milli\\second') if t < 0.999 else (t, 'second')),
               *('%.4g' % (curve_points(In)[m]*k) for In in (900, 1000, 1100))) for m, t in enumerate(T)]
    V['rowsPoints'] = [a + b for a, b in zip(points[:10], points[10:])]
    yes = lambda ok: 'yes' if ok else '\\textbf{no}'
    fits = {In: (In >= In_min, I_ov <= 0.6*I60[In], K_E*FX[In][1] < I2T_SCR, H[In]['W_tot'] < limit(H[In]['tc']))
            for In in FX}
    three = (900, 1000, 1100)
    V['rowsResult'] = [
        ('2', 'rated current at least \\SI{%.0f}{\\ampere}' % In_min, *(yes(fits[q][0]) for q in three)),
        ('3', '\\SI{60}{\\percent} of the melting current at \\SI{%.0f}{\\second}, at least \\SI{%.0f}{\\ampere}'
         % (T_OV, I_ov), *('%s: %s' % (num(0.6*I60[q]), yes(fits[q][1])) for q in three)),
        ('5', 'total $I^2t$ of the datasheet at \\SI{%.0f}{\\volt}, below %.0f' % (E_MAX, I2T_SCR*k),
         *('%s: %s' % (num(K_E*FX[q][1]*k), yes(fits[q][2])) for q in three)),
        ('6', 'total $I^2t$ by hand', *(num(H[q]['W_tot']*k) for q in three)),
        ('6', 'limit of the thyristor for this pulse',
         *('%s: %s' % (num(limit(H[q]['tc'])*k), yes(fits[q][3])) for q in three))]
    say('\nChecks of the sizing')
    say.check('only FX-1000 passes the load current, the overload, the datasheet and the calculation by hand',
              [q for q in FX if all(fits[q])] == [1000])
    say.check('arc voltage %.0f V below V_RRM %.0f V, fuse for %.0f V on %.0f V' % (UP_E, V_RRM, UN_FX, E_MAX),
              UP_E < V_RRM and UN_FX >= E_MAX)
    say.check('the curves of the family do not cross and go down',
              all(np.all(np.diff(curve_points(q)) < 0) for q in FX)
              and all(np.all(curve_points(b) > curve_points(a)) for a, b in zip(list(FX), list(FX)[1:])))
    pair = (2*630 >= In_min, 4*K_E*FX[630][1] < I2T_SCR, 0.6*2*I60[630] >= I_ov)
    one = (710*KT >= ID/math.sqrt(3), 0.6*I60[710] >= ID_OV/math.sqrt(3), K_E*FX[710][1] < I2T_SCR)
    say.check('two FX-630 in parallel, or one FX-710 for each thyristor, also fit', all(pair) and all(one))

    # ------------------------------------------------------------------------------------------ the block
    Pm = {q: fuse_fit(cf, default, q, E_MAX, K_E*FX[q][1]) for q in three}
    pc = fuse_fit(cf, default, 1000, E_MAX, K_E*FX[1000][1], 'curve')[0]
    B = {q: cf.solve(Pm[q][0], E_MAX, IK2['max'], 0.0, 0.02, pf=PF) for q in three}
    say('\nBlock, exact solution of the circuit')
    for In, (p, err) in Pm.items():
        d = B[In]
        say('  FX-%-4d  error of the fit %.1f %%, U_arc %.0f V | melts %.3f ms %.2f kA, pre-arcing %.0f, total %.0f, '
            'end %.3f ms, arc %.1f kJ, limit %.0f' % (In, 100*err, p['U_arc'], 1e3*d['tm'], d['im']*k, d['Wpre']*k,
                                                      d['Wtot']*k, 1e3*d['tc'], d['E_arc']*k, limit(d['tc'])*k))
    p, err = Pm[1000]
    b = B[1000]
    say('  a   = [%s]' % ' '.join('%.4g' % v for v in p['a']))
    say('  tau = [%s] s' % ' '.join('%.4g' % v for v in p['tau']))
    bm = cf.solve(p, E_MIN, IK2['min'], 0.0, 0.03, pf=PF)
    hb = by_hand(E_MAX, IK2['max'], 1000, p['U_arc'])
    say('  smallest fault: melts after %.2f ms; by hand with the arc voltage of the block: total %.0f'
        % (1e3*bm['tm'], hb['W_tot']*k))
    U500 = arc_voltage(cf, p, VOLT[0], K_V[0]*FX[1000][1])          # the voltage of a line to neutral is lower
    dc = dc_short_circuit(p, U500)
    say('  short circuit of the d.c. terminals, %.2f kA in each line, arc %.0f V: largest I2t of a thyristor %.0f'
        % (IK3['max']*k, U500, dc*k))

    # what to try
    hot = cf.solve(p, E_MAX, IK2['max'], 0.0, 0.03, pf=PF, I0=float(num(I_line)))
    crv = cf.solve(pc, E_MAX, IK2['max'], 0.0, 0.03, pf=PF)
    ang = {q: cf.solve(p, E_MAX, IK2['max'], q, 0.03, pf=PF) for q in (30, 60, 90)}
    w1 = float(p['a'].sum()*(I_line/1000)**2)
    w2 = float(np.sum(p['a']*((I_line/1000)**2 + (I_ov**2 - I_line**2)/1e6*(1 - np.exp(-T_OV/p['tau'])))))
    say("  hot fuse, I0 = %.0f A: melts %.2f ms, total %.0f; 'curve': U_arc %.0f V, melts %.2f ms, total %.0f"
        % (I_line, 1e3*hot['tm'], hot['Wtot']*k, pc['U_arc'], 1e3*crv['tm'], crv['Wtot']*k))
    say('  start at 30, 60, 90 degrees: total %s' % ', '.join(num(d['Wtot']*k) for d in ang.values()))
    say('  heating w: %.3f at %.0f A, %.3f after %.0f s at %.0f A' % (w1, I_line, w2, T_OV, I_ov))
    V.update(vBtm=num(1e3*b['tm'], 2), vBim=num(b['im']*k, 1), vBpre=num(b['Wpre']*k), vBtot=num(b['Wtot']*k),
             vBarc=num((b['Wtot'] - b['Wpre'])*k), vBtc=num(1e3*b['tc'], 2), vBlim=num(limit(b['tc'])*k),
             vBmargin=num(100*(1 - b['Wtot']/limit(b['tc']))), vBE=num(b['E_arc']*k), vBmtm=num(1e3*bm['tm'], 1),
             vUarc=num(p['U_arc']), vHB=num(hb['W_tot']*k), vFit=num(100*err, 1), vDCless=num(100*(1 - dc/b['Wtot'])),
             vBnine=num(B[900]['Wtot']*k), vBnineLim=num(limit(B[900]['tc'])*k), vBeleven=num(B[1100]['Wtot']*k),
             vBelevenLim=num(limit(B[1100]['tc'])*k), vHotTm=num(1e3*hot['tm'], 2), vHotTot=num(hot['Wtot']*k),
             vCrvTm=num(1e3*crv['tm'], 2), vCrvTot=num(crv['Wtot']*k), vAthirty=num(ang[30]['Wtot']*k),
             vAsixty=num(ang[60]['Wtot']*k), vAninety=num(ang[90]['Wtot']*k), vWone=num(w1, 2), vWtwo=num(w2, 2),
             vTauOne=num(1e3*p['tau'][0], 1), vTauN=num(p['tau'][-1]))

    # -------------------------------------------------------------------------------------------- figures
    fig_fault(h)
    fig_curves()
    fig_voltage()
    fig_window(In_min)
    fig_melting(h, g)
    tt, Ip, e = fig_choices(cf, p, pc)
    for name, (e1, e2) in e.items():
        say('  choice %s: constant current %+.1f to %+.1f %%, short circuits %+.1f to %+.1f %%'
            % (name, e1.min(), e1.max(), e2.min(), e2.max()))
    V.update(vShortMax=num(e["'short'"][0].max()), vShortSc=num(np.abs(e["'short'"][1]).max()),
             vCurveLo=num(-e["'curve'"][1].max()), vCurveHi=num(-e["'curve'"][1].min()))

    # ---------------------------------------------------------------------------------- Simscape, from ../matlab
    say('\nChecks of the block')
    x = np.loadtxt(os.path.join(MAT, 'waveforms.txt'), comments='%')
    y = block_waveforms(cf, p, b, E_MAX, IK2['max'], x[:, 0]*1e-3)
    m = x[:, 1] == 0
    err = (np.abs(x[:, 2] - y[:, 2]).max(), np.nanmax(np.abs(x[m, 3] - y[m, 4])), np.abs(x[:, 4] - 1e3*y[:, 5]).max())
    say.check('waveforms of Simscape against the exact solution: current %.3f kA, heating %.1e, I2t %.2f' % err,
              err[0] < 0.02 and err[1] < 1e-3 and err[2] < 1)
    fig_block(h, dict(t=x[:, 0], i=x[:, 2], w=x[:, 3], W=x[:, 4]*k), limit(h['tc']))
    compare_with_matlab(say, h, g, b, bm, p)
    runs = read_runs()
    mine = {'variable-step': b, 'step-1us': b, 'step-10us': b, 'step-20us': b, 'step-50us': b,
            'angle-30': ang[30], 'angle-60': ang[60], 'angle-90': ang[90],
            'FX-900': B[900], 'FX-1100': B[1100], 'I0-816': hot, 'curve': crv}
    for tag, limit_ in (('step-', 0.01), ('', 0.003)):
        q = [n for n in mine if n.startswith('step-') == bool(tag)]
        miss = [n for n in q if n not in runs]
        dev = max(max(abs(runs[n][0]/(1e3*mine[n]['tm']) - 1), abs(runs[n][1]/(1e3*mine[n]['tc']) - 1),
                      abs(runs[n][3]/(mine[n]['Wtot']*k) - 1)) for n in q if n in runs)
        say.check('%s in Simscape against the exact solution: %.2f %%%s'
                  % ('fixed step up to 50 us' if tag else 'variable step, %d runs' % (len(q) - len(miss)), 100*dev,
                     '; missing ' + ', '.join(miss) if miss else ''), dev < limit_ and not miss)
    V['rowsStep'] = [(name, num(runs[n][0], 3), num(runs[n][1], 3), num(runs[n][3], 1),
                      num(100*abs(runs[n][3]/runs['variable-step'][3] - 1), 1) if n != 'variable-step' else '')
                     for n, name in (('variable-step', 'variable step'), ('step-1us', '\\SI{1}{\\micro\\second}'),
                                     ('step-10us', '\\SI{10}{\\micro\\second}'),
                                     ('step-20us', '\\SI{20}{\\micro\\second}'),
                                     ('step-50us', '\\SI{50}{\\micro\\second}'))]
    say.check('the block melts within 1 % of the time and of the current of the calculation by hand',
              abs(b['tm']/h['tm'] - 1) < 0.01 and abs(b['im']/h['im'] - 1) < 0.01)
    say.check('the short circuit between two lines lets through more I2t than the one of the d.c. terminals',
              b['Wtot'] > dc)
    say('\n%s' % ('ALL CHECKS PASSED' if not say.failed else '%d CHECKS FAILED' % say.failed))

    with open(os.path.join(ROOT, 'values.tex'), 'w', encoding='utf-8') as f:
        f.write('% written by py/fuse_sizing.py: do not change it by hand\n')
        for name, v in V.items():
            if isinstance(v, list):
                v = '%\n' + ' \\\\\n'.join(' & '.join(q) for q in v) + ' \\\\%\n'
            f.write('\\newcommand{\\%s}{%s}\n' % (name, v))
    with open(os.path.join(HERE, 'results.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(say.lines) + '\n')
    return 1 if say.failed else 0


if __name__ == '__main__':
    sys.exit(main())
