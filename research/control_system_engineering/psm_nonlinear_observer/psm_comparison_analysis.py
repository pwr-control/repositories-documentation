#!/usr/bin/env python3
"""Comparison of the two observers. Script of the note psm_nonlinear_observer (pwr-control).

The simulation of chapter 2.2 of the thesis of G. Cignali repeated; the observer of the library and the adaptive one in the same drive.
The script writes in figures/: values_cmp.tex, tables and .dat files of the charts.

Run: python3 psm_comparison_analysis.py   (numpy, numba; about 40 s on four cores)
Some files of figures/ are data, not results of these scripts; their first lines say where they come from:
  thesis_points.dat          points read on the figures 2.2 and 2.3 of the thesis
  replica_speed_error.dat    C replica of the circuit of the model inv_psm_sensorless (modelization-and-control, pull request 48)
  cbench_*.dat               C bench of the library (library, pull request 14) with the C code of the two observers
"""
import os
import time
import numpy as np
from numba import njit
from psm_drive import INV, TW, many
from psm_library_observer import RUN, TH, WH, lib_par, lib_state, lib_step, turn_angle
from psm_observer import FIG, KPSI, M1, M2, TS, dat, fm, obs_step, rows, val, write_values

T_START = time.time()
WB, MACH = M1.wb, {1: M1, 2: M2}
LIST5 = [(v, inv) for v in MACH for inv in INV]
clock = lambda: print(f'[{time.time() - T_START:.0f} s]')
end = lambda o, n=4000: o[-n:].mean(0)

print('=== 1. the simulation of the thesis, chapter 2.2 ===')
PT, PHT, RT, LT, TT, WT = 60, 4.216, 9e-3, 3e-3, 400e-6, .4189         # pole pairs and flux read on the figures (the table has 50 and 5.50), speed [rad/s]
WBT, IBT = 1.60*PT, 680e3/(1.5*PT*PHT); ZBT = PHT*WBT/IBT; OT = (RT/ZBT, LT*WBT/ZBT, LT*WBT/ZBT, 1.)
GT = lambda kpsi, kA, kAi: (.506/ZBT, PT*1.138/(ZBT*WBT), PT*.4*PHT*IBT/WBT**2, kpsi/WBT, kA, kAi, kA, kAi)   # kp, ki, 1/gamma of the thesis in per unit
GN = (2*np.pi*100/WBT*OT[1] - OT[0], 30*2*np.pi*100/WBT**2*OT[1], 60*2*np.pi*100/WBT**2*OT[1], KPSI, 20., 100., 20., 100.)     # gains of the note


@njit
def adaptive(o, g, wb, T, ver, w, th, n):
    """adaptive observer switched on at t = 0 with a rotor already turning at w [pu], electrical angle th, no current: omega_hat, angle error [deg], psi_hat"""
    s = (0., 0., 0j, 0j, 0j, 0.); out = np.zeros((n, 4))
    for k in range(n):
        out[k] = (s[1], np.degrees(np.arctan2(np.sin(th - s[0]), np.cos(th - s[0]))), s[3].real, s[3].imag)
        s, _, _, _ = obs_step(s, 0j, 1j*w*np.exp(1j*(th + .5*w*wb*T)), o, g, wb, T, ver); th += w*wb*T
    return out


@njit
def library(z, r, b, par, w, th, n):
    """the same for the observer of the library"""
    T, wb = par[0], par[1]; out = np.zeros((n, 4))
    for k in range(n):
        f = z[1]*np.exp(-1j*r[TH]); out[k] = (r[WH], np.degrees(turn_angle(th - r[TH])), f.real, f.imag)
        lib_step(z, r, b, 1j*w*np.exp(1j*(th + .5*w*wb*T)), 0j, par); th += w*wb*T
    return out


fig = np.loadtxt(os.path.join(FIG, 'thesis_points.dat'), skiprows=3); t0 = .155; n = int(2.9/TT); tt = t0 + TT*np.arange(n); th0 = np.radians(204.5)
PL = lib_par(OT, WBT, TT, fb_comp=0.); w = WT*PT/WBT; lib = lambda th: library(*lib_state(PL), PL, w, th, n)
RUNS = {'A': adaptive(OT, GT(3., 20.7, 132.25), WBT, TT, 0., w, th0, n), 'B': adaptive(OT, GT(3., 20.7, 132.25), WBT, TT, 1., w, th0, n), '0': adaptive(OT, GT(0., 0., 0.), WBT, TT, 1., w, th0, n),
        'N': adaptive(OT, GN, WBT, TT, 3., w, th0, n), 'L': lib(th0)}
k = fig[:, 0] > .17
for name, col, what in (('A', 1, 'fig. 2.2, form A'), ('B', 1, 'fig. 2.2, form B'), ('0', 5, 'fig. 2.3')):
    x = [np.interp(fig[k, 0], tt, RUNS[name][:, j]*c) for j, c in ((0, WBT/PT), (1, 1.), (2, PHT), (3, PHT))]; d = [np.sqrt(np.mean((a - b)**2)) for a, b in zip(x, fig[k, col:col + 4].T)]
    print(f'{what}: rms difference from the figure: omega_hat {d[0]:.4f} rad/s ({100*d[0]/WT:.1f} %), angle {d[1]:.1f} deg, psi_d {d[2]:.3f} Wb, psi_q {d[3]:.3f} Wb')
    for a, b, nd in (('w', 100*d[0]/WT, 1), ('e', d[1], 1), ('p', max(d[2:])/PHT*100, 1)):
        val('th' + a + name, b, nd)


def locking(o, T, w):
    """time after which the angle stays within 5 deg and omega_hat within 2 %"""
    bad = np.nonzero((abs(o[:, 1]) > 5) | (abs(o[:, 0]/w - 1) > .02))[0]; return (bad[-1] + 1)*T if len(bad) else 0.


TH24 = np.radians(np.arange(0, 360, 15.))
for name, f in (('A', lambda th: adaptive(OT, GT(3., 20.7, 132.25), WBT, TT, 0., w, th, n)), ('B', lambda th: adaptive(OT, GT(3., 20.7, 132.25), WBT, TT, 1., w, th, n)), ('N', lambda th: adaptive(OT, GN, WBT, TT, 3., w, th, n)), ('L', lib)):
    x = np.array([locking(f(th), TT, w) for th in TH24]); print(f'{name}: locked after {np.median(x):.2f} s (median of 24 angles), at most {x.max():.2f} s; from the angle of the figure {locking(f(th0), TT, w):.2f} s, '
                                                                 f'largest omega_hat {max(f(th0)[:, 0])*WBT/PT:.3f} rad/s'); val('thl' + name, x.max(), 2); val('thm' + name, np.median(x), 2)
q = slice(0, int(1.5/TT), 10); c = WBT/PT
dat('thesis_runs', ['t', 'wa', 'ea', 'wb', 'eb', 'wn', 'en', 'wl', 'el'], [tt[q]] + [x for m in 'ABNL' for x in (RUNS[m][q, 0]*c, RUNS[m][q, 1])])
po = np.roots([1, (RT + .506)/LT, PT*1.138/LT]); print('thesis: omega_chi = p ki/(R + kp) =', round(PT*1.138/(RT + .506), 1), 'rad/s, poles of the current loop', po.round(1)); val('thwx', PT*1.138/(RT + .506), 0)
clock()

print('\n=== 2. the two observers in the same drive ===')
bench = lambda name: [x.split() for x in open(os.path.join(FIG, name + '.dat')) if not x.startswith('%')][1:]
CASES = (('dati giusti', [(1, 1, 1, 1)], {}), ('$\\varphi_m$ $\\pm\\SI{5}{\\percent}$', [(1, 1, 1, .95), (1, 1, 1, 1.05)], {}), ('$R_s$ $\\pm\\SI{20}{\\percent}$', [(.8, 1, 1, 1), (1.2, 1, 1, 1)], {}),
         ('tempo morto non compensato', [(1, 1, 1, 1)], dict(dv=1.)), ('$L_q$ $\\pm\\SI{10}{\\percent}$', [(1, 1, .9, 1), (1, 1, 1.1, 1)], {}))      # same order as cbench_steady.dat
KIND = (('library', 0, dict(fb_comp=0.)), ('library with compensation', 0, dict(fb_comp=1.)), ('adaptive B', 1, dict(ver=1.)), ('adaptive C faded', 1, {}), ('adaptive C', 1, dict(ver=2.)))
jobs = {(j, v, n, x, a): ((kind, MACH[v]), dict(speed=.3, load=a, w0=.3, ready=True, ta=TW, tend=3., wrong=x, **{**k, **e}))
        for j, (_, X, e) in enumerate(CASES) for v in MACH for n, (_, kind, k) in enumerate(KIND) for x in X for a in (-1., 1.)}
o = dict(zip(jobs, many(list(jobs.values()), lambda y: end(y[1], 8000)))); lines = []; R = np.zeros((len(CASES), 2, len(KIND), 3))
for j, (name, X, e) in enumerate(CASES):
    for v in MACH:
        for n in range(len(KIND)):
            q = [o[j, v, n, x, a] for x in X for a in (-1., 1.)]; R[j, v - 1, n] = max(abs(x[3]) for x in q), max(100*abs(x[2]/x[0] - 1) for x in q), max(100*abs(x[1]/x[0] - 1) for x in q)
        print(f'{name}, version {v}: ' + '; '.join(f'{KIND[n][0]} {R[j, v - 1, n, 0]:.2f} deg, omega_hat {R[j, v - 1, n, 1]:.2f} %' for n in range(len(KIND))))
    b = bench('cbench_steady')[j][1:]
    lines.append(f'{name} & ' + ' & '.join(fm(R[j, v, n, 0], 1) for v in (0, 1) for n in range(4)) + ' & ' + ' & '.join(fm(float(x), 1) for x in b) + ' & ' + ' & '.join(fm(R[j, 0, n, 1], 1) for n in (2, 3)) + ' \\\\')
rows('table_cmp', lines); print(f'largest error of the speed: library {R[:, :, :2, 2].max():.3f} %, adaptive omega_hat + x0 {R[:, :, 2:, 2].max():.3f} %'); val('lspdmax', R[:, :, :2, 2].max(), 2); val('aspdmax', R[:, :, 2:, 2].max(), 2)
val('cfull', R[1, :, 4, 0].max(), 1); val('cfulld', R[3, :, 4, 0].max(), 1); val('cfulldl', R[3, :, 1, 0].max(), 1)
TEST = (('start_alone', 'partenza, macchina da sola'), ('start_turbine', 'partenza, con la turbina'), ('step_alone', 'gradino di carico, macchina da sola'), ('step_turbine', 'gradino di carico, con la turbina'),
        ('reversal_alone', 'da 1 a \\SI{-1}{\\pu}, macchina da sola'), ('reversal_1s', 'da 1 a \\SI{-1}{\\pu}, $T_a = \\SI{1}{s}$')); b = {x[0]: x[1:] for x in bench('cbench_summary')}
rows('table_dyn', [f'{name} & {b[k][0]} & ' + ' & '.join(f'{fm(float(x), 1)} ({fm(float(y), 1)})' for x, y in zip(b[k][1::2], b[k][2::2])) + ' \\\\' for k, name in TEST])
fast = lambda m: m.gains(KPSI, wg=120., wa=60., ws=60.)               # adaptive observer with faster loops
THREE = (('library with compensation', 0, lambda m: {}), ('adaptive', 1, lambda m: {}), ('adaptive, fast loops', 1, lambda m: dict(gains=fast(m))))
DYN = (('load step, 0.3 pu, turbine', dict(speed=.3, w0=.3, load=((0, .5, .505, 9), (0, 0, 1, 1)), ta=TW, tend=2.)), ('load step, 0.3 pu, machine alone', dict(speed=.3, w0=.3, load=((0, .5, .505, 9), (0, 0, 1, 1)), tend=2.)),
       ('reversal, 1 s', dict(speed=((0, .5, .501, 9), (1, 1, -1, -1)), w0=1., load=0., ta=1., tend=4.)))
res = many([((kind, MACH[v], inv), dict(k, ready=True, **g(MACH[v]))) for _, k in DYN for _, kind, g in THREE for v, inv in LIST5])
for j, (name, _) in enumerate(DYN):                                   # mean voltage of the inverter: a check of the table of the C bench
    print(name + ', largest angle error: ' + '; '.join(f'{THREE[n][0]} {max(abs(y[1][int(.4/y[0][1]):, 3]).max() for y in res[12*j + 4*n:12*j + 4*n + 4]):.1f} deg' for n in range(3)))
res = many([((kind, MACH[v], inv), dict(speed=w, load=1., w0=w, ready=True, ta=TW, tend=3., **g(MACH[v]))) for _, kind, g in THREE for w in (.3, 1.) for v, inv in LIST5])
for n in range(3):
    x = [100*(y[1][len(y[1])//2:, 1] - y[1][len(y[1])//2:, 0]).std() for y in res[8*n:8*n + 8]]; print(f'{THREE[n][0]}: noise of the speed for the control, 0.3 and 1 pu: {min(x):.3f} to {max(x):.3f} % rms'); val('noise' + 'lcf'[n], max(x), 2)
clock()

print('\n=== 3. offset of the voltage of the inverter ===')
quiet = dict(sens=(0., 0., 0., 0.), dv=0., uh=0., ready=True, ta=TW, tend=5.); U0 = .005
OFF = (('l', 'library with compensation', 0, {}), ('p', 'library, p = 0.08, no compensation', 0, dict(fb_comp=0., p=(.08, .08))), ('b', 'adaptive B', 1, dict(ver=1.)), ('c', 'adaptive C faded', 1, {}),
       ('k', 'library with compensation, fb_p = 0.4', 0, dict(fb_p=(.4, .4))), ('s', 'library with compensation, fb_p = 0.4, slow PLL', 0, dict(fb_p=(.4, .4), poles=(.25, 1.))))
res = many([((kind, M1), dict(quiet, speed=w, load=-1., w0=w, uoff=U0, **k)) for _, _, kind, k in OFF for w in (.3, 1.)])
ripple = lambda k, p, w: np.degrees(U0*np.hypot(2*w, k + p)/np.hypot(p*(p + k), w*(k + 2*p))/np.sqrt(2))      # closed form of the library, PLL much faster than omega_e
for n, (c, name, _, _) in enumerate(OFF):
    for j, w in enumerate((.3, 1.)):
        q = res[2*n + j][1]; q = q[-int(round(4*2*np.pi/(WB*w)/TS)):]; x = q[:, 3].std(), 100*(q[:, 2]/w).std(); val('off' + c + 'ab'[j], x[0], 1 if x[0] >= 1 else 2); val('ofw' + c + 'ab'[j], x[1], 1 if x[1] >= 1 else 2)
        print(f'offset {U0*M1.ub:.1f} V, {name}, {w} pu: angle {x[0]:.2f} deg rms' + (f' (closed form {ripple(.4 if c == "k" else .2, .08 if c == "p" else 0., w):.2f})' if c in 'lpk' else '') + f', omega_hat {x[1]:.2f} % rms')
val('offvolt', U0*M1.ub, 1); val('offcl', ripple(.2, 0., 1.), 1); val('offcp', ripple(.2, .08, 1.), 1)
TUNE = (('fb_p 0.2', {}), ('fb_p 0.4', dict(OFF[4][3])), ('fb_p 0.4, slow PLL', dict(OFF[5][3]))); ANG8 = np.arange(0, 360, 45.)      # what else changes
START = dict(speed=((0, .9, 1.1, 2., 2.4, 9), (0, 0, .3, .3, -.3, -.3)), load=((0, .7, .705, 9), (0, 0, 1, 1)), tend=3.)


def after_start(y):
    k = np.nonzero(y[1][:, 5] != RUN)[0]; k = k[-1] + 1 if len(k) else 0
    return abs(y[1][k + int(.05/y[0][1]):, 3]).max() if k < len(y[0]) - 500 else np.inf


x = np.array(many([((0, MACH[v], inv), dict(START, thr=a, **k)) for _, k in TUNE for v, inv in LIST5 for a in ANG8], after_start)).reshape(3, -1)
for (n, _), y in zip(TUNE, x):
    print(f'library, {n}: {(y < 30).sum()} of {y.size} starts with load and reversal, largest angle error {y.max():.1f} deg')
val('kfok', str(int((x[1] < 30).sum()))); val('kfnum', str(x[1].size)); val('kfsa', x[0].max(), 1); val('kfsb', x[1].max(), 1); val('kfsc', x[2].max(), 0)
def worst(y):
    o = y[1][int(.4/y[0][1]):]; return abs(o[:, 3]).max(), 15*abs(o[:, 1] - o[:, 0]).max()


for j, (name, kw) in enumerate(DYN):
    x = np.array(many([((0, MACH[v], inv), dict(kw, ready=True, thr=a, **k)) for _, k in TUNE for v, inv in LIST5 for a in (0., 50., 100., 150.)], worst)).reshape(3, -1, 2)
    print(f'{name}: ' + '; '.join(f'{n} median {np.median(y[:, 0]):.1f}, largest {y[:, 0].max():.1f} deg, speed {np.median(y[:, 1]):.2f}, {y[:, 1].max():.2f} r/min' for (n, _), y in zip(TUNE, x)))
    if j == 0: val('kfva', np.median(x[1, :, 1]), 2); val('kfvb', np.median(x[2, :, 1]), 2)
q = [(c, v, x, a) for c, (_, X, _) in enumerate(CASES) for v in MACH for x in X for a in (-1., 1.)]
x = np.array(many([((0, MACH[v]), dict(speed=.3, load=a, w0=.3, ready=True, ta=TW, tend=3., wrong=x, fb_p=(.4, .4), **CASES[c][2])) for c, v, x, a in q], lambda y: abs(end(y[1], 8000)[3])))
x = np.array([[x[[i for i, k in enumerate(q) if k[:2] == (c, v)]].max() for v in MACH] for c in range(len(CASES))])
print('largest mean angle error at 0.3 pu with fb_p 0.4 against 0.2 (rows: cases; columns: versions)\n', np.hstack([x, R[:, :, 1, 0]]).round(2)); val('kfreg', abs(x - R[:, :, 1, 0]).max(), 1)
clock()
clock()

print('\n=== 4. start without load and without injection ===')
ANG = np.arange(-180, 180, 15.); BLIND = (('\\code{bemf\\_obsv}', 0, dict(fb_comp=0.)), ('\\code{bemf\\_obsv\\_ipm}, compensazione 1', 0, dict(fb_comp=1.)), ('Cignali, forma C sfumata', 1, {}))
REG = ((5., 30., 1.35), (2.5, 18., 1.4), (5., 30., .5), (1., 2., .5)); lines = []                       # kp, ki, limit of the speed control; the first is the one of the note, the second of inv_psm
SET = [(None, 4., 1., x) for x in REG] + [(TW, 9., 5., REG[0])]
jobs = [((kind, MACH[v]), dict(speed=((0, .1, .1 + ramp, 99), (0, 0, .3, .3)), load=0., ta=ta, thr=a, tend=T, uh=0., reg=(*x, 2*np.pi*50), **k)) for _, kind, k in BLIND for ta, T, ramp, x in SET for v in MACH for a in ANG]
lock = lambda y: (abs(y[1][-4000:, 3]).max() < 15, (np.nonzero(np.append(True, abs(y[1][:, 3]) > 15))[0][-1])*TS)      # error below 15 deg in the last 0.5 s, and since when
E = np.array(many(jobs, lock)).reshape(3, len(SET), 2, len(ANG), 2)
for n, (name, _, _) in enumerate(BLIND):
    c = E[n, :, :, :, 0].sum(-1).astype(int); print(name + ': starts out of 24 for version 1, 2, machine alone ' + ', '.join(f'{x[0]}, {x[1]} (kp {r[0]:g}, ki {r[1]:g}, {r[2]:g} pu)' for x, r in zip(c, REG)) + f'; turbine {c[-1, 0]}, {c[-1, 1]}')
    t = [np.median(E[n, j, v, E[n, j, v, :, 0] > 0, 1]) for j in (0, -1) for v in (0, 1)]; print('   time to lock, median of the good starts: ' + ', '.join(f'{x:.2f}' for x in t) + ' s')
    lines.append(f'{name} & {c[0, 0]} & {c[0, 1]} & {c[1:4].min()}--{c[1:4].max()} & {c[-1, 0]} & {c[-1, 1]} \\\\'.replace('24--24', '24'))
rows('table_blind', lines)
y = many([((0, M1), dict(speed=((0, .1, 1.1, 99), (0, 0, .3, .3)), load=0., thr=90., tend=4., uh=0., fb_comp=0.))])[0][1]; q = end(y); print(f'one of the failed starts: speed {q[0]:.4f} pu, angle error {q[3]:.0f} deg, i_q {q[9]:.2f} pu'); val('blinda', abs(q[3]), 0); val('blindw', q[0], 3)
clock()

print('\n=== 5. error of omega_hat with a wrong resistance ===')
gen = ((.2, 30.), (.7, 60.), (.7, 120.)); y = many([((1, M1), dict(quiet, speed=1., load=-1., w0=1., wrong=(.5, 1, 1, 1), gains=M1.gains(k, wx=x))) for k, x in gen])
DR, IQ = .5*M1.m[0], M1.current(-1.).imag; f = lambda k, x, dr: -100*x/WB*k*dr                  # closed form at 1 pu, generator at rated current, error [%]
for (k, x), a in zip(gen, y):
    q = end(a[1]); print(f'rs of the observer half of the true one, k_psi {k} pu, omega_chi {x:.0f} rad/s, 1 pu, generator: omega_hat {100*(q[2]/q[0] - 1):+.2f} % (closed form {f(k, x, DR):+.2f}), {15*q[2]/q[0]:.2f} r/min at 15; with x0 {100*(q[1]/q[0] - 1):+.4f} %')
rep = np.genfromtxt(os.path.join(FIG, 'replica_speed_error.dat'), skip_header=3); EQ = (1.43 - .5)*M1.m[0]        # the error of the replica is zero with rs of the observer 1.43 times the true one
k = np.linspace(0, 1, 11); dat('speed_error', ['k', 'a', 'b', 'c'], [k] + [f(k, x, EQ) for x in (30., 60., 120.)])
print('C replica against the closed form with the drop of the inverter: ' + ', '.join(f'{x:.0f} rad/s largest difference {np.nanmax(abs(rep[:, j] - f(rep[:, 0], x, EQ))):.2f} points' for j, x in ((1, 30.), (2, 60.), (3, 120.))))
val('repmax', abs(rep[6, 3]), 1); val('reprpm', 15*(1 - abs(rep[6, 3])/100), 1); val('repdrop', .43*M1.m[0]*M1.zb*1e3, 0); val('serr', abs(f(.7, 120., DR)), 1)
clock()
write_values('values_cmp', 'psm_comparison_analysis.py')
