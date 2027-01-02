#!/usr/bin/env python3
"""Adaptive observer: data of the motor, salient machine, I-f start, test vectors. Script of the note psm_nonlinear_observer (pwr-control).

The adaptive observer of psm_observer.py on the two versions of the motor and its start with imposed current (I-f):
  version 1   low saliency (Ld/Lq 0.73), one inductance Ls = Lq is enough
  version 2   strongly salient (Lq/Ld = 2.5, same Ld), separate Ld and Lq
The start with high-frequency injection, the same for the two observers of the note, is in psm_drive.py and psm_library_analysis.py.
The script writes in figures/: values_start.tex, table_start.tex and the .dat files of the charts; in test_vectors/: inputs
and outputs of the observer, step by step, to check an implementation in C or Simulink.

Run: python3 psm_startup_analysis.py   (numpy, numba; about half a minute on four cores)
"""
import os
import time
import numpy as np
from numba import njit, prange
from psm_drive import LSB as LSB_A, run, step_machine
from psm_observer import FIG, KLR, KPSI, LDM, LQM, M1, M2, RSM, SAL, TS, WG, WI, WS, WX, Machine, dat, dead, fm, fsal, observer_data, obs_step, rate, rows, val, write_values

T_START = time.time()
os.makedirs(FIG, exist_ok=True)
VEC = os.path.join(os.path.dirname(FIG), 'test_vectors'); os.makedirs(VEC, exist_ok=True)
W1, W2 = .1, .2                                                       # from the injection to the back-EMF [pu]

print('=== 1. the motor in the two versions ===')
ZB, LB, UL = M1.zb, M1.lb, M1.ub*np.sqrt(1.5)                         # bases, line voltage [V rms] of 1 pu
for n, m in (('version 1', M1), ('version 2', M2)):
    print(f'{n}: machine alone Rs {m.rsm*1e3:.1f} mOhm, Ld {m.ldm*1e3:.2f}, Lq {m.lqm*1e3:.2f} mH ({m.ldm/m.lqm:.3f}), pu {m.rsm/ZB:.4f}, {m.ldm/LB:.3f}, {m.lqm/LB:.3f}; '
          f'from the inverter {m.rs*1e3:.1f}, {m.ld*1e3:.2f}, {m.lq*1e3:.2f} ({m.ld/m.lq:.3f}), pu {m.m[0]:.4f}, {m.m[1]:.3f}, {m.m[2]:.3f}; kp {m.gains(KPSI)[0]:.3f} pu, '
          f'ki {m.gains(KPSI)[1]:.3f}, 1/gamma {m.gains(KPSI)[2]:.3f}')
for k, x, nd in (('prat', M1.tb*M1.wm/1e3, 0), ('irms', M1.ib/np.sqrt(2), 0), ('emfll', UL, 0), ('ta', M1.ta, 2), ('klr', KLR, 0), ('sal', SAL, 1),
                 ('rsm', RSM*1e3, 1), ('ldm', LDM*1e3, 2), ('lqm', LQM*1e3, 2), ('lqxm', M2.lqm*1e3, 2), ('rsmpu', RSM/ZB, 3), ('ldmpu', LDM/LB, 2), ('lqmpu', LQM/LB, 2), ('lqxmpu', M2.lqm/LB, 2),
                 ('rsdec', RSM/KLR*1e3, 2), ('lddec', LDM/KLR*1e3, 3), ('lqdec', LQM/KLR*1e3, 3), ('rsdecpu', 100*RSM/KLR/ZB, 1), ('lddecpu', LDM/KLR/LB, 3), ('lqdecpu', LQM/KLR/LB, 3),
                 ('ratm', LDM/LQM, 2), ('ratxm', 1/SAL, 2), ('rat', M1.ld/M1.lq, 2), ('ratx', M2.ld/M2.lq, 2), ('lqx', M2.lq*1e3, 2), ('lqxpu', M2.m[2], 3),
                 ('xilim', 1/(M2.m[2] - M2.m[1]), 1), ('xilima', 1/(M1.m[2] - M1.m[1]), 1), ('xkas', 2*WS, 0), ('xkais', WS**2, 0)):
    val(k, x, nd)
g = M2.gains(KPSI); r = WI*M2.lq
for k, x, nd in (('xkp', r - M2.rs, 2), ('xki', WX*r/M2.pp, 2), ('xgamma', M2.pp*M2.phi**2/(WG*r), 2), ('xkppu', g[0], 2), ('xkipu', g[1], 2), ('xgpu', g[2], 2)):
    val(k, x, nd)


def terminals(m, i):
    """line voltage [V rms] and power factor at the terminals of the machine (without the output inductor), rated speed"""
    u = m.rsm/ZB*i + 1j*(1 + m.ldm/LB*i.real) - m.lqm/LB*i.imag
    return abs(u)*UL, (u*np.conj(i)).real/abs(u*i)


a = np.linspace(.5, 1.5, 20001); te = np.array([(1 + (M2.m[1] - M2.m[2])*M2.current(x).real)*M2.current(x).imag for x in a]); a1 = a[np.searchsorted(te, 1.)]
for n, m, i in (('a', M1, 1j), ('b', M2, 1j), ('c', M2, M2.current(a1))):
    u, pf = terminals(m, i); val('un' + n, u, 0); val('pf' + n, pf, 2)
    print(f'rated speed, i = {i.real:.3f} {i.imag:+.3f}j pu, torque {(1 + (m.m[1] - m.m[2])*i.real)*i.imag:.3f} pu: {u:.0f} V line, power factor {pf:.3f}')
val('xin', a1, 2); val('xidn', M2.current(a1).real, 2); val('xiqn', M2.current(a1).imag, 2); val('xqmax', np.sqrt((690/UL)**2 - (1 + RSM/ZB)**2), 2)
print(f'current of rated torque in version 2: {a1:.3f} pu; largest x_q with i_d = 0 and 690 V: {np.sqrt((690/UL)**2 - (1 + RSM/ZB)**2):.3f} pu')


# ---------------------------------------------------------------------------------------------------------------------
# 2. error system with a salient machine, currents held constant in the estimated frame by the current control (per unit)
# ---------------------------------------------------------------------------------------------------------------------
@njit(parallel=True)
def settle(X0, w, i, m, o, g, wb, T, h):
    res = np.zeros((len(X0), 3))
    for n in prange(len(X0)):
        x = X0[n].copy(); ts = 0.; d = 0.
        for k in range(int(T/h)):
            a = fsal(x, w, i, m, o, g, wb, -1., 1.); b = fsal(x + h/2*a, w, i, m, o, g, wb, -1., 1.)
            c = fsal(x + h/2*b, w, i, m, o, g, wb, -1., 1.); e = fsal(x + h*c, w, i, m, o, g, wb, -1., 1.)
            x = x + h/6*(a + 2*b + 2*c + e); d = abs(np.degrees(np.arctan2(np.sin(x[7]), np.cos(x[7]))))
            if d > 1. or abs(x[4]/w) > .01:
                ts = (k + 1)*h
        res[n] = (d, abs(x[4]/w), ts)
    return res


def conditions(m, w, a, two, kpsi, T):
    """runs from 360 initial conditions (angle every 15 deg, omega_hat from -1 to 2.5 omega): how many converge, longest time"""
    i = m.current(a); o = observer_data(m, two)(i); dl = m.m[1] - m.m[2]; X = []
    for d in np.radians(np.arange(-180, 180, 15)):
        for q in np.arange(-1, 2.51, .25):
            ps = (1 + dl*(i*np.exp(-1j*d)).real)*np.exp(1j*d) - o[3] - (o[1] - o[2])*i.real
            X.append([0, 0, w*ps.real, w*ps.imag, (1 - q)*w, ps.real, ps.imag, d, 0.])
    r = settle(np.array(X), w, i, m.m, o, m.gains(kpsi), m.wb, T, 5e-4); ok = (r[:, 0] < 1) & (r[:, 1] < .01)
    return ok.sum(), len(ok), r[ok, 2].max() if ok.any() else np.nan


print('\n=== 2. salient machine: eigenvalues and initial conditions ===')
LOW = Machine(LDM, 4*LDM, salient=True)                               # Ld/Lq = 0.25, lowest ratio quoted by Andreescu et al.
LIST = (('a', 'Ld/Lq 0.73', M1), ('b', 'Ld/Lq 0.40', M2), ('c', 'Ld/Lq 0.25', LOW))
for _, n, m in LIST:
    for two in (False, True):
        print(f'{n}, ' + ('two inductances' if two else 'Ls = Lq') + ', worst rate for i = -1, 0, 1 pu: ' + ', '.join(
            f'{w} pu {min(rate(m, w, a, two, KPSI) for a in (-1., 1e-6, 1.)):.2f}' for w in (.01, .02, .03, .05, .1, .2, .5, 1.)))
we = np.geomspace(.01, 1, 41)                                         # speed [pu]
cols = [np.array([min(rate(m, w, a, two, KPSI) for a in (-1., 1.)) for w in we]) for two, ll in ((False, LIST), (True, LIST)) for _, _, m in ll]
with open(os.path.join(FIG, 'salient.dat'), 'w') as f:                # a b c one inductance, d e f two; nan where the loop is unstable
    f.write('w a b c d e f\n' + ''.join(f'{w:.5g} ' + ' '.join(f'{c[n]:.5g}' if c[n] > 0 else 'nan' for c in cols) + '\n' for n, w in enumerate(we)))
for (k, n, _), c in zip(LIST, cols):
    lo = we[c < 0].max() if (c < 0).any() else 0.
    print(f'one inductance, {n}: unstable up to {lo:.3f} pu'); val('xlow' + k, lo, 2)
for v, m, w, T, n in ((1, M1, .1, 7., 'yicb'), (1, M1, 1., 1.5, 'yicd'), (2, M2, .05, 18., 'xica'), (2, M2, .1, 5., 'xicb'), (2, M2, .3, 1.5, 'xicc'), (2, M2, 1., 1.5, 'xicd')):
    c = {(two, a): conditions(m, w, a, two, KPSI, T) for two in (False, True) for a in (-1., 1.)}
    print(f'version {v}, {w} pu: ' + ', '.join(f"{'Ld-Lq' if t else 'Ls'} i {a:+.0f} pu {x[0]} of {x[1]} (up to {x[2]:.2f} s)" for (t, a), x in c.items()))
    for (t, a), x in c.items():
        val(n + 'st'[t] + 'mp'[a > 0], str(x[0]))
    val(n + 't', max(c[True, a][2] for a in (-1., 1.)), 1)

print('\n=== 3. hybrid loop: weight c of the EMF angle, 1 - c of the injection ===')
CS, WSP = (0., .25, .5, .75, .9, 1.), (0., .01, .02, .05, .1, .15, .2, .3)
H = np.array([[min(rate(M2, w, a, True, KPSI, c) for a in (-1., 1e-6, 1.)) for w in WSP] for c in CS])
for c, l in zip(CS, H):
    print(f'c {c:.2f}: ' + ' '.join(f'{x:7.2f}' for x in l))
val('hstop', H[0, 0], 0); val('hmin', min(H[k, j] for k in range(4) for j in range(len(WSP))), 1)
line = [(min(rate(M2, w, a, True, KPSI, min(1., max(0., (w - W1)/(W2 - W1))), min(1., max(0., (.4 - w)/.2))) for a in (-1., 1e-6, 1.)), w) for w in np.arange(0, 1.001, .02)]
print(f'along the handover line, with the faded term: smallest rate {min(line)[0]:.2f} 1/s at {min(line)[1]:.2f} pu; up to 0.2 pu {min(l for l in line if l[1] <= .2)[0]:.1f}')
val('hline', min(line)[0], 1); val('hlinelow', min(l for l in line if l[1] <= .2)[0], 0)
for two in (False, True):
    ln1 = min((min(rate(M1, w, a, two, KPSI, 1., min(1., max(0., (.4 - w)/.2))) for a in (-1., 1e-6, 1.)), w) for w in np.arange(.1, 1.001, .02))
    print(f"version 1 with the faded term, {'two inductances' if two else 'Ls = Lq'}, from 0.1 pu up: smallest rate {ln1[0]:.2f} 1/s at {ln1[1]:.2f} pu"); val('gline' + 'ab'[two], ln1[0], 1)


# ---------------------------------------------------------------------------------------------------------------------
# 4. I-f start: machine with inertia, inverter with one period of delay and dead time, current and speed control
# ---------------------------------------------------------------------------------------------------------------------
@njit
def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


LSB = LSB_A/M1.ib                                                     # step of the current acquisition [pu]


@njit
def measure(i, noise):
    x = (i + noise*(np.random.normal() + 1j*np.random.normal()))/LSB
    return LSB*(np.round(x.real) + 1j*np.round(x.imag))


@njit
def start_if(m, o, g, wb, Ta, T, p, dv, noise, thr, tl, tend, seed):
    """version 1, I-f start. p: current, alignment time, ramp, release speed of the observer, holding speed, damping [s], final speed,
    its ramp, speed control kp and ki, current limit, bandwidth of the current control; thr: initial rotor angle; tl: friction torque"""
    I, tal, acc, won, whold, kth, wend, accend, kpw, kiw, imax, wcc = p
    np.random.seed(seed); N = int(tend/T); out = np.zeros((N, 8)); rec = np.zeros((N, 15)); tho = -1.
    i = 0j; th = thr; w = 0.; us = 0j; xI = 0j; thI = 0.; thc = 0.; s = (0., 0., 0j, o[3] + 0j, 0j, 0.)
    run = False; tm = 0.; idr = 0.; xw = 0.; wr = 0.; kd, kq, kic = wcc/wb*o[1], wcc/wb*o[2], wcc*o[0]
    for n in range(N):
        t = n*T; isab = measure(i*np.exp(1j*th), noise)
        wI = min(whold, max(0., (t - tal)*acc)); c = 1. if run or wI >= won else 0.; ds = wrap(thc - s[0]); th0 = s[0]
        rec[n] = (isab.real, isab.imag, us.real, us.imag, ds, c, s[0], s[1], s[2].real, s[2].imag, s[3].real, s[3].imag, s[4].real, s[4].imag, s[5])
        s, _, w0, ep = obs_step(s, isab, us, o, g, wb, T, 3., ds, c); wf = s[1] + s[5]/wb
        if not run:                                                   # current vector imposed, damped with the speed of the observer
            thc = thI - kth*(s[1] - wI)*wb; thI += wI*wb*T; fr, wfr, ref, ff = thc, wI, I*min(1., t/.2) + 0j, 0j
            a = ep if s[1] >= 0 else -ep
            ok = c > 0 and abs(abs(ep)/max(abs(s[1]), 1e-3) - o[3]) < .25 and abs(wf - wI) < .03 and abs(np.arctan2(a.imag, a.real)) < .05
            tm = tm + T if ok else 0.
            if tm > .3:                                               # handover: references and integrators turned into the frame of the observer
                run = True; tho = t; r = np.exp(1j*(fr - th0)); ref = ref*r; xI = xI*r; idr = ref.real; xw = ref.imag; wr = wf; fr = th0; wfr = w0
        else:
            wr = min(wend, wr + accend*T); ew = wr - wf; iqr = kpw*ew + xw
            if abs(iqr) < imax:
                xw += kiw*T*ew
            idr -= idr*T/.1; fr, wfr, ref, ff = th0, w0, idr + 1j*max(-imax, min(imax, iqr)), 1j*wf*o[3]
        ic = isab*np.exp(-1j*fr); ec = ref - ic; xI += kic*T*ec
        un = (kd*ec.real + 1j*kq*ec.imag + xI + 1j*wfr*(o[1]*ic.real + 1j*o[2]*ic.imag) + ff)*np.exp(1j*(fr + 1.5*wfr*wb*T))
        out[n] = (t, wr if run else wI, w, wf, np.degrees(wrap(th - th0)), np.degrees(wrap(fr - th)), (m[3] + (m[1] - m[2])*i.real)*i.imag, c)
        i, th, w = step_machine(i, th, w, dead(us, isab, dv), tl*max(-1., min(1., w/.01)), m, wb, Ta, T); us = un
    return out, rec, tho


IFP = dict(cur=.7, tal=1., acc=.2, won=.15, whold=.2, kth=.06, wend=1., accend=.4, kpw=2., kiw=4., imax=1.2, wcc=WI)
O1 = (M1.m[0], M1.m[2], M1.m[2], 1.)


def run_if(thr=150., m=M1.m, dv=.1, noise=.003, tl=.3, ta=M1.ta, seed=1, tend=6.5, **k):
    return start_if(m, O1, M1.gains(KPSI), M1.wb, ta, TS, tuple(float(x) for x in {**IFP, **k}.values()), dv*M1.dt, noise, np.radians(thr), tl, tend, seed)


def sum_if(r):
    o, _, tho = r
    if tho < 0:
        return None
    a = o[o[:, 0] > tho]; return tho, abs(a[:, 4]).max(), 100*abs(a[:, 3] - a[:, 2]).max(), abs(a[-1, 2] - 1)


print('\n=== 4. I-f start, version 1 ===')
r1 = run_if(); o1 = r1[0]; print('handover %.2f s, then largest angle error %.1f deg, speed error %.2f %%, end error %.4f' % sum_if(r1))
ANG = np.arange(-180, 180, 15.); m1 = M1.m
worst = lambda f, rr: tuple(max(f(r)[k] for r in rr) for k in range(len(f(rr[0]))))
CASES = (('caso di riferimento', r1), ('24 posizioni iniziali del rotore (valore peggiore)', [run_if(t) for t in ANG]), ('tempo morto non compensato', run_if(dv=1.)),
         ('$R_s$ della macchina $+\\SI{50}{\\percent}$', run_if(m=(1.5*m1[0], *m1[1:]))), ('$L_d$ $+\\SI{10}{\\percent}$ e $L_q$ $-\\SI{10}{\\percent}$', run_if(m=(m1[0], 1.1*m1[1], .9*m1[2], 1.))),
         ('$\\varphi_m$ della macchina $-\\SI{5}{\\percent}$', run_if(m=(*m1[:3], .95))), ('rumore di corrente triplo, \\SI{1}{\\percent}', run_if(noise=.01)),
         ('corrente imposta \\SI{0.5}{\\pu}', run_if(cur=.5)), ('attrito \\SI{0.5}{\\pu}', run_if(tl=.5)), ('inerzia doppia', run_if(ta=2*M1.ta)))
lines = []
for name, a in CASES:
    x = worst(sum_if, a) if isinstance(a, list) else sum_if(a); print(f'{name}: handover {x[0]:.2f} s, angle {x[1]:.1f} deg, speed {x[2]:.1f} %, end {x[3]:.3f}')
    lines.append(f'{name} & {fm(x[0], 1)} & {fm(x[1], 1)} & {fm(x[2], 1)} \\\\')
rows('table_start', lines)
for n, kth in (('ifdamp', IFP['kth']), ('ifnod', 0.)):                 # with and without damping: three friction torques, 12 rotor positions
    r = [sum_if(run_if(t, tl=tl, kth=kth)) for tl in (.02, .1, .3) for t in ANG[::2]]; ok = [x for x in r if x]
    print(f'damping {kth} s: {len(ok)} of {len(r)} runs hand over, latest at {max(x[0] for x in ok):.2f} s, largest angle error {max(x[1] for x in ok):.1f} deg'); val(n, max(x[0] for x in ok), 1)
KTH = lambda ta, z=.5: 2*z*np.sqrt(ta/(M1.wb*IFP['cur']))              # damping time of the imposed vector for a damping factor z [s]
print(f'I-f, rule of the damping time at Ta {M1.ta:.2f} s: {KTH(M1.ta):.3f} s'); val('kthr', KTH(M1.ta), 2); val('ifacct', IFP['acc']*M1.ta, 2)
for n, k, acc in (('j', 10., .02), ('jx', 10., .2)):                   # ten times the inertia, ramp slower in proportion or not
    x = sum_if(run_if(ta=k*M1.ta, acc=acc, kth=KTH(k*M1.ta), kpw=20., accend=.04, tend=34.))
    print(f'I-f, inertia x{k:.0f}, ramp {acc} pu/s, damping time {KTH(k*M1.ta):.2f} s: ' + ('no handover' if x is None else 'handover %.2f s, then angle %.1f deg, speed %.2f %%, end error %.4f' % x))
    if x:
        val('if' + n + 'ho', x[0], 1); val('if' + n + 'ang', x[1], 1); val('if' + n + 'spd', x[2], 1)
val('kthj', KTH(10*M1.ta), 2)
val('ifho', r1[2], 1); val('ifang', sum_if(r1)[1], 1); val('ifspd', sum_if(r1)[2], 1)
q = o1[::400]; dat('if', ['t', 'r', 'w', 'wh', 'd', 'l'], q[:, :6].T)
val('iflmax', o1[(o1[:, 0] > 1.) & (o1[:, 0] < r1[2]), 5].max(), 0)

print('\n=== 5. test vectors ===')
e32 = 0.
REC2 = run(1, M2, tend=3.2, speed=((0, 1.2, 2.2, 9), (0, 0, .3, .3)), load=((0, .9, .95, 9), (0, 0, 1, 1)), full=True)[2]      # start with injection
HEAD = 'block,n,i_alpha,i_beta,u_alpha,u_beta,delta_s,c,theta0,omega_hat,id_hat,iq_hat,psid_hat,psiq_hat,chid_hat,chiq_hat,x0'
for name, m, o, g, rec, t0 in (('version_1_low_saliency', M1, O1, M1.gains(KPSI), r1[1], (1.74, 3.3)), ('version_2_salient', M2, M2.m, M2.gains(KPSI, ws=WS), REC2, (1.7, 2.))):
    f = os.path.join(VEC, name + '.dat')
    with open(f, 'w') as h:
        h.write('# observer of the note psm_nonlinear_observer, function obs_step of psm_observer.py, ver = 3; per unit, x0 in rad/s, theta0 in rad\n'
                '# row n: inputs of step n and state before it; the state after step n is the one of row n + 1 (no step across blocks)\n'
                f'# wb = {m.wb:.15g} rad/s, T = {TS:.15g} s\n# rs, ld, lq, psi_m = ' + ', '.join(f'{x:.15g}' for x in o) + '\n'
                '# kp, ki, 1/gamma, k_psi [pu], kA, kAs [1/s], kAi, kAis [1/s^2] = ' + ', '.join(f'{g[k]:.15g}' for k in (0, 1, 2, 3, 4, 6, 5, 7)) + '\n' + HEAD + '\n')
        for b, t in enumerate(t0):
            for n in range(201):
                h.write(f'{b + 1},{n},' + ','.join(f'{x:.15g}' for x in rec[int(round(t/TS)) + n]) + '\n')
    d = np.loadtxt(f, delimiter=',', skiprows=6); err = 0.
    for b in (1, 2):
        v = d[d[:, 0] == b][:, 2:]
        s = (v[0, 6], v[0, 7], complex(*v[0, 8:10]), complex(*v[0, 10:12]), complex(*v[0, 12:14]), v[0, 14])
        for n in range(200):
            s, _, _, _ = obs_step(s, complex(*v[n, :2]), complex(*v[n, 2:4]), o, g, m.wb, TS, 3., v[n, 4], v[n, 5])
        err = max(err, *(abs(x - y) for x, y in zip((s[0], s[1], s[2].real, s[2].imag, s[3].real, s[3].imag, s[4].real, s[4].imag, s[5]), v[200, 6:15])))
        F, C = np.float32, np.complex64                               # the same 200 steps in single precision
        s = (F(v[0, 6]), F(v[0, 7]), *(C(complex(*v[0, k:k + 2])) for k in (8, 10, 12)), F(v[0, 14]))
        for n in range(200):
            s, _, _, _ = obs_step.py_func(s, C(complex(*v[n, :2])), C(complex(*v[n, 2:4])), tuple(map(F, o)), tuple(map(F, g)), F(m.wb), F(TS), F(3.), F(v[n, 4]), F(v[n, 5]))
        e32 = max(e32, *(abs(float(x) - y) for x, y in zip((s[0], s[1], s[2].real, s[2].imag, s[3].real, s[3].imag, s[4].real, s[4].imag, s[5]), v[200, 6:15])))
    print(f'{name}: {os.path.getsize(f)/1e3:.0f} kB, state after 200 steps from the file against the run, largest difference {err:.1e}; c from {d[:, 7].min():.2f} to {d[:, 7].max():.2f}, '
          f'omega_hat from {d[:, 9].min():.3f} to {d[:, 9].max():.3f}')
print(f'single precision: largest difference after 200 steps {e32:.1e}')

write_values('values_start', 'psm_startup_analysis.py')
print(f'\n{time.time() - T_START:.0f} s')
