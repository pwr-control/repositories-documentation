#!/usr/bin/env python3
"""Companion script of the note psm_nonlinear_observer (pwr-control, repositories-documentation), rev. 00, second part.

Two versions of the observer of psm_observer.py and their start from standstill, on the same motor:
  version 1   low saliency (Ld/Lq 0.73), one inductance Ls = Lq, I-f start
  version 2   strongly salient (Lq/Ld = 2.5, same Ld), separate Ld and Lq, start with high-frequency injection
The script writes in figures/: values_start.tex, table_start.tex and the .dat files of the charts; in test_vectors/: inputs
and outputs of the observer, step by step, to check an implementation in C or Simulink.

Run: python3 psm_startup_analysis.py   (numpy, numba; less than a minute on four cores)
"""
import os
import time
import numpy as np
from numba import njit, prange
from psm_observer import (FIG, KLR, LDM, LF, LQM, M1, M2, RSM, SAL, TS, WA, WG, WI, WX, Machine, dat, dead, didt, obs_step, rows, val, write_values)

T_START = time.time()
os.makedirs(FIG, exist_ok=True)
VEC = os.path.join(os.path.dirname(FIG), 'test_vectors'); os.makedirs(VEC, exist_ok=True)
WS = 60.                                                              # natural frequency of the alignment loop on the injection [rad/s]
KPSI = .2                                                             # k_psi [pu]
W1, W2 = .1, .2                                                       # handover speeds of version 2 [pu]
UH, NH = .4, 16                                                       # injected voltage [pu], samples per period (500 Hz)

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
@njit
def fsal(x, w, i, m, o, g, wb, ver, c):
    """x: e_d e_q chi~_d chi~_q w~ psi~_d psi~_q delta x0 [pu], time in seconds; c: weight of the EMF angle, 1 - c: of the injection;
    ver: weight of the term -omega_hat*xi, negative: faded out between 0.2 and 0.4 pu of omega_hat"""
    rs, ld, lq, ph = m; _, lod, loq, pho = o; kp, ki, gi, kpsi, kA, kAi, kAs, kAis = g
    e, ch, wt, ps, d, x0 = x[0] + 1j*x[1], x[2] + 1j*x[3], x[4], x[5] + 1j*x[6], x[7], x[8]
    wh = w - wt; ver = ver if ver >= 0 else min(1., max(0., (.4 - abs(wh))/.2)); ir = i*np.exp(-1j*d); pa = (ph + (ld - lq)*ir.real)*np.exp(1j*d); psi = lq*i + pa      # machine turned by delta
    psih = psi - ps; chh = w*ps - ch; ih = i - e; v = (wh*(psih - loq*i) + chh)*(1. if wh >= 0 else -1.)
    da = c*np.arctan2(v.imag, v.real); ds = (1 - c)*.5*np.sin(2*d); w0 = wh + (kA*da + kAs*ds)/wb + x0; dd = w - w0
    u = (ld - lq)*dd*ir.imag*np.exp(1j*d) + 1j*dd*pa + rs*i + 1j*w0*psi                                 # voltage that keeps i constant
    xi = -kpsi*(psih - (pho + lod*i.real + 1j*loq*i.imag))
    q = rs*e + kp*e - 1j*(wh*psih + chh) + u - rs*i + (w0 - wh)*(lod*i.imag - 1j*loq*i.real)
    dps = -1j*w0*ps - xi; dchh = -1j*w0*chh + c*(1j*ki*e - ver*wh*xi) - (1 - c)*kpsi*chh; dch = w*dps - dchh
    dw = -gi*((psih.imag - lod*i.imag)*e.real - (psih.real - loq*i.real)*e.imag)
    return wb*np.array([-q.real/lod, -q.imag/loq, dch.real, dch.imag, dw, dps.real, dps.imag, dd, (kAi*da + kAis*ds)/wb**2])


def observer_data(m, two):
    """rs, ld, lq, phi_m of the observer: two inductances, or one (Ls = Lq) with the magnitude of the active flux at the present i_d"""
    return lambda i: m.m if two else (m.m[0], m.m[2], m.m[2], 1 + (m.m[1] - m.m[2])*i.real)


def jac(m, w, i, two, kpsi, c=1., ver=1.):
    o = observer_data(m, two)(i); g = m.gains(kpsi, ws=WS); h = 1e-6
    return np.column_stack([(fsal(h*v, w, i, m.m, o, g, m.wb, ver, c) - fsal(-h*v, w, i, m.m, o, g, m.wb, ver, c))/(2*h) for v in np.eye(9)])


def rate(m, w, a, two, kpsi, c=1., ver=1.):
    """-max Re(lambda) [1/s] with the current a (pu, with sign)"""
    return -np.linalg.eigvals(jac(m, w, m.current(a), two, kpsi, c, ver)).real.max()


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
# 4. start from standstill: machine with inertia, inverter with one period of delay and dead time, current and speed control
# ---------------------------------------------------------------------------------------------------------------------
@njit
def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


LSB = 1049.835/2**11/M1.ib                                            # step of the 12-bit current acquisition of inv_psm [pu]


@njit
def measure(i, noise):
    x = (i + noise*(np.random.normal() + 1j*np.random.normal()))/LSB
    return LSB*(np.round(x.real) + 1j*np.round(x.imag))


@njit
def step_machine(i, th, w, ud, tl, m, wb, Ta, T):
    """one sampling period, four midpoint steps; i: current in the rotor frame, th [rad] and w [pu]: angle and speed of the rotor"""
    h = T/4; _, ld, lq, ph = m
    for _ in range(4):
        im = i + h/2*didt(i, ud*np.exp(-1j*th), w, m, wb); w2 = w + h*((ph + (ld - lq)*im.real)*im.imag - tl)/Ta; wm = .5*(w + w2)
        i = i + h*didt(im, ud*np.exp(-1j*(th + h/2*wm*wb)), wm, m, wb); th += h*wm*wb; w = w2
    return i, th, w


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


@njit
def start_hf(m, o, g, wb, Ta, T, p, dv, noise, thr, W, TL, seed):
    """version 2, injection on the estimated d axis. p: voltage, samples per period, time, length and current of the polarity pulse,
    handover speeds, speed control kp and ki, current limit, bandwidth of the current control; W, TL: speed reference, load torque"""
    Uh, nh, tpol, tpu, ipol, w1, w2, kpw, kiw, imax, wcc = p; nh = int(nh)
    np.random.seed(seed); N = len(W); out = np.zeros((N, 8)); rec = np.zeros((N, 15)); flip = 0.
    i = 0j; th = thr; w = 0.; us = 0j; xI = 0j; s = (0., 0., 0j, o[3] + 0j, 0j, 0.); xw = 0.; pol = False; c = 0.; hf = 1.
    kd, kq, kic = wcc/wb*o[1], wcc/wb*o[2], wcc*o[0]; dl = o[2] - o[1]
    a = 2*np.pi/nh; Ks = Uh*wb*T/(2*np.sin(a/2))*(1/o[1] - 1/o[2])    # i_q of the injection: Ks/2 sin(2 delta) sin(a (n - 1.5))
    bi = np.zeros(nh, np.complex128); be = np.zeros(nh); si = 0j; se = 0.
    for n in range(N):
        t = n*T; isab = measure(i*np.exp(1j*th), noise); th0 = s[0]
        idq = isab*np.exp(-1j*th0); q = n % nh; si += idq - bi[q]; bi[q] = idq                       # moving average over one period
        e = 2*(idq.imag - si.imag/nh)*np.sin(a*(n - 1.5)); se += e - be[q]; be[q] = e
        ds = max(-.5, min(.5, se/nh/Ks/max(hf, .2)))
        rec[n] = (isab.real, isab.imag, us.real, us.imag, ds, c, s[0], s[1], s[2].real, s[2].imag, s[3].real, s[3].imag, s[4].real, s[4].imag, s[5])
        s, _, w0, _ = obs_step(s, isab, us, o, g, wb, T, 3., ds, c); wf = s[1] + s[5]/wb
        if not pol and t >= tpol + tpu + .05:                         # polarity: the EMF speed against the speed of the injection
            pol = True
            if s[1]*wf < 0:
                flip = 1.; s = (s[0] + np.pi, wf, -s[2], s[3], 0j, 0.); xI = -xI; bi = -bi; si = -si; be = -be; se = -se; idq = -idq; th0 += np.pi
        c = min(1., max(0., (abs(wf) - w1)/(w2 - w1))) if pol else 0.
        hf = min(1., hf + T/.02) if abs(wf) < 1.1*w2 else max(0., hf - T/.02)
        if not pol:
            ref = 1j*ipol if tpol <= t < tpol + tpu else 0j
        else:
            ew = W[n] - wf; ist = kpw*ew + xw
            if abs(ist) < imax:
                xw += kiw*T*ew
            ist = max(-imax, min(imax, ist)); idr = (o[3] - np.sqrt(o[3]**2 + 8*(dl*ist)**2))/(4*dl); ref = idr + 1j*np.sign(ist)*np.sqrt(ist*ist - idr*idr)
        fb = (1 - hf)*idq + hf*si/nh; ec = ref - fb; xI += kic*T*ec
        un = (kd*ec.real + 1j*kq*ec.imag + xI + 1j*w0*(o[1]*fb.real + 1j*o[2]*fb.imag) + 1j*wf*o[3] + hf*Uh*np.cos(a*n))*np.exp(1j*(th0 + 1.5*w0*wb*T))
        out[n] = (t, W[n], w, wf, np.degrees(wrap(th - th0)), (m[3] + (m[1] - m[2])*i.real)*i.imag, c, abs(un))
        i, th, w = step_machine(i, th, w, dead(us, isab, dv), TL[n], m, wb, Ta, T); us = un
    return out, rec, flip


IFP = dict(cur=.7, tal=1., acc=.2, won=.15, whold=.2, kth=.06, wend=1., accend=.4, kpw=2., kiw=4., imax=1.2, wcc=WI)
HFP = dict(uh=UH, nh=NH, tpol=.1, tpu=.03, ipol=.5, w1=W1, w2=W2, kpw=5., kiw=30., imax=1.35, wcc=2*np.pi*50)
O1 = (M1.m[0], M1.m[2], M1.m[2], 1.)
HT = np.arange(int(6.5/TS))*TS
HW = np.interp(HT, (0, 1.5, 2.5, 3.5, 5.5, 6.5), (0, 0, .3, .3, -.3, -.3)); HL = np.where(HT < .5, 0., 1.)


def run_if(thr=150., m=M1.m, dv=.1, noise=.003, tl=.3, ta=M1.ta, seed=1, tend=6.5, **k):
    return start_if(m, O1, M1.gains(KPSI), M1.wb, ta, TS, tuple(float(x) for x in {**IFP, **k}.values()), dv*M1.dt, noise, np.radians(thr), tl, tend, seed)


def run_hf(thr=120., m=None, mo=M2, dv=.1, noise=.003, ta=M2.ta, seed=1, **k):
    """m: real parameters of the machine (default: those of the observer mo)"""
    return start_hf(m or mo.m, mo.m, mo.gains(KPSI, ws=WS), mo.wb, ta, TS, tuple(float(x) for x in {**HFP, **k}.values()), dv*mo.dt, noise, np.radians(thr), HW, HL, seed)


def sum_if(r):
    o, _, tho = r
    if tho < 0:
        return None
    a = o[o[:, 0] > tho]; return tho, abs(a[:, 4]).max(), 100*abs(a[:, 3] - a[:, 2]).max(), abs(a[-1, 2] - 1)


def sum_hf(r):
    a = r[0][r[0][:, 0] > .3]; return abs(a[:, 4]).max(), 100*abs(a[:, 3] - a[:, 2]).max(), abs(a[-1, 2] + .3)


print('\n=== 4. start from standstill ===')
r1 = run_if(); o1 = r1[0]; print('I-f, version 1: handover %.2f s, then largest angle error %.1f deg, speed error %.2f %%, end error %.4f' % sum_if(r1))
r2 = run_hf(); o2 = r2[0]; print('injection, version 2: polarity turned %d, from 0.3 s largest angle error %.1f deg, speed error %.2f %%, end error %.4f' % (r2[2], *sum_hf(r2)))
fm = lambda x, n: '\\num{' + val('tmp', x, n) + '}'
ANG = np.arange(-180, 180, 15.)
I1, I2 = [run_if(t) for t in ANG], [run_hf(t) for t in ANG]
worst = lambda f, rr: tuple(max(f(r)[k] for r in rr) for k in range(len(f(rr[0]))))
m1, m2 = M1.m, M2.m
CASES = (('caso di riferimento', r1, r2), ('24 posizioni iniziali del rotore (valore peggiore)', I1, I2),
         ('tempo morto non compensato', run_if(dv=1.), run_hf(dv=1.)),
         ('$R_s$ della macchina $+\\SI{50}{\\percent}$', run_if(m=(1.5*m1[0], *m1[1:])), run_hf(m=(1.5*m2[0], *m2[1:]))),
         ('$L_d$ $+\\SI{10}{\\percent}$ e $L_q$ $-\\SI{10}{\\percent}$', run_if(m=(m1[0], 1.1*m1[1], .9*m1[2], 1.)), run_hf(m=(m2[0], 1.1*m2[1], .9*m2[2], 1.))),
         ('$\\varphi_m$ della macchina $-\\SI{5}{\\percent}$', run_if(m=(*m1[:3], .95)), run_hf(m=(*m2[:3], .95))),
         ('rumore di corrente triplo, \\SI{1}{\\percent}', run_if(noise=.01), run_hf(noise=.01)),
         ('corrente \\SI{0.5}{\\pu} (I-f); tensione iniettata dimezzata (HF)', run_if(cur=.5), run_hf(uh=UH/2)),
         ('attrito \\SI{0.5}{\\pu} (I-f); inerzia dimezzata (HF)', run_if(tl=.5), run_hf(ta=.5*M2.ta)),
         ('inerzia doppia', run_if(ta=2*M1.ta), run_hf(ta=2*M2.ta)))
lines = []
for name, a, b in CASES:
    x = worst(sum_if, a) if isinstance(a, list) else sum_if(a); y = worst(sum_hf, b) if isinstance(b, list) else sum_hf(b)
    print(f'{name}: I-f handover {x[0]:.2f} s, angle {x[1]:.1f} deg, speed {x[2]:.1f} %, end {x[3]:.3f}; injection angle {y[0]:.1f} deg, speed {y[1]:.1f} %, end {y[2]:.3f}')
    lines.append(f'{name} & {fm(x[0], 1)} & {fm(x[1], 1)} & {fm(x[2], 1)} & {fm(y[0], 1)} & {fm(y[1], 1)} \\\\')
rows('table_start', lines)
for n, kth in (('ifdamp', IFP['kth']), ('ifnod', 0.)):                 # with and without damping: three friction torques, 12 rotor positions
    r = [sum_if(run_if(t, tl=tl, kth=kth)) for tl in (.02, .1, .3) for t in ANG[::2]]; ok = [x for x in r if x]
    print(f'I-f, damping {kth} s: {len(ok)} of {len(r)} runs hand over, latest at {max(x[0] for x in ok):.2f} s, largest angle error {max(x[1] for x in ok):.1f} deg'); val(n, max(x[0] for x in ok), 1)
KTH = lambda ta, z=.5: 2*z*np.sqrt(ta/(M1.wb*IFP['cur']))              # damping time of the imposed vector for a damping factor z [s]
print(f'I-f, rule of the damping time at Ta {M1.ta:.2f} s: {KTH(M1.ta):.3f} s'); val('kthr', KTH(M1.ta), 2); val('ifacct', IFP['acc']*M1.ta, 2)
for n, k, acc in (('j', 10., .02), ('jx', 10., .2)):                   # ten times the inertia, ramp slower in proportion or not
    x = sum_if(run_if(ta=k*M1.ta, acc=acc, kth=KTH(k*M1.ta), kpw=20., accend=.04, tend=34.))
    print(f'I-f, inertia x{k:.0f}, ramp {acc} pu/s, damping time {KTH(k*M1.ta):.2f} s: ' + ('no handover' if x is None else 'handover %.2f s, then angle %.1f deg, speed %.2f %%, end error %.4f' % x))
    if x:
        val('if' + n + 'ho', x[0], 1); val('if' + n + 'ang', x[1], 1); val('if' + n + 'spd', x[2], 1)
val('kthj', KTH(10*M1.ta), 2)
val('ifho', r1[2], 1); val('ifang', sum_if(r1)[1], 1); val('ifspd', sum_if(r1)[2], 1); val('hfang', sum_hf(r2)[0], 1); val('hfspd', sum_hf(r2)[1], 1)
q = o1[::400]; dat('if', ['t', 'r', 'w', 'wh', 'd', 'l'], q[:, :6].T)
q = o1[(o1[:, 0] > r1[2])]; val('iflmax', o1[(o1[:, 0] > 1.) & (o1[:, 0] < r1[2]), 5].max(), 0)
q = o2[::400]; dat('hf', ['t', 'r', 'w', 'wh', 'd', 'te', 'c'], q[:, :7].T)
q = o2[(o2[:, 0] < .3)][::20]; dat('hf0', ['t', 'd', 'w', 'wf'], [1e3*q[:, 0], q[:, 4], q[:, 2], q[:, 3]])
val('hfturn', abs(np.trapezoid(o2[o2[:, 0] < .3][:, 2], o2[o2[:, 0] < .3][:, 0]))*M2.wb/np.pi*180/M2.pp, 1)
val('hfturne', abs(np.trapezoid(o2[o2[:, 0] < .3][:, 2], o2[o2[:, 0] < .3][:, 0]))*M2.wb/np.pi*180, 0)
val('hfdip', 100*abs(o2[(o2[:, 0] > .5) & (o2[:, 0] < 1.5), 2]).max(), 0)
hfc = lambda m, uh: (uh*m.wb*TS/(2*np.sin(np.pi/NH))/m.m[1]*m.ib, uh*m.wb*TS/(2*np.sin(np.pi/NH))*(1/m.m[1] - 1/m.m[2])/2*m.ib)   # i_d and i_q/sin(2 delta) [A]
M85, M95 = [Machine(x*M1.lq - LF, LQM) for x in (.85, .95)]           # Ld/Lq = 0.85 and 0.95 seen from the inverter
for n, m, uh in (('m', M2, UH), ('a', M1, .6), ('b', M85, .8), ('c', M95, .8)):
    d, q = hfc(m, uh); x = worst(sum_hf, [run_hf(t, mo=m, uh=uh) for t in ANG[::2]])
    print(f'injection, Ld/Lq {m.ld/m.lq:.2f}, {uh*m.ub:.0f} V: i_d {d:.1f} A, i_q {q:.2f} A sin(2 delta), {q*np.sin(np.radians(2)):.3f} A per degree; worst of 12 positions: '
          f'angle {x[0]:.1f} deg, speed {x[1]:.1f} %, end {x[2]:.3f}')
    for k, y, nd in (('v', uh*m.ub, 0), ('d', d, 0), ('q', q, 1), ('deg', q*np.sin(np.radians(2)), 2), ('ang', x[0], 1)):
        val('hf' + n + k, y, nd)
val('lsb', LSB*M1.ib, 2)

print('\n=== 5. test vectors ===')
e32 = 0.
HEAD = 'block,n,i_alpha,i_beta,u_alpha,u_beta,delta_s,c,theta0,omega_hat,id_hat,iq_hat,psid_hat,psiq_hat,chid_hat,chiq_hat,x0'
for name, m, o, g, rec, t0 in (('version_1_low_saliency', M1, O1, M1.gains(KPSI), r1[1], (1.74, 3.3)), ('version_2_salient', M2, M2.m, M2.gains(KPSI, ws=WS), r2[1], (2., 2.7))):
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
