#!/usr/bin/env python3
"""Companion script of the note psm_nonlinear_observer (pwr-control, repositories-documentation), rev. 00.

Adaptive observer of stator current, stator flux and speed of a PMSM: equations of equazioni7.tex, that is eq. (2.40) of the
PhD thesis of G. Cignali (Bologna, 2013), and check of its asymptotic stability. Example: one three-phase system of
the 1.1 MNm, 15 rpm motor whose data are in psm_observer.py. The script computes the numbers and the curves of the
first part of the note (the second part, salient machine and start from standstill, is in psm_startup_analysis.py) and
writes them in figures/:

  values.tex      numbers printed in the note with \\val{name}
  table_*.tex     rows of the tables
  *.dat           data of the charts, drawn by pgfplots in the note

Three versions of the observer with flux correction (k_psi > 0), all with the sign of the speed law of the thesis (2.12):
  A   frame aligned with the angle of psi_hat - Ls*i
  B   frame aligned with the angle of psi_hat + chi_hat/omega_hat - Ls*i, eq. (2.22), (2.23) and (2.45) of the thesis
  C   as B, with the term -omega_hat*xi added to the chi equation (proposed in the note)
  D   as C, with the term faded out between 0.2 and 0.4 pu of estimated speed ("C sfumata" in the note)

Run: python3 psm_nonlinear_observer_analysis.py   (numpy, scipy, numba; about half a minute on four cores)
"""
import os
import time
import numpy as np
from numba import njit, prange
from scipy.optimize import brentq
from psm_observer import (FIG, M1, KA, KAI, TS, WA, WG, WI, WX, dat, dead, didt, obs_step, rows, val, write_values)

T_START = time.time()
os.makedirs(FIG, exist_ok=True)
RNG = np.random.default_rng(1)
A, B, C, D = 0., 1., 2., 3.                                           # 1 + c up to 2: as B, with the term -c*omega_hat*xi
NAME = {A: 'A', B: 'B', C: 'C', D: 'D'}


# ---------------------------------------------------------------------------------------------------------------------
# 1. machine seen from the inverter, bases, gains from three bandwidths
# ---------------------------------------------------------------------------------------------------------------------
PP, WM, WB, IB, TB, PHI, UB, ZB, LB = M1.pp, M1.wm, M1.wb, M1.ib, M1.tb, M1.phi, M1.ub, M1.zb, M1.lb
RS, LD, LQ = M1.rs, M1.ld, M1.lq
LS = LQ                                                               # inductance of the observer (active flux, i_d = 0)
KPSI = .2*WB                                                          # emf_fb_p = 0.2 of the library back-EMF observer


def gains(wi=WI, wx=WX, wg=WG):
    r = wi*LS
    return r - RS, wx*r/PP, PP*PHI**2/(wg*r)                          # kp, ki, gamma


KP, KI, GAMMA = gains()
print('=== 1. machine and gains ===')
print(f'wb {WB:.2f} rad/s ({WB/2/np.pi:.2f} Hz), ub {UB:.1f} V, ib {IB:.1f} A, Tb {TB/1e3:.1f} kNm, phi_m {PHI:.4f} Vs, Zb {ZB:.4f} Ohm, Lb {LB*1e3:.3f} mH')
print(f'Rs {RS*1e3:.2f} mOhm ({RS/ZB:.4f} pu), Ld {LD*1e3:.2f} mH ({LD/LB:.4f} pu), Lq {LQ*1e3:.2f} mH ({LQ/LB:.4f} pu)')
print(f'kp {KP:.3f} V/A, ki {KI:.3f}, gamma {GAMMA:.3f}, k_psi {KPSI:.2f} 1/s, kA {KA:.0f}, kAi {KAI:.0f}')
for k, x, nd in (('wb', WB, 1), ('fb', WB/2/np.pi, 1), ('ub', UB, 1), ('ib', IB, 0), ('tb', TB/1e3, 1), ('phim', PHI, 3), ('zb', ZB, 3), ('lb', LB*1e3, 2),
                 ('rs', RS*1e3, 1), ('ld', LD*1e3, 2), ('lq', LQ*1e3, 2), ('rspu', RS/ZB, 3), ('ldpu', LD/LB, 3), ('lqpu', LQ/LB, 3),
                 ('kp', KP, 2), ('ki', KI, 2), ('gamma', GAMMA, 2), ('kpsi', KPSI, 1), ('wi', WI, 0), ('wipu', WI/WB, 2), ('wxpu', WX/WB, 2),
                 ('kppu', WI/WB*LS/LB - RS/ZB, 2), ('kipu', WX*WI/WB**2*LS/LB, 2), ('gpu', WG*WI/WB**2*LS/LB, 2), ('uni', 2*WX/WB, 2)):
    val(k, x, nd)
# tuning rule of the thesis (eq. 2.48-2.51, data of Table 2.1): ki = (R + kp)*w_LF has no p, the loop has p*ki/L
r_t, L_t, ki_t, p_t = 9e-3 + .506, 3e-3, 1.138, 50
po = np.roots([1, r_t/L_t, p_t*ki_t/L_t]); pw = np.roots([1, r_t/L_t, ki_t/L_t])
print(f'gains of the thesis: poles with p {po}, without p {pw}')
val('thre', -po[0].real, 0); val('thim', abs(po[0].imag), 0); val('thlf', -pw.max(), 1); val('thhf', -pw.min(), 0)


# ---------------------------------------------------------------------------------------------------------------------
# 2. derivative of V: machine and observer exactly as printed, random states, both signs of the speed law
# ---------------------------------------------------------------------------------------------------------------------
def machine(i, psi, u, w, w0):
    return (-RS*i - 1j*(w0 - PP*w)*LS*i - 1j*PP*w*psi + u)/LS, -RS*i - 1j*w0*psi + u


def observer(i, ih, psih, chih, wh, u, w0, xi, sign, ver):
    e = i - ih; eta = KP*e - 1j*PP*chih
    return ((-RS*ih - 1j*(w0 - PP*wh)*LS*i - 1j*PP*wh*psih + u + eta)/LS, -RS*i - 1j*w0*psih + u + xi,
            -1j*w0*chih + 1j*KI*e - (wh*xi if ver == C else 0), sign/GAMMA*((psih - LS*ih)*np.conj(e)).imag)


def vdot(sign, ver, n=2000):
    """largest residual of Vdot + r|e|^2 + (p/ki) Re(chi~* (w - [wh in C]) xi) over random states, relative"""
    worst = 0.
    for _ in range(n):
        z = lambda a: a*complex(*RNG.normal(size=2))
        i, ih, psi, psih, chih, u, xi = z(IB), z(IB), z(PHI), z(PHI), z(PHI*WM), z(UB), z(PHI*KPSI)
        w, wh, w0 = WM*RNG.normal(size=3)*(1, 1, PP)
        di, dpsi = machine(i, psi, u, w, w0); dih, dpsih, dchih, dwh = observer(i, ih, psih, chih, wh, u, w0, xi, sign, ver)
        e, ch = i - ih, w*(psi - psih) - chih; de, dch = di - dih, w*(dpsi - dpsih) - dchih
        dv = LS*(np.conj(e)*de).real + PP/KI*(np.conj(ch)*dch).real + PP*GAMMA*(w - wh)*(-dwh)
        ref = -(RS + KP)*abs(e)**2 - PP/KI*(np.conj(ch)*(w - (wh if ver == C else 0))*xi).real
        worst = max(worst, abs(dv - ref)/(LS*abs(e*de) + PP/KI*abs(ch*dch) + PP*GAMMA*abs((w - wh)*dwh)))
    return worst


print('\n=== 2. Vdot identity, largest relative residual over 2000 random states ===')
for sign in (1, -1):
    print(f'sign {sign:+d}: versions A and B {vdot(sign, B):.1e}, version C {vdot(sign, C):.1e}')


# ---------------------------------------------------------------------------------------------------------------------
# 3. error system of the complete loop, characteristic polynomials, limits of k_psi
# ---------------------------------------------------------------------------------------------------------------------
def quintic(w0, wi=WI, wx=WX, wg=WG, sign=1):
    w0 = float(w0)                                                    # a numpy scalar times poly1d is an elementwise product
    s, a = np.poly1d([1., 0.]), np.poly1d([1., wi]); P = s*a + wi*wx
    return s*(P*P + w0**2*a*a) + sign*wi*wg*(s*P + w0**2*a)


def cubic(w0, wx=WX, wg=WG):
    w0 = float(w0)
    s, a = np.poly1d([1., 0.]), np.poly1d([1., wx])
    return s*(a*a + w0**2) + wg*(s*a + w0**2)


def rate(poly):
    return -poly.roots.real.max()


def slow(we, wx=WX, wg=WG):
    return we**2*wg/(wx*(wx + wg))                                    # rate at low speed


@njit
def ferr(x, we, a, kp, ki, gam, kpsi, kA, kAi, ver, rs, ls, pp, phi):
    """error system of the complete loop, psi* = phi_m + Ls*i. x: e_d e_q chi~_d chi~_q w~ psi~_d psi~_q delta x0;
    a: electrical acceleration [rad/s^2], present only in the machine; ver: 0 A, 1 B, 2 C, 1 + c between B and C, 3 D"""
    e, ch, wt, ps, d, x0 = x[0] + 1j*x[1], x[2] + 1j*x[3], x[4], x[5] + 1j*x[6], x[7], x[8]
    w = we/pp; wh = w - wt; c = max(ver - 1, 0.) if ver <= 2 else min(1., max(0., (.4 - abs(pp*wh)/WB)/.2))
    f = phi*np.exp(1j*d) - ps                                         # phi_hat = psi_hat - Ls*i
    xi = -kpsi*(f - phi); chh = w*ps - ch
    v = f if ver == 0 else (wh*f + chh)*(1. if wh >= 0 else -1.)
    dh = np.arctan2(v.imag, v.real); w0 = pp*wh + kA*dh + x0
    de = (-(rs + kp)*e - 1j*pp*(wt*f + ch))/ls
    dch = -1j*w0*ch - 1j*ki*e - (w - c*wh)*xi + a/pp*ps
    dwt = a/pp - (f*np.conj(e)).imag/gam
    dps = -1j*w0*ps - xi
    return np.array([de.real, de.imag, dch.real, dch.imag, dwt, dps.real, dps.imag, we - w0, kAi*dh])


SC = np.array([IB, IB, PHI*WM, PHI*WM, WM, PHI, PHI, 1., WB])         # scales of the states


def pars(ver, kpsi=KPSI, kA=KA, kAi=KAI):
    return KP, KI, GAMMA, kpsi, kA, kAi, ver, RS, LS, PP, PHI


def jacobian(we, P, x0=np.zeros(9), acc=0., h=1e-6):
    return np.column_stack([(ferr(x0 + d, we, acc, *P) - ferr(x0 - d, we, acc, *P))/(2*h*s) for s, d in zip(SC, h*np.diag(SC))])


def loop_rate(w, ver, kpsi=KPSI, wn=WA):
    """-max Re(lambda) of the complete loop at the speed w [pu]"""
    return -np.linalg.eigvals(jacobian(w*WB, pars(ver, kpsi, 2*wn, wn*wn))).real.max()


def limit(w, ver, wn):
    """smallest k_psi [pu] above which the complete loop is unstable at the speed w [pu], nan if there is none up to 5 pu"""
    f = lambda lk: loop_rate(w, ver, np.exp(lk)*WB, wn)
    g = np.log(np.geomspace(.01, 5, 60)); v = [f(k) for k in g]
    for a, b, va, vb in zip(g[:-1], g[1:], v[:-1], v[1:]):
        if va > 0 > vb + 1e-6:
            return np.exp(brentq(f, a, b, xtol=1e-5))
    return np.nan


def limit_a(kAi, wx=WX, wg=WG):
    return .5*(kAi/wx + np.sqrt((kAi/wx)**2 + 4*kAi*(1 + wx/wg)))     # limit of version A at low speed [1/s]


print('\n=== 3. characteristic polynomials and limits ===')
dev = 0.
for w in (-1, -.3, -.05, .02, .1, .3, 1.):
    for k in (3., KPSI, 80.):
        ev = np.linalg.eigvals(jacobian(w*WB, pars(C, k)))
        th = np.concatenate([quintic(w*WB).roots, np.roots([1, KA, KAI]), [-k + 1j*w*WB, -k - 1j*w*WB]])
        dev = max(dev, np.abs(np.poly(ev)/np.poly(th).real - 1).max())
print(f'version C: coefficients of det(sI - J) against the product of the three factors, largest relative difference {dev:.1e}')
for w in (.05, .1, .2, .3, .5, 1.):
    print(f'  {w:.2f} pu: quintic {rate(quintic(w*WB)):.3f} 1/s, cubic {rate(cubic(w*WB)):.3f}, low-speed formula {slow(w*WB):.3f}; wrong sign {-rate(quintic(w*WB, sign=-1)):.1f}; '
          f'k_psi 0.2 pu: A {loop_rate(w, A):+.3f} B {loop_rate(w, B):+.3f} (formula {slow(w*WB)*w*w/(w*w + .04):.3f}) C {loop_rate(w, C):+.3f}')
for k, w in (('a', .05), ('b', .1), ('c', .3), ('d', 1.)):
    nd = 1 if w > .1 else 2
    val('rate' + k, rate(quintic(w*WB)), nd); val('trate' + k, 3/rate(quintic(w*WB)), 2 if w > .1 else 1)
    val('rb' + k, loop_rate(w, B), nd); val('rc' + k, loop_rate(w, C), nd)
val('wrongd', -rate(quintic(WB, sign=-1)), 0); val('wrongb', -rate(quintic(.1*WB, sign=-1)), 0)
val('tb5', 3/loop_rate(.05, B), 0); val('tc5', 3/loop_rate(.05, C), 0)
val('klow', limit_a(KAI), 1); val('klowpu', limit_a(KAI)/WB, 2)
print(f'version A, low speed: limit of k_psi {limit_a(KAI):.2f} 1/s = {limit_a(KAI)/WB:.3f} pu, numerical at 0.01 pu {limit(.01, A, WA)*WB:.2f}')
wl = brentq(lambda w: loop_rate(w, A), .1, .2); val('wlim', wl, 2)
print(f'version A with k_psi = 0.2 pu: unstable below {wl:.3f} pu')
part = min((loop_rate(w, B + c, k*WB), k, w, c) for w in np.geomspace(.01, 1, 25) for k in (.01, .05, .1, .15, .2) for c in np.arange(0, 1.01, .1))
print(f'term -c*omega_hat*xi with c from 0 to 1, k_psi up to 0.2 pu: smallest rate {part[0]:.2e} 1/s (k_psi {part[1]}, speed {part[2]:.2f}, c {part[3]:.1f})')
wd = np.linspace(.2, 1, 81); ld = np.array([limit(w, D, WA) for w in wd]); rd = np.array([loop_rate(w, D) for w in wd])
print(f'version D above 0.2 pu: smallest limit of k_psi {np.nanmin(ld):.3f} pu at {wd[np.nanargmin(ld)]:.2f} pu; with k_psi = 0.2 pu smallest rate {rd.min():.2f} 1/s at {wd[rd.argmin()]:.2f} pu')
val('limD', np.nanmin(ld), 2); val('limDw', wd[np.nanargmin(ld)], 2); val('fademin', rd.min(), 1)
ws = np.geomspace(.02, 1, 41)
dat('rate', ['w', 'a', 'b', 'c', 'al', 'bl', 'cl'], [ws] + [[rate(quintic(w*WB, wx=x)) for w in ws] for x in (10., 30., 100.)] + [slow(ws*WB, x) for x in (10., 30., 100.)])
with open(os.path.join(FIG, 'versions.dat'), 'w') as f:               # nan where the loop is unstable
    f.write('w a b c d e f\n')
    for w in ws:
        r = [loop_rate(w, A), loop_rate(w, B, .05*WB), loop_rate(w, B), loop_rate(w, B, .5*WB), loop_rate(w, C), slow(w*WB)*w*w/(w*w + .04)]
        f.write(f'{w:.5g} ' + ' '.join(f'{x:.5g}' if x > 0 else 'nan' for x in r) + '\n')
wk = np.geomspace(.01, 1, 41)
lim = {(v, n): np.array([limit(w, v, n) for w in wk]) for v in (A, B) for n in (5., 10., 20.)}
for v in (A, B):
    with open(os.path.join(FIG, f'limit_{NAME[v]}.dat'), 'w') as f:
        f.write('w a b c\n' + ''.join(f'{w:.5g} ' + ' '.join(f'{lim[v, n][k]:.5g}' for n in (5., 10., 20.)) + '\n' for k, w in enumerate(wk)))
    print(f'version {NAME[v]}: smallest limit of k_psi over the speed for wn = 5, 10, 20 rad/s: ' + ', '.join(
        f'{np.nanmin(lim[v, n]):.3f} pu at {wk[np.nanargmin(lim[v, n])]:.2f} pu' for n in (5., 10., 20.)))
    for k, n in (('a', 5.), ('b', 10.), ('c', 20.)):
        val(f'lim{NAME[v]}{k}', np.nanmin(lim[v, n]), 2)
val('limBw', wk[np.nanargmin(lim[B, 10.])], 2)
for k, n in (('kla', 5.), ('klb', 10.), ('klc', 20.)):
    val(k, limit_a(n*n)/WB, 4)


# ---------------------------------------------------------------------------------------------------------------------
# 4. nominal observer (k_psi = 0, omega_0 = p*omega_hat) fed with the signals of the machine in steady state
# ---------------------------------------------------------------------------------------------------------------------
@njit
def nominal(we, iq, wh, ang, sign, kp, ki, gam, T, h, dec, rs, ls, pp, phi):
    """machine at constant speed with i = j*iq in the rotor frame; observer started at speed wh, rotor flux turned by ang"""
    w = we/pp; i0 = 1j*iq; n = int(round(T/h))
    th0 = 0.; ih = i0; psih = ls*i0 + phi*np.exp(1j*ang); chih = 0j
    out = np.zeros((n//dec + 1, 5)); k = 0

    def f(t, th0, ih, psih, chih, wh):
        r = np.exp(1j*(we*t - th0)); i = i0*r; u = rs*i + 1j*we*(ls*i0 + phi)*r
        e = i - ih; w0 = pp*wh
        return (w0, (-rs*ih - 1j*(w0 - pp*wh)*ls*i - 1j*pp*wh*psih + u + kp*e - 1j*pp*chih)/ls, -rs*i - 1j*w0*psih + u,
                -1j*w0*chih + 1j*ki*e, sign/gam*((psih - ls*ih)*np.conj(e)).imag)
    for m in range(n + 1):
        t = m*h
        if m % dec == 0:
            r = np.exp(1j*(we*t - th0)); i = i0*r; ps = (ls*i0 + phi)*r - psih; ch = w*ps - chih; fh = psih - ls*i; ep = wh*fh + chih
            V = .5*(ls*abs(i - ih)**2 + pp/ki*abs(ch)**2 + pp*gam*(w - wh)**2)
            out[k] = (t, V, wh/w, np.degrees(np.angle(fh/r)), np.degrees(np.angle(ep/r))); k += 1
        a = f(t, th0, ih, psih, chih, wh)
        b = f(t + h/2, th0 + h/2*a[0], ih + h/2*a[1], psih + h/2*a[2], chih + h/2*a[3], wh + h/2*a[4])
        c = f(t + h/2, th0 + h/2*b[0], ih + h/2*b[1], psih + h/2*b[2], chih + h/2*b[3], wh + h/2*b[4])
        d = f(t + h, th0 + h*c[0], ih + h*c[1], psih + h*c[2], chih + h*c[3], wh + h*c[4])
        th0 += h/6*(a[0] + 2*b[0] + 2*c[0] + d[0]); ih += h/6*(a[1] + 2*b[1] + 2*c[1] + d[1]); psih += h/6*(a[2] + 2*b[2] + 2*c[2] + d[2])
        chih += h/6*(a[3] + 2*b[3] + 2*c[3] + d[3]); wh += h/6*(a[4] + 2*b[4] + 2*c[4] + d[4])
        if not abs(wh) < 1e6:
            break
    return out[:k]


def run_nominal(w, T, sign=1, wh=0., ang=np.radians(45), wx=WX, h=1e-4, dec=20):
    return nominal(w*WB, -.5*IB, wh*w*WM, ang, sign, *gains(wx=wx), T, h, dec, RS, LS, PP, PHI)


print('\n=== 4. nominal observer ===')
for n, w, sign in (('a', 1., 1), ('b', .3, 1), ('c', .1, 1), ('x', 1., -1)):
    r = run_nominal(w, 2. if sign > 0 else .12, sign, dec=20 if sign > 0 else 5); v = r[:, 1]/r[0, 1]
    up = (np.diff(r[:, 1]) > 1e-9*r[0, 1]).sum()
    print(f'  {w:.1f} pu, sign {sign:+d}: V/V0 at the end {v[-1]:.2e}, samples with V increasing {up} of {len(v)}, omega_hat/omega {r[-1, 2]:.5f}, '
          f'angle error from phi_hat {abs(r[-400:, 3]).max():.1f} deg, from the corrected flux {abs(r[-1, 4]):.2e} deg')
    keep = v > 3e-10
    dat('lyap_' + n, ['t', 'v'], [r[keep, 0], v[keep]])
    if n == 'b':
        q = r[r[:, 0] <= .8]; dat('angle', ['t', 'f', 'e'], [q[::3, 0], q[::3, 3], q[::3, 4]]); val('angf', abs(r[-60:, 3]).max(), 0)
    if n == 'x':
        val('xgrow', v[-1], 0)
pts = []
for w in (.03, .05, .1, .2, .3, .5, 1.):                              # decay rate of V measured in the runs, flux started right
    line = [w]
    for wx in (10., 30., 100.):
        lam = rate(quintic(w*WB, wx=wx)); s = run_nominal(w, 14/lam, wh=.5, ang=0., wx=wx, h=1e-4 if w > .2 else 5e-4); v = np.log(s[:, 1]/s[0, 1])
        m = (v < -8) & (v > -24); line.append(-.5*np.polyfit(s[m, 0], v[m], 1)[0])
    pts.append(line)
pts = np.array(pts); dat('rate_sim', ['w', 'a', 'b', 'c'], pts.T)
err = max(abs(pts[k, 1 + m]/rate(quintic(pts[k, 0]*WB, wx=x)) - 1) for k in range(len(pts)) for m, x in enumerate((10., 30., 100.)))
print(f'decay rate of the runs against the quintic: largest difference {100*err:.1f} %'); val('rateerr', 100*err, 1)


# ---------------------------------------------------------------------------------------------------------------------
# 5. complete loop: nonlinear runs of the error system
# ---------------------------------------------------------------------------------------------------------------------
@njit(parallel=True)
def settle(X0, WE, KS, T, ver, h, kp, ki, gam, kA, kAi, rs, ls, pp, phi):
    """final |delta| [deg] and |w~/w|, and time after which both stay inside 1 deg and 1 %"""
    M = len(WE); res = np.zeros((M, 3))
    for m in prange(M):
        x = X0[m].copy(); we = WE[m]; ts = 0.; d = 0.
        P = (kp, ki, gam, KS[m], kA, kAi, ver, rs, ls, pp, phi)
        for i in range(int(T[m]/h)):
            a = ferr(x, we, 0., *P); b = ferr(x + h/2*a, we, 0., *P); c = ferr(x + h/2*b, we, 0., *P); e = ferr(x + h*c, we, 0., *P)
            x = x + h/6*(a + 2*b + 2*c + e)
            d = abs(np.degrees(np.arctan2(np.sin(x[7]), np.cos(x[7]))))
            if d > 1. or abs(x[4]*pp/we) > .01:
                ts = (i + 1)*h
        res[m] = (d, abs(x[4]*pp/we), ts)
    return res


def start(we, d, ratio):
    """observer started with phi_hat = phi_m on its own d axis, chi_hat = 0, i_hat = i, omega_hat = ratio*omega"""
    w = we/PP; ps = PHI*(np.exp(1j*d) - 1)
    return np.array([0, 0, (w*ps).real, (w*ps).imag, (1 - ratio)*w, ps.real, ps.imag, d, 0.])


def settle_all(items, ver):
    X = np.array([start(*it[:3]) for it in items]); WE, K, T = (np.array([float(it[k]) for it in items]) for k in (0, 3, 4))
    return settle(X, WE, K, T, ver, 4e-4, KP, KI, GAMMA, KA, KAI, RS, LS, PP, PHI)


print('\n=== 5. complete loop, nonlinear runs ===')
SW, SK = (.03, .05, .07, .1, .15, .2, .3, .5, .7, 1.), (.02, .03, .05, .07, .1, .14, .2, .3, .5, .7, 1., 1.5, 2.5)
for v in (A, B, C, D):
    it = [(w*WB, np.radians(60), .5, k*WB, 30. if w <= .1 else 10.) for w in SW for k in SK]
    r = settle_all(it, v); ok = (r[:, 0] < 3) & (r[:, 1] < .03)
    lin = np.array([loop_rate(i[0]/WB, v, i[3]) for i in it])
    if v != D:
        with open(os.path.join(FIG, f'plane_{NAME[v]}.dat'), 'w') as f:
            f.write('w k s\n' + ''.join(f"{i[0]/WB:.4g} {i[3]/WB:.4g} {'o' if o else 'x'}\n" for i, o in zip(it, ok)))
    dis = [(round(i[0]/WB, 3), round(i[3]/WB, 3), round(float(q), 3)) for i, o, q in zip(it, ok, lin) if o != (q > 0)]
    print(f'version {NAME[v]}: {ok.sum()} of {len(ok)} points converge, {(lin > 0).sum()} stable eigenvalues; points where run and eigenvalues disagree (w, k_psi, rate): {dis}')
    val('pl' + NAME[v], str(ok.sum())); val('pls' + NAME[v], str((lin > 0).sum())); val('pltot', str(len(ok)))
DEL, RAT = np.radians(np.arange(-180, 180, 15)), np.arange(-1, 2.51, .25)
for v in (A, B, C, D):
    for k, w in (('b', .1), ('c', .3), ('d', 1.)):
        r = settle_all([(w*WB, d, q, KPSI, 15.) for d in DEL for q in RAT], v); ok = (r[:, 0] < 1) & (r[:, 1] < .01)
        print(f'  version {NAME[v]}, {w:.1f} pu: {ok.sum()} of {len(ok)} initial conditions converge' + (
              f', settling time up to {r[ok, 2].max():.2f} s, median {np.median(r[ok, 2]):.2f} s' if ok.sum() > 1 else ''))
        val(f'ic{NAME[v]}{k}', str(ok.sum())); val('ictot', str(len(ok)))
        if ok.sum() > 1:
            val(f'ict{NAME[v]}{k}', r[ok, 2].max(), 1)


def second_equilibrium(we, kpsi, ver):
    """equilibrium of the error system different from the origin (versions A and C), None if there is none"""
    w, r = we/PP, RS + KP
    if ver == A:
        if abs(we) >= kpsi:
            return None
        d = 2*np.arctan(we/kpsi); s, c = PHI*np.sin(d), np.cos(d)
        e, ch, wt, ps = we*s/r, -KI*s/r + 1j*w*s, KI*np.tan(d)/r, 1j*s
    else:                                                             # u = omega_hat/omega, root of B|g| + k_psi^2 u = k_psi omega_chi
        D = WX**2 + we**2; g = lambda u: 1 - 1j*(1 - u)*we/(WX + 1j*we)
        f = lambda u: (kpsi*WX + we**2)*abs(g(u)) + kpsi**2*u - kpsi*WX
        if f(0) >= 0:
            return None
        u = brentq(f, 0, 1); d = -np.angle(g(u)); ph = PHI*np.exp(1j*d); z = w*ph*(1 - g(u)); wt = (1 - u)*w
        fh = (1j*we*ph + kpsi*PHI)/(kpsi + 1j*we); ps = ph - fh; ch = z - wt*fh; e = -1j*PP*z/r
    return np.array([np.real(e), np.imag(e), ch.real, ch.imag, wt, ps.real, ps.imag, d, PP*wt])


for v, w, k in ((A, .05, .2), (A, .1, .2), (A, .15, .2), (A, .25, .2), (C, .1, .2), (C, .1, .6), (C, .1, 1.), (C, 1., 2.5)):
    x = second_equilibrium(w*WB, k*WB, v); P = pars(v, k*WB)
    print(f'  version {NAME[v]}, {w:.2f} pu, k_psi {k:.1f} pu: ' + ('no second equilibrium' if x is None else
          f'second equilibrium at delta {np.degrees(x[7]):.1f} deg, omega_hat/omega {1 - x[4]*PP/(w*WB):.2f}, residual {abs(ferr(x, w*WB, 0., *P)/SC/WB).max():.1e}, '
          f'largest Re(lambda) {np.linalg.eigvals(jacobian(w*WB, P, x)).real.max():+.1f}'))
val('spur', np.degrees(second_equilibrium(.1*WB, KPSI, A)[7]), 0)


def ramp_error(w, acc, P):
    """error of the loop during a constant acceleration at the instant of speed w, other terms in steady state (Newton)"""
    x = np.zeros(9)
    for _ in range(30):
        x = x - np.linalg.solve(jacobian(w*WB, P, x, acc), ferr(x, w*WB, acc, *P))
    return x


ACC = .35*WB                                                          # 0.35 pu per second
for k, w in (('c', .3), ('d', 1.)):
    f1 = ACC/WG*(1 + (WX/(w*WB))**2); f2 = np.degrees(WX/WG*ACC/(w*WB)**2); xb, xc = ramp_error(w, ACC, pars(B)), ramp_error(w, ACC, pars(C))
    print(f'ramp of 0.35 pu/s at {w:.1f} pu: speed error C {xc[4]*PP/WB*100:.2f} % of rated, formula {f1/WB*100:.2f}, B {xb[4]*PP/WB*100:.2f}; '
          f'angle C {np.degrees(xc[7]):.2f} deg, formula {f2:.2f}, B {np.degrees(xb[7]):.2f}')
    val('rw' + k, 100*f1/WB, 1); val('rd' + k, f2, 1)


# ---------------------------------------------------------------------------------------------------------------------
# 6. discrete observer in per unit inside a drive with the salient machine
# ---------------------------------------------------------------------------------------------------------------------
M0 = M1.m                                                             # machine: rs, ld, lq, phi_m
O0 = (M0[0], M0[2], M0[2], 1.)                                        # observer of version 1: ld = lq = ls


@njit
def drive(W, IQ, m, o, g, wb, T, wcc, ver, wh0, d0, dv, ioff, uoff, dec):
    """machine with imposed speed W[k] (pu), current control in the frame of the observer, one sample of delay. dv: dead-time
    voltage error per phase (pu, opposed to the current); ioff, uoff: offsets of measured current and applied voltage"""
    N = len(W); out = np.zeros((N//dec + 1, 7)); k = 0
    th = 0.; i = 0j; us = 1j*W[0]*m[3]*np.exp(1j*th); xI = 0j
    s = (th - d0, wh0*W[0], 0j, o[3] + 0j, 0j, 0.)
    kpc = wcc/wb*o[1]; kic = wcc*o[0]
    for n in range(N):
        ref = 1j*IQ[n]; th0 = s[0]; wh = s[1]
        s, idq, w0, _ = obs_step(s, i*np.exp(1j*th) + ioff, us, o, g, wb, T, ver)
        if n % dec == 0:
            d = th - th0; out[k] = (n*T, W[n], wh, np.degrees(np.arctan2(np.sin(d), np.cos(d))), idq.real, idq.imag, wh + s[5]/wb); k += 1
        ec = ref - idq; xI += kic*T*ec
        un = (kpc*ec + xI + 1j*w0*o[1]*idq + 1j*wh*o[3])*np.exp(1j*(th0 + 1.5*w0*wb*T)); ud = dead(us, i*np.exp(1j*th), dv) + uoff
        w1 = W[min(n + 1, N - 1)]; h = T/4
        for q in range(4):                                            # four midpoint steps of the machine
            wq = W[n] + (w1 - W[n])*(q + .5)/4
            im = i + h/2*didt(i, ud*np.exp(-1j*th), wq, m, wb)
            i = i + h*didt(im, ud*np.exp(-1j*(th + h/2*wq*wb)), wq, m, wb); th += h*wq*wb
        us = un
    return out[:k]


def run_drive(w, iq, ver, kpsi=.2, m=M0, o=O0, tend=8., wh0=.8, d0=20., dv=0., ioff=0j, uoff=0j, dec=8):
    t = np.arange(int(round(tend/TS)))*TS
    W = np.interp(t, *w) if isinstance(w, tuple) else np.full(len(t), float(w))
    I = np.interp(t, *iq) if isinstance(iq, tuple) else iq*np.clip((t - 2)/.5, 0, 1)
    return drive(W, I, m, o, M1.gains(kpsi), WB, TS, 2*np.pi*100, ver, wh0, np.radians(d0), dv, ioff, uoff, dec)


print('\n=== 6. discrete observer in a drive ===')
prof = ((0, 2, 4, 14, 16, 18), (.3, .3, .08, .08, 1., 1.)); iqp = ((0, 1, 1.5, 18), (0, 0, -.5, -.5))
for v in (A, B, C, D):
    r = run_drive(prof, iqp, v, tend=18., wh0=.5, d0=60.)
    lost = np.flatnonzero((abs(r[:, 3]) > 60.1) & (r[:, 0] > .5)); tl = r[lost[0], 0] if len(lost) else np.inf
    late = r[r[:, 0] > 1.5]; hold = r[(r[:, 0] > 9) & (r[:, 0] < 14)]
    print(f'version {NAME[v]}: ' + (f'orientation lost at {tl:.1f} s' if np.isfinite(tl) else
          f'after 1.5 s largest angle error {abs(late[:, 3]).max():.1f} deg, speed error {abs(late[:, 2] - late[:, 1]).max()*100:.1f} % of rated; '
          f'from 9 to 14 s (0.08 pu) angle {abs(hold[:, 3]).max():.2f} deg, speed {abs(hold[:, 2] - hold[:, 1]).max()*100:.2f} % of rated; '
          f'speed for the control omega_hat + x0/wb: largest error {abs(late[:, 6] - late[:, 1]).max()*100:.2f} %, from 9 to 14 s {abs(hold[:, 6] - hold[:, 1]).max()*100:.3f} %'))
    q = r[r[:, 0] < tl][::40]; dat('drive_' + NAME[v], ['t', 'w', 'wh', 'd'], q[:, :4].T)
    if np.isfinite(tl):
        val('tlost' + NAME[v], tl, 1)
    else:
        val('dmax' + NAME[v], abs(late[:, 3]).max(), 1); val('wmax' + NAME[v], abs(late[:, 2] - late[:, 1]).max()*100, 1); val('wfmax' + NAME[v], abs(late[:, 6] - late[:, 1]).max()*100, 1)
        val('tcatch' + NAME[v], r[np.flatnonzero((abs(r[:, 3]) > 1) & (r[:, 0] < 1.))[-1], 0], 1)


def steady(w, ver, kpsi=.2, **kw):
    """mean speed error [%], mean angle error [deg], their ripple (rms) and mean error of the speed for the control [%], after the
    transient at i_q = -1; None if the orientation is lost"""
    r = run_drive(w, -1., ver, kpsi, tend=10., **kw); e = r[r[:, 0] > 10 - 20*2*np.pi/(WB*max(w, .2))/2]
    if abs(e[:, 3]).max() > 60:
        return None
    return 100*(e[:, 2]/w - 1).mean(), e[:, 3].mean(), 100*(e[:, 2]/w).std(), e[:, 3].std(), 100*(e[:, 6]/w - 1).mean()


DT = M1.dt                                                           # dead-time voltage error per phase of inv_psm, pu
val('dt', DT*UB, 1); val('dtpu', 100*DT, 1)
fm = lambda x, n: '\\num{' + val('tmp', x, n) + '}'
CASES = (('$R_s$ della macchina $+\\SI{30}{\\percent}$', dict(m=(1.3*M0[0], *M0[1:]))), ('$\\varphi_m$ della macchina $-\\SI{5}{\\percent}$', dict(m=(*M0[:3], .95))),
         ('$L_q$ della macchina $-\\SI{10}{\\percent}$', dict(m=(*M0[:2], .9*M0[2], 1.))), ('tempo morto compensato al \\SI{90}{\\percent}', dict(dv=.1*DT)),
         ('tempo morto non compensato', dict(dv=DT)))
lines = []
for name, kw in CASES:                                                # form of the thesis and recommended form
    cells = []
    for v in (B, D):
        for w in (.1, .3, 1.):
            e = steady(w, v, **kw); cells += ['\\multicolumn{2}{c}{persa}'] if e is None else [fm(e[0], 1), fm(e[1], 1)]
    lines.append(name + ' & ' + ' & '.join(cells) + ' \\\\'); print(name, cells)
rows('table_errors', lines)
print('nominal parameters, version C: speed error %, angle deg', [tuple(round(float(x), 4) for x in steady(w, C)[:2]) for w in (.1, .3, 1.)])
wf = max(abs(x[4]) for _, kw in CASES for v in (B, D) for w in (.1, .3, 1.) if (x := steady(w, v, **kw)) is not None)
print(f'largest mean error of the speed for the control in the cases above: {wf:.2f} %'); val('wfall', wf, 1)
for n, kw in (('r', CASES[0][1]), ('t', CASES[4][1])):                # the thesis form with a smaller k_psi, 0.1 pu of speed
    e = steady(.1, B, .05, **kw); print(f'version B, k_psi 0.05 pu, 0.1 pu, case {n}: speed {e[0]:.1f} %, angle {e[1]:.1f} deg'); val('bsmall' + n, e[0], 0); val('bsmall' + n + 'a', e[1], 0)
for v in (A, B, C, D):                                                # offset of the applied voltage, 0.5 % of ub
    e = [steady(w, v, uoff=.005 + 0j) for w in (.1, .3, 1.)]
    print(f'voltage offset 0.5 %, version {NAME[v]}, 0.1, 0.3, 1 pu: ' + '; '.join('lost' if x is None else f'speed ripple {x[2]:.2f} % rms, angle {x[3]:.2f} deg rms' for x in e))
    for x, n in zip(e, 'abc'):
        if x is not None:
            val('off' + NAME[v] + n + 's', x[2], 2 if x[2] < 1 else 1); val('off' + NAME[v] + n + 'd', x[3], 2 if x[3] < 1 else 1)
val('offv', .005*UB, 1)


def discrete_rate(w, T, ver=C, kpsi=.2):
    """-max ln|z|/T of the observer map linearized at the steady state with i = -j 0.5 pu, in the rotor frame"""
    rs, ls = M0[0], M0[2]; i0 = -.5j; a = w*WB*T; rot = np.exp(1j*a)
    uab = (ls*i0 + 1)*(rot - 1)/(WB*T) + rs*i0*(rot - 1)/(1j*a)       # mean voltage of the interval in steady state
    g = M1.gains(kpsi)

    def F(x):
        s = (-x[7], x[4], x[0] + 1j*x[1], x[5] + 1j*x[6], x[2] + 1j*x[3], x[8]*WB)
        s, _, _, _ = obs_step(s, i0 + 0j, uab, O0, g, WB, T, ver)
        return np.array([s[2].real, s[2].imag, s[4].real, s[4].imag, s[1], s[3].real, s[3].imag, a - s[0], s[5]/WB])
    x = np.array([i0.real, i0.imag, 0, 0, w, (ls*i0 + 1).real, (ls*i0 + 1).imag, 0, 0.])
    for _ in range(40):                                               # fixed point of the map (Newton), then eigenvalues
        J = np.column_stack([(F(x + 1e-7*v) - F(x - 1e-7*v))/2e-7 for v in np.eye(9)]); x = x - np.linalg.solve(J - np.eye(9), F(x) - x)
    return -np.log(np.abs(np.linalg.eigvals(J)).max())/T, x


for w in (.1, .3, 1.):
    d, x = discrete_rate(w, TS)
    print(f'discrete map, T = 125 us, version C, {w:.1f} pu: rate {d:.3f} 1/s, continuous {loop_rate(w, C):.3f}; steady angle {np.degrees(x[7]):.4f} deg, speed {100*(x[4]/w - 1):.4f} %')
val('drateb', discrete_rate(.1, TS)[0], 2)
tmax = brentq(lambda T: discrete_rate(1., T)[0], 1e-3, 6e-3); print(f'largest sample time at rated speed {tmax*1e3:.2f} ms'); val('tmax', tmax*1e3, 1)
val('euler', WB**2*TS/2, 2); val('eulerhs', (2*np.pi*500)**2*TS/2, 0)

write_values('values', 'psm_nonlinear_observer_analysis.py')
print(f'\n{time.time() - T_START:.0f} s')
