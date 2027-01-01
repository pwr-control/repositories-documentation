#!/usr/bin/env python3
"""Observer of the library and high-frequency injection. Script of the note psm_nonlinear_observer (pwr-control).

bemf_obsv and bemf_obsv_ipm: equations in continuous time against the operations of the C code, linear model,
initial conditions, errors at constant speed; high-frequency injection and start from standstill, for the two observers of the note.
The script writes in figures/: values_lib.tex, table_hf.tex and the .dat files of the charts.

Run: python3 psm_library_analysis.py   (numpy, numba; about 40 s on four cores)
"""
import time
import numpy as np
from numba import njit, prange
from psm_drive import INV, LSB, TW, many
from psm_library_observer import DHF, NMAX, NR, NZ, RUN, SIGN, STATE, TH, UHF, WEIGHT, WF, WH, inject, lib_par, lib_rhs, lib_state, lib_step, pll, turn_angle
from psm_observer import KPSI, LF, LQM, M1, M2, TS, WX, Machine, dat, fm, rate, rows, val, write_values

T_START = time.time()
WB, MACH = M1.wb, {1: M1, 2: M2}
KW, KT = pll(TS, WB, 4*WB); KTH, KOM = KT/TS, KW/TS                   # gains of the PLL in continuous time [1/s], [1/s^2]
FB = .2                                                               # fb_p [pu]
clock = lambda: print(f'[{time.time() - T_START:.0f} s]')

print('=== 1. equations of the note against the code ===')


@njit
def continuous(psi, th, wh, wf, u, i, we, n, h, k, p, Kt, Kw, wc, m, wb, fbc):
    """Runge-Kutta of lib_rhs, current i and voltage u constant in the frame of a rotor turning at we [pu]: angle error, omega_hat"""
    out = np.zeros((n, 2))
    for j in range(n):
        e0 = np.exp(1j*we*wb*h*j); e1 = e0*np.exp(.5j*we*wb*h); e2 = e1*np.exp(.5j*we*wb*h)
        a = lib_rhs(psi, th, wh, wf, u*e0, i*e0, k, p, Kt, Kw, wc, m, wb, fbc)
        b = lib_rhs(psi + h/2*a[0], th + h/2*a[1], wh + h/2*a[2], wf + h/2*a[3], u*e1, i*e1, k, p, Kt, Kw, wc, m, wb, fbc)
        c = lib_rhs(psi + h/2*b[0], th + h/2*b[1], wh + h/2*b[2], wf + h/2*b[3], u*e1, i*e1, k, p, Kt, Kw, wc, m, wb, fbc)
        d = lib_rhs(psi + h*c[0], th + h*c[1], wh + h*c[2], wf + h*c[3], u*e2, i*e2, k, p, Kt, Kw, wc, m, wb, fbc)
        psi += h/6*(a[0] + 2*b[0] + 2*c[0] + d[0]); th += h/6*(a[1] + 2*b[1] + 2*c[1] + d[1])
        wh += h/6*(a[2] + 2*b[2] + 2*c[2] + d[2]); wf += h/6*(a[3] + 2*b[3] + 2*c[3] + d[3]); out[j] = (turn_angle(we*wb*h*(j + 1) - th), wh)
    return out


@njit
def code(z, r, b, par, u, i, we, n):
    """the same with the operations of the code; the voltage is constant in the frame of the stator during a sample"""
    T, wb = par[0], par[1]; out = np.zeros((n, 2))
    for j in range(n):
        t = we*wb*j*T; lib_step(z, r, b, u*np.exp(1j*(t + .5*we*wb*T)), i*np.exp(1j*t), par); out[j] = (turn_angle(t + we*wb*T - r[TH]), r[WH])
    return out


def begin(par, th, wh, i, ph=1.):
    """state of the code with the flux of the magnets along the angle th"""
    z, r, b = lib_state(par); z[1] = z[2] = ph*np.exp(1j*th); z[3] = par[4]*i; z[0] = z[1] + z[3]; r[TH] = turn_angle(th); r[WH] = r[WF] = wh; r[STATE] = RUN
    return z, r, b


m = M2.m; i0 = M2.current(.8); we = .5; u0 = m[0]*i0 + 1j*we*(1 + m[1]*i0.real + 1j*m[2]*i0.imag); ERR = {}
for T in (TS, TS/4, TS/16):
    n = int(round(.5/T)); par = lib_par(m, WB, T); o = code(*begin(par, .9, .2, i0), par, u0, i0, we, n); k = 4 if T == TS else 1
    c = continuous(np.exp(.9j) + m[2]*i0, .9, .2, .2, u0, i0, we, n*k, T/k, FB, 0., par[11]/T, par[10]/T, 2*np.pi*20, m, WB, 1.)[k - 1::k]
    ERR[T] = np.degrees(abs(o[:, 0] - c[:, 0]).max()), abs(o[:, 1] - c[:, 1]).max()
    print(f'T = {T*1e6:5.1f} us, 0.5 s from an angle error of 52 deg and omega_hat 0.2 pu at 0.5 pu: largest difference {ERR[T][0]:.2f} deg, {ERR[T][1]:.4f} pu')
val('lcda', ERR[TS][0], 1); val('lcdb', ERR[TS/4][0], 2); val('lcdc', ERR[TS/16][0], 2)
print(f'PLL: kalman_theta {KT:.5f}, kalman_omega {KW:.4f}; K_theta {KTH:.1f} 1/s, K_omega {KOM:.0f} 1/s2, damping {KTH/2/np.sqrt(KOM):.2f}')
for k, x, nd in (('lkt', KTH, 0), ('lkw', KOM, 0), ('lktc', KT, 4), ('lkwc', KW, 2), ('lzeta', KTH/2/np.sqrt(KOM), 2), ('lratio', KOM/KTH**2, 2), ('lcomp', 2*WB*TS, 4)):
    val(k, x, nd)

print('\n=== 2. linear model of the observer of the library ===')


def poly(w, k=FB, Kt=KTH, Kw=KOM, c=0., kap=0., term=True):
    """characteristic polynomial of the note. w: speed [pu], k: fb_p, c: fb_compensation, kap: (lq - ld) i_q/psi_a, term: with its term in the flux equation"""
    K, W, g = k*WB, float(w)*WB, c*w*w/(w*w + max(.05, .7*k*abs(kap))**2)
    if not term:
        return np.poly1d([1, 0, 0])*np.poly1d([1, 2*K, K*K + W*W]) + np.poly1d([Kt, Kw])*np.poly1d([1, K, W*W - W*K*kap])
    return (np.poly1d([1, 0, 0])*np.poly1d([1, 2*K, K*K + W*W + W*K*kap])
            + np.poly1d([Kt, Kw])*np.poly1d([1 + g*kap*K/W, K*(1 + kap**2) + g*kap*K*K/W, W*W + g*(kap*K*W + K*K)]))


lrate = lambda *a, **k: -poly(*a, **k).roots.real.max()
faded = lambda w: min(1., max(0., (.4 - abs(w))/.2))
crate = lambda w, a=1e-6, mac=M1: rate(mac, w, a, mac.salient, KPSI, 1., faded(w))         # adaptive observer, form C faded
brate = lambda w: rate(M1, w, 1e-6, False, KPSI, 1., 0.)                                   # form B, the thesis
we = np.geomspace(.02, 1, 41)
dat('lrate', ['w', 'n', 'c', 'a', 'b'], [we, [lrate(w) for w in we], [lrate(w, c=1.) for w in we], [crate(w) for w in we], [brate(w) for w in we]])
for w, n in ((.05, 'a'), (.1, 'b'), (.3, 'c'), (1., 'd')):
    x = lrate(w), lrate(w, c=1.), crate(w), brate(w); print(f'{w:.2f} pu: library {x[0]:.2f} 1/s (omega^2/k {min(w*w/FB, FB/2)*WB:.2f}), with compensation {x[1]:.2f}; adaptive C faded {x[2]:.2f}, B {x[3]:.2f}')
    for k, y in zip(('lrn', 'lrc', 'lra', 'lrb'), x):
        val(k + n, y, 1 if y >= 1 else 2)
kap = lambda mac, a: (mac.m[2] - mac.m[1])*mac.current(a).imag/(1 + (mac.m[1] - mac.m[2])*mac.current(a).real) if mac.salient else (mac.m[2] - mac.m[1])*a
for v, mac in MACH.items():
    K1 = kap(mac, 1.35); W = [w for w in np.arange(.01, 1, .005) if lrate(w, kap=K1, term=False) < 0]
    worst = min((lrate(w, c=c, kap=kap(mac, a)), w, a, c) for w in np.arange(.02, 1.01, .02) for a in np.arange(-1.35, 1.36, .15) for c in (0., 1.) if w > .1)
    print(f'version {v}: kappa at 1.35 pu {K1:.3f}; without its term unstable up to {max(W):.3f} pu (k kappa = {FB*K1:.3f}); with it smallest rate above 0.1 pu {worst[0]:.2f} 1/s at {worst[1]:.2f} pu, '
          f'i {worst[2]:.2f} pu, compensation {worst[3]:.0f}'); val('lkap' + 'ab'[v - 1], K1, 2); val('lkinst' + 'ab'[v - 1], FB*K1, 2); val('lworst' + 'ab'[v - 1], worst[0], 1)


def map_rate(mac, w, a, c, T, comp=None):
    """rate of the discrete code, delays included: eigenvalues of one call in the frame of the rotor"""
    par = lib_par(mac.m, WB, T, fb_comp=c, comp=comp); i = mac.current(a); m = mac.m; rot = np.exp(1j*w*WB*T); u = (m[0]*i + 1j*w*(1 + m[1]*i.real + 1j*m[2]*i.imag))*np.exp(.5j*w*WB*T)

    def step(x):
        z, r, b = lib_state(par); z[:4] = x[0:4] + 1j*x[4:8]; r[TH], r[WH], r[WF] = x[8:11]; lib_step(z, r, b, u, i, par); y = z[:4]/rot
        return np.array([*y.real, *y.imag, turn_angle(r[TH] - w*WB*T), r[WH], r[WF]])
    z, r, b = begin(par, 0., w, i); x = np.array([*z[:4].real, *z[:4].imag, 0., w, w])
    for _ in range(40000):
        x = step(x)
    J = np.column_stack([(step(x + 1e-6*v) - step(x - 1e-6*v))/2e-6 for v in np.eye(11)])
    return -np.log(abs(np.linalg.eigvals(J)).max())/T, np.degrees(-x[8])


for w in (.3, 1.):
    a, b = map_rate(M1, w, 1., 1., TS), map_rate(M1, w, 1., 1., TS, comp=0.)
    print(f'discrete code at {w} pu: rate {a[0]:.2f} 1/s (continuous {lrate(w, c=1., kap=kap(M1, 1.)):.2f}), steady angle {a[1]:.3f} deg; without phase compensation {b[0]:.2f}, {b[1]:.2f} deg')
val('ldrate', a[0], 1); val('ldang', abs(a[1]), 2); val('lnocomp', abs(b[1]), 1)
clock()

print('\n=== 3. initial conditions ===')


@njit(parallel=True)
def settle(TH0, WH0, w, i, u, par, N):
    """angle error [deg], relative speed error at the end and time after which they stay below 1 deg and 1 %"""
    T, wb, lq, ph = par[0], par[1], par[4], par[5]; res = np.zeros((len(TH0), 3))
    for j in prange(len(TH0)):
        z = np.zeros(NZ, np.complex128); r = np.zeros(NR); b = np.zeros((2, NMAX), np.complex128); r[SIGN] = 1.; r[WEIGHT] = 1.; r[STATE] = RUN; ts = 0.; d = 0.
        z[1] = z[2] = ph*np.exp(1j*TH0[j]); z[3] = lq*i; z[0] = z[1] + z[3]; r[TH] = TH0[j]; r[WH] = r[WF] = WH0[j]
        for n in range(N):
            t = w*wb*n*T; lib_step(z, r, b, u*np.exp(1j*(t + .5*w*wb*T)), i*np.exp(1j*t), par); d = abs(np.degrees(turn_angle(r[TH] - t - w*wb*T)))
            if d > 1. or abs(r[WH]/w - 1) > .01:
                ts = (n + 1)*T
        res[j] = (d, abs(r[WH]/w - 1), ts)
    return res


G = np.array([(a, w) for a in np.radians(np.arange(-180., 180., 15.)) for w in np.arange(-1, 2.51, .25)])
for w, T, n in ((.1, 5., 'a'), (.3, 1.5, 'b'), (1., 1.5, 'c')):
    res = {}
    for v, mac in MACH.items():
        for a in (-1., 1.):
            for c in (0., 1.):
                i = mac.current(a); m = mac.m; par = lib_par(m, WB, TS, fb_comp=c)
                r = settle(G[:, 0], w*G[:, 1], w, i, m[0]*i + 1j*w*(1 + m[1]*i.real + 1j*m[2]*i.imag), par, int(T/TS)); ok = (r[:, 0] < 1) & (r[:, 1] < .01)
                res[v, a, c] = ok.sum(), r[ok, 2].max() if ok.any() else np.nan
    print(f'{w} pu: ' + '; '.join(f'v{v} i {a:+.0f} c {c:.0f}: {x[0]} of {len(G)}, up to {x[1]:.2f} s' for (v, a, c), x in res.items()))
    for c in (0., 1.):
        val('lic' + n + 'nc'[int(c)], str(min(x[0] for k, x in res.items() if k[2] == c))); val('lict' + n + 'nc'[int(c)], max(x[1] for k, x in res.items() if k[2] == c), 1)
clock()

print('\n=== 4. errors at constant speed ===')
quiet = dict(sens=(0., 0., 0., 0.), dv=0., uh=0., ready=True, ta=TW, tend=4.)
end = lambda o, n=4000: o[-n:].mean(0)


def steady(mac, w, i, wrong, k=FB, kpsi=KPSI, wx=WX, T=TS):
    """closed forms of the note, i: current in the estimated frame [pu]: angle error [deg] of the library without and with compensation and of the
    thesis (form B), error of omega_hat of the thesis [%]"""
    rs, ld, lq, ph = mac.m; rh, ldh, lqh, phh = (x*y for x, y in zip(mac.m, wrong)); pa = ph + (ld - lq)*i.real; pah = phh + (ldh - lqh)*i.real
    d = (rs - rh)*i + 1j*w*(lq - lqh)*i; kp = (lqh - ldh)*i.imag/pah; late = k*2*w*WB*T*pah       # late: the two samples of delay of psi_r
    lib = lambda k: np.degrees((d.real + k/w*(w*(pah - pa) - d.imag - late + kp*d.real))/(w*pa)); ep = pah - pa - d.imag/w
    return lib(k), lib(k*(1 - w*w/(w*w + max(.05, .7*k*abs(kp))**2))), np.degrees((d.real + kpsi*ep)/(w*pa)), -100*wx/WB*kpsi*ep/(w*w*pah)


CHECK = ((1, .3, 1., (.8, 1, 1, 1)), (1, 1., -1., (.5, 1, 1, 1)), (2, .3, 1., (1, 1, 1, .95)), (2, .3, -1., (1.2, 1, 1, 1)), (2, .5, 1., (1, 1, .95, 1)))
jobs = [((kind, MACH[v]), dict(quiet, speed=w, load=a*1., w0=w, wrong=x, fb_comp=c)) for v, w, a, x in CHECK for kind, c in ((0, 0.), (0, 1.), (1, 0.))]
res = many(jobs); worst = 0.
for n, (v, w, a, x) in enumerate(CHECK):
    o = [end(res[3*n + k][1]) for k in range(3)]; f = steady(MACH[v], w, complex(*o[0][8:10]), x); h = steady(MACH[v], w, complex(*o[2][8:10]), x)
    print(f'version {v}, {w} pu, torque {a:+.0f}, believed {x}: library angle {o[0][3]:+.2f} (formula {f[0]:+.2f}), compensated {o[1][3]:+.2f} ({f[1]:+.2f}), speed {100*(o[0][2]/o[0][0] - 1):+.4f} %; '
          f'adaptive {o[2][3]:+.2f} ({h[2]:+.2f} B), omega_hat {100*(o[2][2]/o[2][0] - 1):+.3f} % ({h[3]:+.3f} B), with x0 {100*(o[2][1]/o[2][0] - 1):+.4f} %')
    worst = max(worst, abs(o[0][3] - f[0]), abs(o[1][3] - f[1]))
val('lstdiff', worst, 2); print(f'largest difference between runs and closed forms of the library: {worst:.2f} deg')
val('lleak', np.degrees(.08/np.sqrt(1 + .08*(.08 + FB))), 1)
for w, n in ((1., 'a'), (.3, 'b')):
    o = end(many([((0, M1), dict(quiet, speed=w, load=0., w0=w, p=(.08, .08), fb_comp=0.))])[0][1]); print(f'p = 0.08 (default of inv_psm), no load, {w} pu: angle {o[3]:.2f} deg'); val('lleak' + n, abs(o[3]), 1)
clock()
print('\n=== 5. injection ===')


@njit
def locked(m, par, deg, noise, lsb, n):
    """rotor locked at angle zero, estimated frame fixed deg degrees behind it, current of the load zero: mean and standard deviation of the measured
    error [deg], amplitudes of the current along d and q [pu]"""
    T, wb, nh = par[0], par[1], int(par[16]); rs, ld, lq, ph = m; r = np.zeros(NR); z = np.zeros(NZ, np.complex128); b = np.zeros((2, NMAX), np.complex128)
    r[SIGN] = 1.; r[STATE] = 2.; e = np.exp(-1j*np.radians(deg)); i = 0j; us = 0j; x = np.zeros(n); a = np.zeros(4); np.random.seed(1)
    for k in range(n + 20*nh):
        y = i + noise*(np.random.normal() + 1j*np.random.normal()); y = lsb*(np.round(y.real/lsb) + 1j*np.round(y.imag/lsb)) if lsb > 0 else y
        idq = y*np.conj(e); inject(r, z, b, y, idq, e, par); un = r[UHF]*e
        if k >= 20*nh:
            x[k - 20*nh] = np.degrees(r[DHF]); w = np.conj(e)*i; a[0] = max(a[0], w.real); a[1] = min(a[1], w.real); a[2] = max(a[2], w.imag); a[3] = min(a[3], w.imag)
        for _ in range(4):
            j = i + T/8*wb*((us.real - rs*i.real)/ld + 1j*(us.imag - rs*i.imag)/lq); i += T/4*wb*((us.real - rs*j.real)/ld + 1j*(us.imag - rs*j.imag)/lq)
        us = un
    return x.mean(), x.std(), (a[0] - a[1])/2, (a[2] - a[3])/2


def ratio(mac, deg):
    """angle that the injection gives for an error deg, closed form of the note, both in degrees"""
    d = np.radians(deg); _, ld, lq, _ = mac.m; return np.degrees(lq*np.sin(d)*np.cos(d)/(lq*np.cos(d)**2 + ld*np.sin(d)**2))


LIST5 = [(v, inv) for v in MACH for inv in INV]; lines = []
HF5 = [(v, inv, fh) for v in MACH for inv, fh in (('igbt', 500.), ('sic', 1000.), ('sic', 500.))]      # the last one only in this section
par5 = lambda mac, inv, uh=None, fh=None, **k: lib_par(mac.m, WB, INV[inv][0], uh=(.4 if mac.salient else .8) if uh is None else uh, fh=fh or INV[inv][2], **k)
g = np.arange(-90, 91, 10.); dat('hfcurve', ['d', 'a', 'b'], [g] + [[np.clip(locked(MACH[v].m, par5(MACH[v], 'igbt'), x, 0., 0., 160)[0], -28.65, 28.65) for x in g] for v in MACH])
g = np.linspace(-90, 90, 181); dat('hfline', ['d', 'a', 'b'], [g, np.clip(ratio(M1, g), -28.65, 28.65), np.clip(ratio(M2, g), -28.65, 28.65)])
print('largest difference between the runs and the closed form up to 30 deg: %.2f deg' % max(abs(locked(MACH[v].m, par5(MACH[v], i), x, 0., 0., 160)[0] - ratio(MACH[v], x)) for v, i in LIST5 for x in (-30., -10., 5., 20.)))
std = lambda r: r[1][int(2./r[0][1]):, 3].std()
W5 = np.array(many([((kind, MACH[v], inv), dict(speed=0., load=.3, ta=TW, tend=12., thr=20., fh=fh)) for v, inv, fh in HF5 for kind in (0, 1)], lambda r: (std(r), abs(r[1][int(2./r[0][1]):, 3]).max()))).reshape(-1, 2, 2)
for (v, inv, fh), y5 in zip(HF5, W5):
    mac = MACH[v]; par = par5(mac, inv, fh=fh); x = locked(mac.m, par, 0., .003, LSB/mac.ib, 40000); y = locked(mac.m, par, 5., 0., 0., 160); N = int(par[16]); idh = par[15]*WB*par[0]/(2*np.sin(np.pi/N)*mac.m[1])
    iq1 = idh*(1 - mac.m[1]/mac.m[2])*np.radians(1)
    print(f'version {v}, {inv}: {par[15]*mac.ub:.0f} V, {1/(N*par[0]):.0f} Hz, {N} samples; current along d {y[2]*mac.ib:.1f} A (formula {idh*mac.ib:.1f}), along q {iq1*mac.ib:.3f} A per degree; noise of the measured error {x[1]:.2f} deg rms, mean {x[0]:.2f}')
    sg = np.degrees(mac.m[2]/(mac.m[2] - mac.m[1])*np.hypot(.003, LSB/mac.ib/np.sqrt(12))/idh*np.sqrt(2.5*60.*par[0]))      # closed form: after the loop
    print(f'   angle at zero speed: closed form {sg:.2f} deg rms, runs {y5[0, 0]:.2f} (library), {y5[1, 0]:.2f} (adaptive); largest in 10 s {y5[:, 1].max():.1f}')
    lines.append(f'{v} & ' + ('IGBT' if inv == 'igbt' else 'SiC') + f' & {fm(par[15]*mac.ub, 0)} & {fm(1/(N*par[0]), 0)} & {N} & {fm(idh*mac.ib, 1)} & {fm(iq1*mac.ib, 2)} & {fm(x[1], 1)} & {fm(sg, 2)} & {fm(y5[0, 0], 2)} \\\\')
rows('table_hf', lines); val('lsb', LSB, 2)
PROFILE = dict(tend=5., speed=((0, 1.2, 2.2, 3., 4., 5.), (0, 0, .3, .3, -.3, -.3)), load=((0, .9, .95, 5.), (0, 0, 1, 1)))
ANG = np.arange(-180, 180, 15.)


def start_of(t, o):
    k = np.nonzero(o[:, 5] != RUN)[0]; return (k[-1] + 1 if len(k) else 0), t[1]


def summary(r):
    """start time, largest angle error from 0.05 s after the start, largest speed error, movement before the start [deg of the shaft]"""
    t, o = r; k, T = start_of(t, o)
    if k >= len(t) - 10:
        return np.inf, np.inf, np.inf, 0.
    e = o[k + int(.05/T):]; return t[k], abs(e[:, 3]).max(), 100*abs(e[:, 1] - e[:, 0]).max(), np.degrees(abs(np.cumsum(o[:k, 0])*T*WB).max())/M1.pp


jobs = [((kind, MACH[v], inv), dict(PROFILE, thr=a)) for kind in (0, 1) for v, inv in LIST5 for a in ANG]; S = np.array(many(jobs, summary)).reshape(2, 4, len(ANG), 4)
for kind, n in ((0, 'library '), (1, 'adaptive')):
    for j, (v, inv) in enumerate(LIST5):
        x = S[kind, j]; print(f'{n} version {v} {inv}: {np.isfinite(x[:, 1]).sum()} of {len(ANG)} starts; start at {x[:, 0].min():.2f} to {x[:, 0].max():.2f} s; largest angle error {x[:, 1].max():.1f} deg, speed {x[:, 2].max():.1f} %, shaft moved up to {x[:, 3].max():.1f} deg')
    val('lsok' + 'la'[kind], str(int((np.isfinite(S[kind, :, :, 1]) & (S[kind, :, :, 1] < 30)).sum()))); val('lsmax' + 'la'[kind], S[kind, :, :, 0].max(), 2); val('lsmin' + 'la'[kind], S[kind, :, :, 0].min(), 2)
    val('lsang' + 'la'[kind], S[kind, :, :, 1].max(), 1); val('lsspd' + 'la'[kind], S[kind, :, :, 2].max(), 1); val('lsmove' + 'la'[kind], S[kind, :, :, 3].max(), 1)
val('lsnum', str(S.shape[1]*S.shape[2]))
M85, M95 = (Machine(x*M1.lq - LF, LQM) for x in (.85, .95))            # Ld/Lq = 0.85 and 0.95 seen from the inverter
for n, mac in (('a', M85), ('b', M95)):
    for uh in (.8,):
        x = np.array(many([((0, mac), dict(PROFILE, thr=a, uh=uh)) for a in ANG], summary))
        print(f'library, Ld/Lq {mac.ld/mac.lq:.2f}, {uh*mac.ub:.0f} V: start at {x[:, 0].max():.2f} s, largest angle error {x[:, 1].max():.1f} deg, speed {x[:, 2].max():.1f} %'); val('lsat' + n, x[:, 1].max(), 1)
FROM0 = dict(speed=((0, .9, 4., 9.), (0, 0, 1., 1.)), load=.2, ta=TW, tend=4.); SIC = (('igbt', {}), ('sic', {}), ('sic', dict(fh=500.)), ('sic', dict(dv=0.)), ('sic', dict(sens=(0., 0., 0., 0.))))
x = np.array(many([((kind, MACH[v], inv), dict(FROM0, thr=a, **k)) for inv, k in SIC for kind in (0, 1) for v in MACH for a in range(0, 360, 45)], summary))[:, 1].reshape(5, 2, -1)
for (inv, k), y, n in zip(SIC, x, 'abcde'):
    print(f'turbine from rest at the limit of the current, {inv} {k}: largest angle error, median {np.median(y[0]):.1f} (library), {np.median(y[1]):.1f} deg (adaptive), largest {y.max():.1f} deg, {y.size} starts'); val('hfs' + n, np.median(y), 1)
x = np.array(many([((kind, MACH[v], 'sic'), dict(PROFILE, thr=a, fh=500.)) for kind in (0, 1) for v in MACH for a in ANG], summary))
print(f'SiC with 500 Hz: {(x[:, 1] < 30).sum()} of {len(x)} starts with the rated load, largest angle error {x[:, 1].max():.1f} deg'); val('hfok', str(int((x[:, 1] < 30).sum()))); val('hfnum', str(len(x))); val('hfmax', x[:, 1].max(), 1)
TURN = (-1., -.6, -.3, .3, .6, 1.)                                    # rotor already turning [pu]


def caught(r):
    """angle error when the start ends, largest one from 50 ms later, largest current before"""
    t, o = r; k, T = start_of(t, o)
    return (np.inf,)*3 if k >= len(t) - 10 else (abs(o[k, 3]), abs(o[k + int(.05/T):, 3]).max(), np.hypot(o[:k, 8], o[:k, 9]).max())


x = np.array(many([((0, MACH[v], inv), dict(speed=w, w0=w, ta=TW, tend=.8, thr=a)) for w in TURN for v, inv in LIST5 for a in range(0, 360, 45)], caught))
print(f'library, rotor already turning from {TURN[0]} to {TURN[-1]} pu, {len(x)} runs: angle error {x[:, 0].max():.1f} deg when it becomes known, {x[:, 1].max():.1f} deg from 50 ms later; current before up to {x[:, 2].max():.2f} pu')
val('catn', str(len(x))); val('cata', x[:, 0].max(), 1); val('catb', x[:, 1].max(), 1); val('cati', x[:, 2].max(), 2)
a = many([((0, M2), dict(PROFILE, thr=120.))])[0]; t = a[0]
q = slice(0, int(.6/t[1]), 16); dat('cmp_first', ['t', 'w', 'wh', 'e', 's', 'i'], [1e3*t[q], a[1][q, 0], a[1][q, 2], a[1][q, 3], a[1][q, 5], a[1][q, 10]])
clock()
write_values('values_lib', 'psm_library_analysis.py')
