#!/usr/bin/env python3
"""Sensorless induction motor drive of a fan: machine, fan, inverter, observers, control and start sequence.

Per unit of the machine (peak phase values, omega_b = 2 pi f_N), time in seconds, space vectors as complex numbers in the
stationary frame, amplitude invariant. The motor is the 22 kW machine used in the library to test the fan block
`propeller` (constants that give the rated point of an ABB M3BP 180MLB 4), the fan has the laws and the values of that
block. The inverter is an average model: one voltage per sample of the control, with the error of the dead time and of the
semiconductors. The machine has a main inductance that saturates; the control does not know it.

Two observers can be put in the loop:
  * `bemf_obsv`: the observer of the library for the PMSM (C code, library/user_defined_functions/ccaller/src/bemf_obsv.c),
    line by line, used by `im_obsv` with the leakage inductance and with the flux amplitude of the current model;
  * `ekf_step`: the extended Kalman filter of the library (ekf_im_step.m, rev. 01) with its default covariances.

check_drive.py compares machine and observers with independent references; im_fan_cases.py runs the cases of the note.
"""
from collections import namedtuple

import numpy as np
from numba import njit

# ------------------------------------------------------------------------------------------------ data
Motor = namedtuple('Motor', 'rs rr lls llr lm ksat nsat psi0 wb pp ub ib tb')
Fan = namedtuple('Fan', 'j t_nom w_nom t_brk t_c w_brk t_wind')
Inverter = namedtuple('Inverter', 'udc v_err i_zero r_on')
Known = namedtuple('Known', 'rs lsig kr lm alpha v_comp i_zero tau_m')          # what the control believes
Meas = namedtuple('Meas', 'noise off_a off_b gain_a')
Ctrl = namedtuple('Ctrl', 'ts wc_i g wn_pll d_pll w_flt psi_ref i_max p_min kp_w ki_w kp_psi ki_psi u_margin i_c t_c '
                          'w_c i_dc t_dc k_dc i_if a_if w_sw ramp w_target t_target2 w_target2 w_lim t_lost t_pause observer')
COLS = 't w w_h psi psi_h dang te tl i id iq u mode w_ref ws p tries'.split()
CATCH, DC, IMPOSED, CLOSED, OFF = 0, 1, 2, 3, 4                                 # phases of the sequence

U_N, I_N, F_N, POLE_PAIRS = 400.0, 40.9, 50.0, 2                                # V line to line, A rms, Hz
R_S, R_R, L_S, L_M = 0.15, 0.103, 37.7e-3, 36.2e-3                              # ohm, H (L_r = L_s)
J_MOTOR, J_FAN = 0.195, 2.0                                                     # kg m2
R_ON = 0.012                                                                    # ohm, semiconductors
N_DELAY = 3.0                                                                   # samples between z[2] and the present one


def motor(ksat=0.25, nsat=6.0):
    """ksat: share of the magnetizing current at rated flux that is due to saturation."""
    ub, ib, wb = U_N*np.sqrt(2/3), I_N*np.sqrt(2), 2*np.pi*F_N
    zb, lb = ub/ib, ub/ib/wb
    return Motor(R_S/zb, R_R/zb, (L_S - L_M)/lb, (L_S - L_M)/lb, L_M/lb, ksat, nsat, 0.95, wb, float(POLE_PAIRS), ub, ib,
                 1.5*POLE_PAIRS*ub/wb*ib)


def fan(j=J_FAN, t_brk=7.0, t_c=2.0, n_wind=0.0, rho=1.0):
    """Block propeller of the library: 22 kW at 1500 r/min with the friction, quadratic torque, breakaway, wind."""
    w_nom = 1500*np.pi/30
    t_nom = 22e3/w_nom - t_c
    ww = n_wind*np.pi/30
    return Fan(j + J_MOTOR, t_nom*rho, w_nom, t_brk, t_c, 0.1,
               t_nom*rho*(ww/w_nom)*abs(ww/w_nom) + t_c*np.tanh(ww/0.01))


def known(m, e_rs=1.0, e_rr=1.0, e_lm=1.0, e_lsig=1.0, v_comp=0.0, i_zero=1.0, j=J_FAN + J_MOTOR):
    """Parameters of the control: those of the machine times an error."""
    lsig = m.lm + m.lls - m.lm**2/(m.lm + m.llr)
    lm = m.lm*e_lm
    lr = lm + m.llr
    return Known((m.rs + R_ON*m.ib/m.ub)*e_rs, lsig*e_lsig, lm/lr, lm, m.rr*e_rr/lr, v_comp, i_zero, j*(m.wb/m.pp)/m.tb)


# ------------------------------------------------------------------------------------------------ machine, fan, inverter
@njit(cache=True)
def main_flux(m, s_abs, x):
    """|psi_s/lls + psi_r/llr| = psi_m (1/lls + 1/llr) + i_m(psi_m), solved with Newton from the last value x."""
    k0 = 1/m.lls + 1/m.llr
    for _ in range(12):
        p = (x/m.psi0)**m.nsat
        dx = (x*(k0 + ((1 - m.ksat) + m.ksat*p)/m.lm) - s_abs)/(k0 + ((1 - m.ksat) + m.ksat*(m.nsat + 1)*p)/m.lm)
        x -= dx
        if abs(dx) < 1e-10:
            break
    return x


@njit(cache=True)
def currents(m, ps, pr, guess):
    s = ps/m.lls + pr/m.llr
    a = abs(s)
    pm = main_flux(m, a, guess)
    pmv = pm*s/a if a > 1e-12 else 0j
    return (ps - pmv)/m.lls, (pr - pmv)/m.llr, pm


@njit(cache=True)
def fan_torque(f, w):
    """Nm asked by the fan at the mechanical speed w (rad/s): air, wind, friction with breakaway torque."""
    x = w/(np.sqrt(2.0)*f.w_brk)
    return (f.t_nom*(w/f.w_nom)*abs(w/f.w_nom) - f.t_wind
            + np.sqrt(2*np.exp(1.0))*(f.t_brk - f.t_c)*np.exp(-x*x)*x + f.t_c*np.tanh(w/(f.w_brk/10)))


@njit(cache=True)
def square_waves(i, v, i_zero):
    """Space vector of three square waves of amplitude v with the signs of the phase currents (linear below i_zero)."""
    a = i.real
    b = -0.5*i.real + 0.5*np.sqrt(3.0)*i.imag
    c = -a - b
    a, b, c = [min(max(y/i_zero, -1.0), 1.0) for y in (a, b, c)]
    return v*complex((2*a - b - c)/3, (b - c)/np.sqrt(3.0))


@njit(cache=True)
def deriv(m, f, inv, ps, pr, w, u, guess):
    i, ir, pm = currents(m, ps, pr, guess)
    um = u - square_waves(i, inv.v_err, inv.i_zero) - inv.r_on*i
    te = (ps.conjugate()*i).imag
    return (m.wb*(um - m.rs*i), m.wb*(-m.rr*ir + 1j*w*pr),
            (te*m.tb - fan_torque(f, w*m.wb/m.pp))/f.j*m.pp/m.wb, pm)


@njit(cache=True)
def plant(m, f, inv, ps, pr, w, u, guess, h, n):
    """n Runge-Kutta steps of length h with constant voltage command u."""
    for _ in range(n):
        a1, b1, c1, guess = deriv(m, f, inv, ps, pr, w, u, guess)
        a2, b2, c2, guess = deriv(m, f, inv, ps + 0.5*h*a1, pr + 0.5*h*b1, w + 0.5*h*c1, u, guess)
        a3, b3, c3, guess = deriv(m, f, inv, ps + 0.5*h*a2, pr + 0.5*h*b2, w + 0.5*h*c2, u, guess)
        a4, b4, c4, guess = deriv(m, f, inv, ps + h*a3, pr + h*b3, w + h*c3, u, guess)
        ps += h/6*(a1 + 2*a2 + 2*a3 + a4)
        pr += h/6*(b1 + 2*b2 + 2*b3 + b4)
        w += h/6*(c1 + 2*c2 + 2*c3 + c4)
    return ps, pr, w, guess


@njit(cache=True)
def coast(m, f, pr, w, h, n):
    """Inverter off: no stator current, the rotor flux decays and turns with the rotor."""
    for _ in range(n):
        pr *= np.exp(h*m.wb*complex(-m.rr/(m.lm + m.llr), w))
        w += h*(-fan_torque(f, w*m.wb/m.pp))/f.j*m.pp/m.wb
    ps = pr*(m.lm/(m.lm + m.llr))
    return ps, pr, w, abs(ps)


# ------------------------------------------------------------------------------------------------ observers
@njit(cache=True)
def wrap(x):
    return (x + np.pi) % (2*np.pi) - np.pi


@njit(cache=True)
def bemf_obsv(z, a, u, i, psi_m, g, rs, lsig, wb, ts, wn, damping, w_flt):
    """One step of bemf_obsv (library, C) with one set of gains and no leak.
    z = [stator flux, leakage flux, rotor flux in two steps of delay], a = [angle, speed, filtered speed].
    At the call for the sample n, z[2] is the flux of the sample n - 3: the phase compensation must cover three samples.
    u: voltage applied up to the sample of the current i. psi_m: amplitude that the flux should have.
    Before the call a[0] is the angle at the sample of i, after the call it is the prediction for the next one."""
    ps = z[0] + wb*ts*(g*(psi_m*np.exp(1j*a[0]) - z[2]) + u - rs*i)
    pr = z[0] - z[1]
    d = wrap(np.arctan2(z[2].imag, z[2].real) + N_DELAY*wb*ts*a[2] - a[0])      # phase_compensation_omega = N_DELAY*wb*ts
    w = a[1] + wn*wn*ts*d/wb
    a[0] = wrap(a[0] + a[1]*wb*ts + 2*damping*wn*ts*d)
    a[1] = w
    a[2] += ts*w_flt*(w - a[2])
    z[0], z[1], z[2], z[3] = ps, lsig*i, z[3], pr


@njit(cache=True)
def im_obsv(z, a, s, u, i, k, c, wb):
    """bemf_obsv on an induction motor (in C: ../c/im_obsv.c). s = [rotor flux of the current model, slip]; z, a, u and i
    as in bemf_obsv. Returns angle and speed of the rotor flux, its amplitude and the current in its frame."""
    th, ws = a[0], a[2]
    idq = i*np.exp(-1j*th)
    bemf_obsv(z, a, u, i, k.kr*s[0], c.g, k.rs, k.lsig, wb, c.ts, c.wn_pll, c.d_pll, c.w_flt)
    s[0] += c.ts*wb*k.alpha*(k.lm*idq.real - s[0])                              # current model: amplitude only
    a[1], a[2] = min(max(a[1], -c.w_lim), c.w_lim), min(max(a[2], -c.w_lim), c.w_lim)
    psi = abs(z[2])/k.kr
    s[1] += c.ts*c.w_flt*(k.alpha*k.lm*idq.imag/max(psi, 0.1) - s[1])
    return th, ws, psi, idq


@njit(cache=True)
def ekf_step(x, p, u, y, q, r, k, wb, ts):
    """One step of the extended Kalman filter of the library (ekf_im_step.m, rev. 01, first order covariance)."""
    b = k.kr/k.lsig
    g = k.rs/k.lsig + b*k.alpha*k.lm
    a, lm, kr, tm = k.alpha, k.lm, k.kr, k.tau_m
    ia, ib, pa, pb, om, tl = x
    f = np.array([wb*(-g*ia + b*a*pa + b*om*pb + u.real/k.lsig), wb*(-g*ib + b*a*pb - b*om*pa + u.imag/k.lsig),
                  wb*(a*lm*ia - a*pa - om*pb), wb*(a*lm*ib - a*pb + om*pa), (kr*(pa*ib - pb*ia) - tl)/tm, 0.0])
    j = np.zeros((6, 6))
    j[0, 0] = j[1, 1] = -wb*g
    j[0, 2] = j[1, 3] = wb*b*a
    j[0, 3], j[1, 2] = wb*b*om, -wb*b*om
    j[0, 4], j[1, 4] = wb*b*pb, -wb*b*pa
    j[2, 0] = j[3, 1] = wb*a*lm
    j[2, 2] = j[3, 3] = -wb*a
    j[2, 3], j[3, 2] = -wb*om, wb*om
    j[2, 4], j[3, 4] = -wb*pb, wb*pa
    j[4, 0], j[4, 1], j[4, 2], j[4, 3], j[4, 5] = -kr*pb/tm, kr*pa/tm, kr*ib/tm, -kr*ia/tm, -1/tm
    xp = x + ts*f + ts**2/2*(j @ f)
    t = np.eye(6) + ts*j
    pp = t @ p @ t.T + np.diag(q)
    s00, s01, s11 = pp[0, 0] + r, pp[0, 1], pp[1, 1] + r
    gain = pp[:, 0:2].copy() @ (np.array([[s11, -s01], [-s01, s00]])/(s00*s11 - s01*s01))
    x = xp + gain @ np.array([y.real - xp[0], y.imag - xp[1]])
    c = np.eye(6)
    c[:, 0:2] -= gain
    p = c @ pp @ c.T + r*(gain @ gain.T)
    return x, (p + p.T)/2


def ekf_noise(m, k, ts):
    """Covariances with the defaults of ekf_im_setup: 1 A rms of noise, 2 % of voltage error."""
    qi = (ts*m.wb*0.02/k.lsig)**2
    return np.array([qi, qi, 1e-10, 1e-10, 1e-10, 1e-6]), (1/m.ib)**2


# ------------------------------------------------------------------------------------------------ drive
@njit(cache=True)
def simulate(m, f, inv, k, me, c, q, r, t_end, w0, first, sub, seed, nout, t_off, t_on):
    """Drive from t = 0 with the fan at the speed w0. first: first phase (CATCH, DC). Between t_off and t_on the inverter
    is off, then the sequence starts again from first. One row of COLS every nout samples."""
    np.random.seed(seed)
    ts, wb, tw = c.ts, m.wb, c.ts*m.wb
    n = int(round(t_end/ts))
    out = np.empty((n//nout + 1, 17))
    ps, pr, w, guess = 0j, 0j, w0, 0.0                                          # machine
    u1, u2, c1 = 0j, 0j, 0j                                                     # commands of the last two samples
    w_ini = c.w_c if first == CATCH else 0.0                                    # the PLL pulls in better from there
    z, a, s = np.zeros(4, np.complex128), np.array([0.0, w_ini, w_ini]), np.zeros(2)              # observer
    x, p = np.array([0.0, 0.0, 1e-3, 0.0, 0.0, 0.0]), np.eye(6)*1e-4            # Kalman filter
    ii, iw, ipsi, psi_max, psi_r, w_ref = 0j, 0.0, 0.0, c.psi_ref, 0.0, 0.0     # regulators
    th_x, w_x, mode, tm = 0.0, 0.0, first, 0.0                                  # imposed angle and speed, phase
    lost, t_rest, tries, t_brake, after = 0.0, -1.0, 0, c.t_dc, first           # supervision
    kp, ki = c.wc_i*k.lsig/wb, c.wc_i**2*k.lsig/wb/6
    u_lim = inv.udc/np.sqrt(3.0)/m.ub
    row = 0
    for n_ in range(n):
        t = n_*ts
        i, _, guess = currents(m, ps, pr, guess)
        im = complex(i.real*me.gain_a + me.off_a + me.noise*np.random.normal(), i.imag + me.off_b + me.noise*np.random.normal())

        # ---- observer: angle th of the rotor flux at this sample, amplitude psi, speeds
        if c.observer == 0:
            th, ws, psi, idq = im_obsv(z, a, s, u2, im, k, c, wb)
            w_h = ws - s[1]
        else:
            x, p = ekf_step(x, p, u2, im, q, r, k, wb, ts)
            x[4] = min(max(x[4], -c.w_lim), c.w_lim)
            psi, th = np.hypot(x[2], x[3]), np.arctan2(x[3], x[2])
            idq = im*np.exp(-1j*th)
            s[1] += ts*c.w_flt*(k.alpha*k.lm*idq.imag/max(psi, 0.1) - s[1])
            w_h = x[4]
            ws = w_h + s[1]

        # ---- sequence
        tm += ts
        lost = lost + ts if mode == CLOSED and (w_h < 0.5*c.w_sw or psi < 0.5*psi_r) else 0.0
        if lost > c.t_lost or (mode != OFF and t_off <= t < t_on):              # stall, flux lost or mains lost: stop,
            tries += lost > c.t_lost                                            # wait for the flux to decay, start again
            t_rest, lost, after = t + c.t_pause, 0.0, first
        elif mode == CATCH and (tm >= c.t_c or (tm > 0.1 and psi > 0.9*c.psi_ref)):
            tm, seen = 0.0, psi > 0.5*c.psi_ref                                 # with less flux the speed is not valid
            if seen and w_h > c.w_sw:                                           # it turns forward: go on from there
                mode, psi_r, ipsi, iw, w_ref = CLOSED, psi, psi/k.lm, 0.0, w_h
            else:                                                               # stopped, slow or backward: brake
                mode, th_x, w_x, ii = DC, th, 0.0, u1*np.exp(-1j*th)
                t_brake = c.t_dc + c.k_dc*(w_h if seen else 0.4)**2
                if not seen or abs(w_h) > 0.05:                                 # it turns: first without flux, or the
                    t_rest, after = t + c.t_pause, DC                           # braking sends energy to the DC link
        elif mode == DC and tm >= t_brake:
            mode, tm = IMPOSED, 0.0
        elif mode == IMPOSED and w_x >= c.w_sw:
            mode, tm = CLOSED, 0.0
            ii = u1*np.exp(-1j*th) - 1j*ws*(k.lsig*idq + k.kr*psi)              # bumpless: same voltage, same currents
            psi_r, ipsi, iw, w_ref = psi, idq.real, idq.imag, w_h
        if t < t_rest or t_off <= t < t_on:
            mode, tm = OFF, 0.0
        elif mode == OFF:
            mode, tm, ii, th_x, w_x = after, 0.0, 0j, 0.0, 0.0
            z[:], a[:], s[:] = 0j, 0.0, 0.0
            a[1:] = c.w_c if mode == CATCH else 0.0
            x, p = np.array([0.0, 0.0, 1e-3, 0.0, 0.0, 0.0]), np.eye(6)*1e-4

        # ---- references of the currents
        if mode == CLOSED:
            goal = c.w_target if t < c.t_target2 else c.w_target2
            psi_max = min(max(psi_max + 3*ts*(u_lim*c.u_margin - abs(u1)), 0.3), c.psi_ref)      # voltage limit
            psi_r += min(max(psi_max - psi_r, -2*ts), 2*ts)
            ipsi = min(max(ipsi + ts*c.ki_psi*(psi_r - psi), 0.0), 1.0)
            idr = min(max(ipsi + c.kp_psi*(psi_r - psi), 0.0), 1.0)
            ew = w_ref - w_h
            iqr = c.kp_w*ew + iw
            low = -min(c.p_min/max(abs(w_h)*k.kr*psi, 1e-3), 0.1)               # power that may go back to the DC link
            iqs = min(max(iqr, low), np.sqrt(max(c.i_max**2 - idr**2, 0.01)))
            iw += ts*(c.ki_w*ew + 20*(iqs - iqr))
            dw = min(max(goal - w_ref, -c.ramp*ts), c.ramp*ts)
            if (iqr <= iqs or dw < 0) and (iqr >= iqs or dw > 0):               # at a limit of the current the ramp waits
                w_ref += dw
            ref = complex(idr, iqs)
        elif mode == CATCH:
            ref = complex(c.i_c*min(tm/0.02, 1.0), 0.0)                         # only magnetizing, along the flux
        else:
            if mode == IMPOSED:
                w_x = min(w_x + c.a_if*ts, c.w_sw)
                th_x += w_x*tw
            goal = c.i_if if mode == IMPOSED else c.i_dc
            ref = complex(goal, 0.0) if first == CATCH or mode == IMPOSED else complex(goal*min(tm/0.05, 1.0), 0.0)

        # ---- current regulators in the frame of the flux, or in the imposed one
        if mode in (CLOSED, CATCH):
            ang, wd, meas, ff = th, ws, idq, 1j*ws*(k.lsig*idq + k.kr*psi)
        else:
            ang, wd, meas, ff = th_x, w_x, im*np.exp(-1j*th_x), 0j
        ud = kp*(ref - meas) + ii + ff
        us = ud if abs(ud) <= u_lim else ud/abs(ud)*u_lim
        ii += ts*(ki*(ref - meas) + (us - ud)*c.wc_i)
        cmd = us*np.exp(1j*(ang + 1.5*wd*tw))
        if mode == OFF:
            ii, cmd = 0j, 0j

        if n_ % nout == 0:
            d = wrap(th - np.arctan2(pr.imag, pr.real)) if abs(pr) > 1e-3 else 0.0
            out[row] = (t, w, w_h, abs(pr), psi, np.degrees(d), (ps.conjugate()*i).imag*m.tb, fan_torque(f, w*wb/m.pp), abs(i),
                        idq.real, idq.imag, abs(u1), float(mode), w_ref, ws, 1.5*(u1*i.conjugate()).real*m.ub*m.ib/1e3, float(tries))
            row += 1

        # ---- machine up to the next sample, with the voltage computed one sample ago
        if mode == OFF:
            ps, pr, w, guess = coast(m, f, pr, w, ts/sub, sub)
        else:
            ps, pr, w, guess = plant(m, f, inv, ps, pr, w, u1 + c1, guess, ts/sub, sub)
        u2, u1, c1 = u1, cmd, (square_waves(im, k.v_comp, k.i_zero) if mode != OFF else 0j)
        if not abs(ps) < 50:
            break
    return out[:row]


def control(**kw):
    """Settings of the control (per unit, seconds, rad/s); the keywords replace the default ones."""
    d = dict(ts=125e-6, wc_i=2*np.pi*200, g=0.05, wn_pll=2*np.pi*20, d_pll=1.0, w_flt=2*np.pi*10, psi_ref=0.93, i_max=1.3,
             p_min=0.005, kp_w=6.0, ki_w=6.0, kp_psi=1.0, ki_psi=5.0, u_margin=0.95, i_c=1.2, t_c=0.5, w_c=0.5, i_dc=1.2, t_dc=2.0,
             k_dc=40.0, i_if=0.8, a_if=0.1, w_sw=0.1, ramp=0.1, w_target=1475/1500, t_target2=1e9, w_target2=0.0, w_lim=1.2, t_lost=0.3,
             t_pause=1.0, observer=0)
    unknown = set(kw) - set(d)
    assert not unknown, unknown
    d.update(kw)
    return Ctrl(**d)


def run(t_end=16.0, w0=0.0, first=CATCH, udc=540.0, td=2e-6, fsw=4000.0, v_semi=1.2, k_comp=0.85, noise=0.3, off=(0.2, -0.1),
        gain=1.005, sub=4, seed=1, nout=8, t_off=1e9, t_on=1e9, sat=0.25, load=None, err=None, ctrl=None):
    """One run. load: arguments of fan(), err: errors for known(), ctrl: settings for control().
    k_comp: share of the voltage error of the inverter that the control compensates."""
    m = motor(ksat=sat)
    v_err, i_zero = (udc*td*fsw + v_semi)/m.ub, 1.5/m.ib
    k = known(m, v_comp=k_comp*v_err, i_zero=i_zero, **(err or {}))
    c = control(**(ctrl or {}))
    q, r = ekf_noise(m, k, c.ts)
    o = simulate(m, fan(**(load or {})), Inverter(udc, v_err, i_zero, R_ON*m.ib/m.ub), k,
                 Meas(noise/m.ib, off[0]/m.ib, off[1]/m.ib, gain), c, q, r, t_end, w0, first, sub, seed, nout, t_off, t_on)
    return {name: o[:, j] for j, name in enumerate(COLS)}


def steady(m, w_s, te, psi=None, u=None):
    """Steady state without saturation: rotor flux, current in its frame, voltage, slip. te in per unit; psi or u given."""
    from scipy.optimize import brentq
    lr = m.lm + m.llr
    lsig, kr = m.lm + m.lls - m.lm**2/lr, m.lm/lr

    def volt(ps):
        i = complex(ps/m.lm, te/(kr*ps))
        return abs(m.rs*i + 1j*w_s*(lsig*i + kr*ps))
    if psi is None:
        psi = brentq(lambda ps: volt(ps) - u, 0.6, 1.3)
    i = complex(psi/m.lm, te/(kr*psi))
    return psi, i, volt(psi), m.rr/lr*m.lm*i.imag/psi


if __name__ == '__main__':
    r = run()
    for t in (0.5, 1.0, 1.5, 2.0, 2.1, 2.2, 2.5, 3, 5, 8, 11, 13.9):
        j = np.searchsorted(r['t'], t)
        print(' '.join('%s %.3f' % (name, r[name][j]) for name in COLS))
