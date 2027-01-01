"""Complete drive for the simulations of the note psm_nonlinear_observer: machine with inertia, inverter with one sample of delay and the
error of the dead time, sensors, current and speed control, and one of the two observers with the same injection and the same start:
  kind 0   observer of the library, lib_step of psm_library_observer.py (bemf_obsv_ipm, or bemf_obsv with its settings)
  kind 1   adaptive observer of the thesis of Cignali, obs_step of psm_observer.py, form C faded with the speed
"""
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
from psm_library_observer import (COUNT, DHF, FIND, IDH, IQH, IQS, LISTEN, NMAX, NR, NZ, PUSH, RUN, SIGN, STATE, TH, UHF, WEIGHT, WF, WH,
                                  change, clip, inject, lib_par, lib_step, start, turn_angle)
from psm_observer import FPWM, TDEAD, UDC, dead, didt, obs_step

INV = {'igbt': (.5/FPWM, TDEAD*FPWM, 500.), 'sic': (50e-6, 1.5e-6*10e3, 1000.)}   # sampling time [s], share of the DC link lost in the dead time, injection [Hz]
LSB = 1049.835/2**11                                                  # step of the 12-bit current acquisition of inv_psm [A]
TW = 4.5                                                              # starting time with a turbine of 500 t m2 in six parts [s]


@njit
def step_machine(i, th, w, ud, tl, m, wb, Ta, T):
    """one sampling period, four midpoint steps; i: current in the rotor frame, th [rad] and w [pu]: angle and speed of the rotor"""
    h = T/4; _, ld, lq, ph = m
    for _ in range(4):
        im = i + h/2*didt(i, ud*np.exp(-1j*th), w, m, wb); w2 = w + h*((ph + (ld - lq)*im.real)*im.imag - tl)/Ta; wm = .5*(w + w2)
        i = i + h*didt(im, ud*np.exp(-1j*(th + h/2*wm*wb)), wm, m, wb); th += h*wm*wb; w = w2
    return i, th, w


@njit
def mtpa(a, m):
    """current of amplitude |a| and sign of a with the largest torque"""
    dl = m[2] - m[1]
    if dl < 1e-6:
        return complex(0., a)
    x = m[3]/(4*dl); d = x - np.sqrt(x*x + a*a/2)
    return complex(d, np.sign(a)*np.sqrt(max(a*a - d*d, 0.)))


@njit
def drive(kind, m, mo, par, g, Ta, W, TL, reg, dv, sens, thr, w0, seed, ready, only=0., ver=3., uoff=0.):
    """m, mo: rs, ld, lq, psi_m of the machine and of observer and control; par: lib_par (injection and filter also for kind 1);
    g: Machine.gains for kind 1; W, TL: speed reference and load torque, one value per sample; reg: kp, ki, limit of the speed control,
    bandwidth of the current control [rad/s], largest voltage [pu]; dv: error of the dead time [pu]; sens: noise, offset, error of gain, step [pu];
    ready: the observer starts converged at speed w0 (no start); only: 1 the speed control of kind 1 uses omega_hat without x0;
    ver: form of the adaptive observer, see obs_step; uoff: offset of the applied voltage [pu].
    out: w, speed for the control, omega_hat, angle error (rotor - observer) [deg], torque, state, weight of the flux, |u|, i_d, i_q of the estimated frame, i (phase a), dtheta_hf"""
    kpw, kiw, imax, wcc, umax = reg; noise, off, gain, lsb = sens; T, wb, g0, uh, w1, w2 = par[0], par[1], par[14], par[15], par[22], par[23]
    np.random.seed(seed); N = len(W); out = np.zeros((N, 12)); rs, ld, lq, ph = mo
    z = np.zeros(NZ, np.complex128); r = np.zeros(NR); b = np.zeros((2, NMAX), np.complex128); r[SIGN] = 1.; r[WEIGHT] = 1.; r[STATE] = LISTEN if uh > 0 else RUN
    i = 0j; th = thr; w = w0; us = 0j; xI = 0j; xw = 0.; s = (0., 0., 0j, ph + 0j, 0j, 0.); emf = 0j; il = 0j; rec = np.zeros((N, 15))
    if ready:                                                         # converged, load current already there
        i = mtpa(TL[0], m); r[STATE] = RUN; r[TH] = turn_angle(th); r[WH] = r[WF] = w; e = np.exp(1j*th)
        fa = (ph - (lq - ld)*i.real)*e; z[3] = lq*i*e; z[1] = z[2] = fa; z[0] = fa + z[3]; s = (th, w, i, ph + ld*i.real + 1j*lq*i.imag, 0j, 0.); xw = TL[0]
        us = (m[0]*i + 1j*w*(m[3] + m[1]*i.real + 1j*m[2]*i.imag))*np.exp(1j*(th + .5*w*wb*T)); xI = rs*i
    for n in range(N):
        ia = i*np.exp(1j*th); x = ia + noise*(np.random.normal() + 1j*np.random.normal()) + gain*ia.real + off
        isab = lsb*(np.round(x.real/lsb) + 1j*np.round(x.imag/lsb)) if lsb > 0 else x; th0 = r[TH] if kind == 0 else s[0]; e = np.exp(1j*th0)
        if kind == 0:
            lib_step(z, r, b, us, isab, par); wo = wc = r[WF]; thn = r[TH]; wpll = r[WH]; c = r[WEIGHT]; wh = r[WH]
        else:
            wf = s[1] + s[5]/wb; r[TH] = turn_angle(th0); r[WH] = wf; idq = isab*np.conj(e); st = r[STATE]
            if uh > 0:
                inject(r, z, b, isab, idq, e, par); c = clip((abs(wf) - w1)/(w2 - w1), 0., 1.) if st == RUN else (1. if st == LISTEN else 0.)
            else:
                r[IDH], r[IQH] = idq.real, idq.imag; c = 1.
            rec[n] = (isab.real, isab.imag, us.real, us.imag, r[DHF], c, s[0], s[1], s[2].real, s[2].imag, s[3].real, s[3].imag, s[4].real, s[4].imag, s[5])
            s, _, _, _ = obs_step(s, isab, us, mo, g, wb, T, ver, r[DHF], c); wf = s[1] + s[5]/wb; r[WF] += g0*((s[1] if only else wf) - r[WF])
            eq = ((emf - lq*(isab - il)/(wb*T))*np.conj(e)).imag; emf = us - rs*isab; il = isab
            if st != RUN:
                if st == LISTEN:                                      # same time as the library; the speed is not known yet: turning if there is a back-EMF
                    r[WH] = abs(emf) if r[COUNT] > 100 else 0.; r[WH] = 0. if r[WH] < .15 else 1.
                else:
                    r[WH] = wf
                r[TH] = turn_angle(s[0]); start(r, z, eq, isab, s[0] - th0, par)
                if r[STATE] == FIND and st == LISTEN:
                    s = (r[TH], 0., 0j, ph + 0j, 0j, 0.); r[WF] = 0.
                elif r[STATE] == RUN and st == PUSH:
                    iq = isab*np.exp(-1j*r[TH]); s = (r[TH], wf, iq, ph + ld*iq.real + 1j*lq*iq.imag, 0j, 0.)
            thn = s[0]; wpll = wf; wc = r[WF]; wh = s[1]
        if r[STATE] != RUN:
            xw = 0.; ref = 1j*r[IQS]
        else:
            y = kpw*(W[n] - wc) + xw; ist = clip(y, -imax, imax); xw += kiw*T*(W[n] - wc + (ist - y)/kpw); ref = mtpa(ist, mo)
        f = complex(r[IDH], r[IQH]); ec = ref - f; k = wcc/wb
        ud = k*(ld*ec.real + 1j*lq*ec.imag) + xI + 1j*wc*(ph + ld*f.real + 1j*lq*f.imag)
        room = umax - (uh if r[STATE] != RUN or abs(r[WF]) < 1.1*w2 else 0.)
        if abs(ud) > room:
            ud *= room/abs(ud)
        else:
            xI += wcc*rs*T*ec
        out[n] = (w, wc, wh, np.degrees(turn_angle(th - th0)), (m[3] + (m[1] - m[2])*i.real)*i.imag, r[STATE], c, abs(ud), f.real, f.imag, ia.real, r[DHF])
        i, th, w = step_machine(i, th, w, dead(us, ia, dv) + uoff, TL[n], m, wb, Ta, T)
        us = (ud + (r[UHF] if uh > 0 else 0.))*np.exp(1j*(thn + .5*wpll*wb*T))
    return out, rec


def run(kind, mac, inv='igbt', wrong=(1., 1., 1., 1.), tend=3., speed=0., load=0., ta=None, thr=120., w0=0., ready=False, dv=.1, uh=None, seed=1,
        gains=None, kpsi=.2, reg=(5., 30., 1.35, 2*np.pi*50), sens=(.003, .002, .005, None), only=False, ver=3., uoff=0., full=False, **k):
    """mac: Machine; wrong: what observer and control believe over the true value of rs, ld, lq, psi_m; speed, load: number or (times, values) [pu];
    k: settings of lib_par. Returns time and out of drive"""
    T, lost, fh = INV[inv]; n = int(round(tend/T)); t = np.arange(n)*T; mo = tuple(a*c for a, c in zip(mac.m, wrong))
    sig = lambda x: np.interp(t, *x) if isinstance(x, tuple) else np.full(n, float(x))
    uh = (.4 if mac.salient else .8) if uh is None else uh
    par = lib_par(mo, mac.wb, T, uh=uh, fh=fh, **k); g = gains or mac.gains(kpsi, ws=60.)
    s = tuple(float(x) for x in (*sens[:3], LSB/mac.ib if sens[3] is None else sens[3]))
    o, rec = drive(kind, mac.m, mo, par, g, float(mac.ta if ta is None else ta), sig(speed), sig(load), (*map(float, reg), UDC/np.sqrt(3)/mac.ub), dv*lost*UDC/mac.ub, s,
                   np.radians(thr), float(w0), seed, ready, float(only), float(ver), float(uoff))
    return (t, o, rec) if full else (t, o)


def many(jobs, f=None, pool=ThreadPoolExecutor(os.cpu_count())):
    """results of run for a list of (args, kwargs), in parallel; f: what to keep of each result (None: all)"""
    return list(pool.map(lambda a: run(*a[0], **a[1]) if f is None else f(run(*a[0], **a[1])), jobs))
