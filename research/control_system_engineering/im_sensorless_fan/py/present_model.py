#!/usr/bin/env python3
"""The rotor flux observer `obs_td` of the present im_inv_sensorless_ctrl_model and its corrections.

Average replica of the model (repository modelization-and-control, branch dev, commit dbe9c59): 250 kW motor on an output
inductor, speed ramp of 1 pu/s from 0.2 s, load step at 1 s, regulators, limits and sampling of the model, observer of
reduced order that uses the speed of the encoder. The inverter applies the voltage DELAY samples after the control has
computed it. The corrections of the observer can be switched on one at a time.

    python3 present_model.py [--figures ../figures]

Four runs of the real Simulink model, a row every 0.1 s: t, reference, speed w, estimated and real flux fe and f, angle
error ang and its smallest and largest value in the last 0.1 s lo and hi, current, voltage, torque in Nm.
    simulink_present_model.dat      _a = as it is, _b = inductor, voltage in per unit and exact step in the observer
    simulink_present_model_3s.dat   _c = as _b, with the voltage one sample older; _d = as _a, with the inductor alone
"""
import argparse
import pathlib

import numpy as np
from numba import njit

# per unit data printed by the initialization script: motor alone and motor with the output inductor (80 uH)
WB, TS, POLE_PAIRS = 2*np.pi*50, 1/16000, 3
UB, IB, T_B, T_NOM = 326.5986324, 657.6093065, 3076.415236, 2426.57193   # V peak, A peak, Nm, Nm
ALPHA, LM, LR = 0.00404514518, 2.271968822, 2.336683417
RS, SIGMA = 0.004897525213, 0.1276369161
RS_T, SIGMA_T = 0.00692069912, 0.1782419183
TAU_M = 0.03943830309                                                    # s, inertia of the model
FLUX_0 = 0.9723049366                                                    # initial value of the observer
UNIT = 750/np.sqrt(3)/UB                                                 # one unit of the control voltage, in per unit
C_OBS = 0.25                                                             # gain of the observer
C_DAMP = 0.1                                                             # imaginary part that damps it, with the sign of the speed
DELAY = 1.25


@njit(cache=True)
def clip(v, lo, hi):
    return min(max(v, lo), hi)


@njit(cache=True)
def deriv(i, psi, w, u, load):
    """Motor with the inductor: stator current, rotor flux, speed."""
    kr = LM/LR
    b = kr/SIGMA_T
    return (WB*(-(RS_T/SIGMA_T + b*ALPHA*LM)*i + b*(ALPHA - 1j*w)*psi + u/SIGMA_T), WB*(ALPHA*(LM*i - psi) + 1j*w*psi),
            (kr*(psi.conjugate()*i).imag - load - w*T_NOM/3/T_B)/TAU_M)


@njit(cache=True)
def simulate(t_end, inductor, pu, exact, older, damped, delay):
    """Columns: time, reference, speed, estimated flux, real flux, angle error in degrees."""
    sg, rs = (SIGMA_T, RS_T) if inductor else (SIGMA, RS)
    be = LM/(sg*LR)
    ga = rs/sg + be*ALPHA*LM
    unit = UNIT if pu else 1.0
    n = int(t_end/TS)
    out = np.empty((n, 6))
    i, psi, w, w_meas = 0j, 0j, 0.0, 0.0
    xi, seen, r1, r2 = complex(FLUX_0, 0.0), 0j, 0.0, 0.0
    iw, ipsi, ii, sat, u_now, h1, h2 = 0.0, 0.0, 0j, False, 0j, 0j, 0j
    a10 = np.exp(-2*np.pi*10*TS)
    for k in range(n):
        t = k*TS
        cg = complex(C_OBS, C_DAMP*clip(w_meas/0.1, -1.0, 1.0) if damped else 0.0)
        flux = cg*i + xi
        turn = np.exp(1j*np.arctan2(seen.imag, seen.real))
        idq = i*turn.conjugate()
        # references: ramp with two filters of 10 Hz, speed and flux regulators
        r1 = a10*r1 + (1 - a10)*clip(t - 0.2, 0.0, 1.0)
        r2 = a10*r2 + (1 - a10)*r1
        e = r2 - w_meas
        o = clip(e + e*35*TS + iw, -1.8, 1.8)
        iw, iq = o - e, o
        e = 1/max(w_meas, 1.0)**2 - abs(flux)
        o = clip(2*e + e*20*TS + ipsi, 0.05*LM, 0.6*LM)
        ipsi, ref = o - 2*e, complex(o/LM, iq)
        # current regulators, stopped at the voltage limit
        e2 = ref - idq
        if not sat:
            ii += 18*TS*e2
        u = 0.5*e2 + ii
        if sat:
            ii -= 0.05*TS*ii
        sat = abs(u) >= np.sqrt(3)/2
        if abs(u) > 1:
            u /= abs(u)
        v = turn*u_now
        v, u_now = complex(clip(v.real, -1, 1), clip(v.imag, -1, 1)), u
        # observer from this sample to the next: xi' = p xi + q
        p = WB*complex(-ALPHA, w_meas)*(1 + cg*be)
        q = WB*(ALPHA*LM + cg*ga)*i + p*cg*i - WB*cg/sg*unit*(h1 if older else v)
        xi += (p*xi + q)*(TS if not exact else (np.exp(p*TS) - 1)/p)
        seen = flux
        out[k] = (t, r2, w, abs(flux), abs(psi), np.degrees(np.angle(flux*psi.conjugate())))
        # voltage that acts on the motor until the next sample
        act = UNIT*((2 - delay)*h1 + (delay - 1)*h2)
        h2, h1, w_meas = h1, v, w
        load = 0.5*T_NOM/T_B if t >= 1.0 else 0.0
        h = TS/4
        for _ in range(4):
            a1, b1, c1 = deriv(i, psi, w, act, load)
            a2, b2, c2 = deriv(i + h/2*a1, psi + h/2*b1, w + h/2*c1, act, load)
            a3, b3, c3 = deriv(i + h/2*a2, psi + h/2*b2, w + h/2*c2, act, load)
            a4, b4, c4 = deriv(i + h*a3, psi + h*b3, w + h*c3, act, load)
            i += h/6*(a1 + 2*a2 + 2*a3 + a4)
            psi += h/6*(b1 + 2*b2 + 2*b3 + b4)
            w += h/6*(c1 + 2*c2 + 2*c3 + c4)
        if not abs(i) < 1e3:
            return out[:k + 1]
    return out


CASES = (('nessuna', '', 'a'), ('induttore (1)', 'L', 'd'), ('tensione in pu (2)', 'V', ''), ('passo esatto (3)', 'P', ''),
         ('1 e 2', 'LV', ''), ('1 e 3', 'LP', ''), ('1, 2 e 3', 'LVP', 'b'), ('1, 2, 3 e 4', 'LVPD', 'c'), ('tutte e cinque', 'LVPDG', ''))


def window(o, t):
    """Smallest and largest angle error and mean speed in the tenth of a second before t."""
    s = (o[:, 0] > t - 0.1) & (o[:, 0] <= t)
    return (o[s, 5].min(), o[s, 5].max(), o[s, 2].mean()) if s.any() else (np.nan, np.nan, np.nan)


def cell(lo, hi, w):
    if not (abs(w - 1) < 0.05 and max(-lo, hi) < 45):
        return 'non segue'
    a, b = ('0' if abs(x) < 0.05 else '%+.1f' % x for x in (lo, hi))
    return '$%s$' % a if a == b else 'da $%s$ a $%s$' % (a, b)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--figures', type=pathlib.Path, default=pathlib.Path(__file__).parent/'../figures')
    arg = ap.parse_args()

    d = np.genfromtxt(pathlib.Path(__file__).parent/'simulink_present_model.dat', delimiter=',', names=True)
    a = WB*TS*(1 + C_OBS*LM/(SIGMA*LR))
    limit = np.sqrt(2*ALPHA/a)
    growth = [abs(1 + a*(-ALPHA + 1j*w)) for w in np.interp(1.45 + TS*np.arange(int(0.15/TS)), d['t'], d['w_a'])]
    est, meas = np.exp(np.log(growth).sum()), np.exp(np.interp([1.45, 1.6], d['t'], np.log(d['fe_a'])) @ [-1, 1])
    print('forward Euler: unstable above %.3f pu; growth of the estimate from 1.45 to 1.60 s: %.0f, in Simulink %.0f' % (limit, est, meas))

    o = simulate(1.7, True, True, True, False, False, DELAY)
    print('replica against Simulink with the three corrections: t, speed, angle error')
    for r in d[d['t'] > 0.55]:
        print('  %.1f s  %.3f %.3f   %.1f..%.1f  %.1f' % (r['t'], np.interp(r['t'], o[:, 0], o[:, 2]), r['w_b'], *window(o, r['t'])[:2], r['ang_b']))

    long = np.genfromtxt(pathlib.Path(__file__).parent/'simulink_present_model_3s.dat', delimiter=',', names=True)
    runs = {'a': d, 'b': d, 'c': long, 'd': long}
    lines = []
    for name, sw, run in CASES:
        o = simulate(6.0, *(x in sw for x in 'LVPDG'), DELAY)
        c = [cell(*window(o, t)) for t in (1.6, 6.0)]
        for t in (1.6, 3.0):                                                    # the same from the real model
            r = runs[run][np.abs(runs[run]['t'] - t) < 0.01] if run else []
            c.append('' if not len(r) else 'non segue' if run == 'a' else cell(r['lo_' + run][0], r['hi_' + run][0], r['w_' + run][0]))
        print('  %-20s' % name, ' | '.join('%.1f s: %.1f..%.1f deg, speed %.2f' % (t, *window(o, t)) for t in (1.2, 1.6, 3.0, 6.0)), c[2:])
        lines.append('%s & %s \\\\' % (name, ' & '.join(x.replace('.', '{,}') for x in c)))
    (arg.figures/'table_present.tex').write_text('% written by py/present_model.py\n' + '\n'.join(lines) + '\n')

    swing = {k: (runs[k]['hi_' + k] - runs[k]['lo_' + k])/2 for k in 'bcd'}
    short = lambda x: np.r_[x, np.full(len(long) - len(d), np.nan)]             # runs a and b stop earlier
    np.savetxt(arg.figures/'present.dat', np.c_[long['t'], long['ref'], short(d['w_a']), long['w_c'], short(swing['b']), swing['c'], swing['d']],
               fmt='%.5g', header='t ref wa wc sb sc sd', comments='')
    k = 1 + C_OBS*LM/(SIGMA_T*LR)                                               # pole of the observer at 1 pu, with the inductor
    after = long['t'] > 1.15
    values = dict(prUnit='%.3f' % UNIT, prLimit='%.2f' % limit, prGrowth='%.0f' % meas, prGrowthCalc='%.0f' % est, prMin='%.2f' % d['w_a'].min(),
                  prPole='%.0f' % (k*50), prSwing='%.0f' % (k*50 - 50), prTau='%.2f' % (1/(ALPHA*k*WB)),
                  prTauDamped='%.0f' % (1e3/(ALPHA*k + C_DAMP*LM/(SIGMA_T*LR))/WB),
                  prRatio='%.0f' % (100*(long['fe_d']/long['f_d'])[after].mean()),
                  prLow='%.1f' % (swing['c'][long['t'] > 1.55].min() + 1e-9), prHigh='%.0f' % swing['c'][long['t'] > 1.55].max())
    (arg.figures/'values_present.tex').write_text('% written by py/present_model.py\n' + ''.join('\\setval{%s}{%s}\n' % kv for kv in values.items()))
    print(values)
