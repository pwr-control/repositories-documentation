#!/usr/bin/env python3
"""The Kalman filter that im_inv_sensorless_ctrl_model had until October 2025, checked in steady state.

Block `im_full_state_kalman_estimator` of commit 9755ab1e of the repository modelization-and-control (it was always
commented out there): linear filter, states = stator current and rotor flux in alpha, beta, matrices computed once in the
initialization script. The recursion is linear with a constant gain, so on a drive in steady state the estimate is a
rotating vector and follows from one linear system; no simulation in time is needed.

    python3 old_kalman.py [--figures ../figures]

prints the comparison with the simulation of the Simulink model (simulink_old_kalman.dat) and the effect of each error,
and writes kalman_speed.dat, kalman_simulink.dat and values_kalman.tex.
"""
import argparse
import pathlib

import numpy as np
from scipy.linalg import expm

# per unit data of the initialization script (440 kW, 440 V, 793 A rms, 34 Hz, 4 poles), printed by MATLAB
SIGMA, BETA, ALPHA, LM = 0.148736199527, 6.5262248664, 0.00509222937425, 2.49920099325
GAMMA = 0.146019074983
UB, LB, XB = 359.258495608, 0.00149954697961, 0.32034567269             # V peak, H, ohm
WB, TS, U_DC, T_NOM = 2*np.pi*34, 125e-6, 750.0, 4584.0                 # rad/s, s, V, Nm
L_FILTER, R_FILTER = 80e-6, 157*0.08*80e-6                              # output inductor: H, ohm

KR = BETA*SIGMA
LR = LM/KR                                                              # L_s = L_r in the script
RS = (GAMMA - BETA*ALPHA*LM)*SIGMA
UNIT = U_DC/np.sqrt(3)/UB                                               # one unit of the control voltage, in per unit


class Machine:
    """Machine with rotor flux psi and current i; leak = factor on both leakage inductances; output inductor in series."""

    def __init__(self, leak=1.0, inductor=True):
        lr = LM + leak*(LR - LM)
        self.kr, self.alpha = LM/lr, ALPHA*LR/lr
        self.sigma = lr - LM**2/lr + (L_FILTER/LB if inductor else 0.0)
        self.rs = RS + (R_FILTER/XB if inductor else 0.0)

    def steady(self, w, psi, te, i_abs=None):
        """current, voltage (frame of the rotor flux) and stator frequency; te in per unit (3/2 p psi_b i_b).
        With i_abs the flux is not constant: the current that is not torque makes it grow, slowly."""
        iq = te/(self.kr*psi)
        i = complex(psi/LM if i_abs is None else np.sqrt(i_abs**2 - iq**2), iq)
        ws = w + self.alpha*LM*i.imag/psi
        return i, self.rs*i + 1j*ws*(self.sigma*i + self.kr*psi) + self.kr*self.alpha*(LM*i.real - psi), ws


def estimate(m, w, psi, te, i_abs=None, one_scale=False, volt=False, inductor=False, exact=False, w_filter=1.0, leak_filter=1.0):
    """Ratio of the estimated to the real rotor flux and to the real current, as complex numbers.

    The switches remove the errors of the block one at a time: terms without speed multiplied by omega_b like the others,
    voltage in per unit, output inductor in the model, exact discretization with the voltage of the right sample, speed of
    the matrix (w_filter; the block has the rated one)."""
    i, u, ws = m.steady(w, psi, te, i_abs)
    f = Machine(leak_filter, inductor)
    t = WB if one_scale else 1.0
    b, g = f.kr/f.sigma, f.rs/f.sigma + f.kr/f.sigma*f.alpha*LM
    a = np.array([[-g*t, b*(f.alpha*t - 1j*w_filter*WB)], [f.alpha*LM*t, -f.alpha*t + 1j*w_filter*WB]])
    bb = np.array([[t/f.sigma], [0.0]], complex)
    if exact:
        e = expm(np.block([[a, bb], [np.zeros((1, 3))]])*TS)
        ad, bd = e[:2, :2], e[:2, 2:]
    else:
        ad, bd = np.eye(2) + a*TS, bb*TS
    q, r = 100*np.diag([1.0, TS]), 1.0
    p = q.astype(complex)
    for _ in range(20000):                                              # covariance until it is constant
        pp = ad @ p @ ad.conj().T + q
        k = pp[:, :1]/(pp[0, 0] + r)
        pn = pp - k @ pp[:1, :]
        done = np.abs(pn - p).max() < 1e-13*np.abs(pn).max()
        p = pn
        if done:
            break
    z = np.exp(1j*ws*WB*TS)
    # x(k) = (1 - K C)(Ad x(k-1) + Bd u) + K y(k); the voltage that acts from k-1 to k is half a sample behind y(k)
    u_in = u*np.exp(-0.5j*ws*WB*TS)*(1.0 if exact else z)/(1.0 if volt else UNIT)
    kc = np.eye(2) - k @ np.array([[1.0, 0.0]])
    x = np.linalg.solve(np.eye(2) - kc @ ad/z, kc @ bd*u_in + k*i)
    return x[1, 0]/psi, x[0, 0]/i, k


def show(v):
    return '%.3f / %.0f deg' % (abs(v), np.degrees(np.angle(v)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--figures', type=pathlib.Path, default=pathlib.Path(__file__).parent/'../figures')
    arg = ap.parse_args()
    t_b = 1.5*2*UB/WB*793*np.sqrt(2)                                    # Nm

    print('voltage: 1 unit of the control = %.1f V = %.3f pu' % (U_DC/np.sqrt(3), UNIT))
    data = np.genfromtxt(pathlib.Path(__file__).parent/'simulink_old_kalman.dat', delimiter=',', names=True)
    old = Machine(leak=2/3)
    print('Simulink model and this calculation: t, speed, estimated/real flux, angle')
    rows = []
    for d in data[data['t'] > 1.25]:
        v, c, _ = estimate(old, d['n_real'], d['flux_real'], d['torque']/t_b, d['i'])
        rows.append((d['n_real'], 100*d['flux_est']/d['flux_real'], d['angle'], 100*abs(v), np.degrees(np.angle(v))))
        print('  %.1f s  %.3f  %.4f %6.1f deg | %.4f %6.1f deg | current %.4f %5.2f deg, Simulink %.4f %5.2f' %
              (d['t'], d['n_real'], d['flux_est']/d['flux_real'], d['angle'], abs(v), np.degrees(np.angle(v)), abs(c),
               np.degrees(np.angle(c)), d['i_ratio'], d['i_angle']))
    np.savetxt(arg.figures/'kalman_simulink.dat', rows, fmt='%.5g', header='w ratio_sim angle_sim ratio angle', comments='')

    # one error removed after the other, on a machine with the leakage of the script, half torque, rated flux
    m, te = Machine(), 0.5*T_NOM/t_b
    steps = (('Com era', {}), ('Tempo', dict(one_scale=True)), ('Tensione', dict(one_scale=True, volt=True)),
             ('Induttanza', dict(one_scale=True, volt=True, inductor=True)),
             ('Passo', dict(one_scale=True, volt=True, inductor=True, exact=True)))
    values = ['\\setval{kfUnit}{%.3f}' % UNIT, '\\setval{kfUdc}{%.0f}' % U_DC]
    speeds = (1.0, 0.5, 0.2)
    print('estimated over real flux at the speeds', speeds)
    for j, (name, sw) in enumerate(steps + (('Vera', steps[-1][1]),)):
        est = [estimate(m, w, 1.0, te, w_filter=w if name == 'Vera' else 1.0, **sw)[0] for w in speeds]
        print('  %-12s' % name, '   '.join(show(v) for v in est))
        for tag, v in zip('ABC', est):
            values += ['\\setval{kfR%s%s}{%s}' % (name.replace(' ', ''), tag, ('%.2f' if abs(v) > 0.0995 else '%.3f') % abs(v)),
                       '\\setval{kfA%s%s}{%.0f}' % (name.replace(' ', ''), tag, round(np.degrees(np.angle(v))) + 0.0)]
    gain = estimate(m, 1.0, 1.0, te)[2]
    print('gain of the current: %.3f' % gain[0, 0].real)
    values += ['\\setval{kfGain}{%.2f}' % gain[0, 0].real]
    rows = []
    for w in np.arange(0.05, 1.001, 0.05):
        a = estimate(m, w, 1.0, te)[0]
        b = estimate(m, w, 1.0, te, **steps[-1][1])[0]
        c = estimate(m, w, 1.0, te, w_filter=w, **steps[-1][1])[0]
        rows.append([w] + [f(v) for v in (a, b, c) for f in (abs, lambda v: np.degrees(np.angle(v)))])
    np.savetxt(arg.figures/'kalman_speed.dat', rows, fmt='%.5g', header='w ra aa rb ab rc ac', comments='')
    (arg.figures/'values_kalman.tex').write_text('% written by py/old_kalman.py\n' + '\n'.join(values) + '\n')
