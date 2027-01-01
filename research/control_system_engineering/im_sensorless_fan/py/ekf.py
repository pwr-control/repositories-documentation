#!/usr/bin/env python3
"""Port of the extended Kalman filter of the library (ekf_im_step.m, rev. 01), used by drive_cases.py to compare it with
bemf_obsv on the same currents and voltages.

    python3 ekf.py [--library ../../../../../library]        the port against the function of the library, in Octave

Per unit of the machine, inverse-gamma circuit (kr = 1), states: stator current, rotor flux, speed, load torque.
"""
import argparse
import pathlib
import subprocess
import tempfile
from collections import namedtuple

import numpy as np
from numba import njit

Known = namedtuple('Known', 'rs lsig kr lm alpha tau_m wb ts w_lim')


@njit(cache=True)
def step(x, p, ua, ub, ia_m, ib_m, q, r, k):
    """One step with the covariance of first order."""
    b = k.kr/k.lsig
    g = k.rs/k.lsig + b*k.alpha*k.lm
    a, lm, kr, tm, wb, ts = k.alpha, k.lm, k.kr, k.tau_m, k.wb, k.ts
    ia, ib, pa, pb, om, tl = x
    f = np.array([wb*(-g*ia + b*a*pa + b*om*pb + ua/k.lsig), wb*(-g*ib + b*a*pb - b*om*pa + ub/k.lsig),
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
    x = xp + gain @ np.array([ia_m - xp[0], ib_m - xp[1]])
    c = np.eye(6)
    c[:, 0:2] -= gain
    p = c @ pp @ c.T + r*(gain @ gain.T)
    return x, (p + p.T)/2


def noise(k, ib):
    """Covariances with the defaults of ekf_im_setup: 1 A rms of noise, 2 % of voltage error. ib: base current [A]."""
    qi = (k.ts*k.wb*0.02/k.lsig)**2
    return np.array([qi, qi, 1e-10, 1e-10, 1e-10, 1e-6]), (1/ib)**2


@njit(cache=True)
def observe(u, i, q, r, k):
    """Filter over recorded signals (rows: two components in the frame of the stator). Angle of the rotor flux and speed at
    every sample; the speed is limited as in the other observer."""
    x, p = np.array([0.0, 0.0, 1e-3, 0.0, 0.0, 0.0]), np.eye(6)*1e-4
    out = np.empty((len(u), 2))
    for n in range(len(u)):
        x, p = step(x, p, u[n, 0], u[n, 1], i[n, 0], i[n, 1], q, r, k)
        x[4] = min(max(x[4], -k.w_lim), k.w_lim)
        out[n] = np.arctan2(x[3], x[2]), x[4]
    return out


def check(lib):
    k, n = Known(0.0378, 0.177, 1.0, 1.9, 0.0085, 1.9, 2*np.pi*50, 125e-6, 1.2), 400
    q, r = noise(k, 58.0)
    g, turn = np.random.default_rng(3), np.exp(1j*0.6*k.wb*k.ts*np.arange(n))
    u = 0.6*turn + 0.2*(g.normal(size=(n, 2)) @ [1, 1j])
    y = 0.5*turn*np.exp(-0.7j) + 0.02*(g.normal(size=(n, 2)) @ [1, 1j])
    x, p, xs = np.array([0, 0, 1e-3, 0, 0, 0]), np.eye(6)*1e-4, []
    for j in range(n):
        x, p = step(x, p, u[j].real, u[j].imag, y[j].real, y[j].imag, q, r, k)
        xs.append(x)
    func = next(lib.rglob('ekf_im_step.m')).parent
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        np.savetxt(tmp/'in.txt', np.c_[u.real, u.imag, y.real, y.imag], fmt='%.17g')
        (tmp/'go.m').write_text("""addpath('%s'); a = load('%s/in.txt');
e.ts=%.17g; e.omega_b=%.17g; e.sigma_n=%.17g; e.rs_n=%.17g; e.lm_n=%.17g; e.lr_n=%.17g; e.alpha_n=%.17g; e.kr=%.17g;
e.tau_m=%.17g; e.q_diag=[%s]; e.r_diag=[%.17g;%.17g]; e.p0_diag=1e-4*ones(6,1); e.cov_order=1;
x=[0;0;1e-3;0;0;0]; P=1e-4*eye(6); o=zeros(rows(a),6);
for k=1:rows(a) [x,P]=ekf_im_step(x,P,a(k,1:2)',a(k,3:4)',false,e); o(k,:)=x'; end
save('-ascii','-double','%s/out.txt','o');
""" % (func, tmp, k.ts, k.wb, k.lsig, k.rs, k.lm, k.lm/k.kr, k.alpha, k.kr, k.tau_m, ';'.join('%.17g' % v for v in q), r, r, tmp))
        subprocess.run(['octave', '--no-gui', '--norc', '-q', tmp/'go.m'], check=True, cwd=tmp)
        worst = np.abs(np.loadtxt(tmp/'out.txt') - np.array(xs)).max()
    print('ekf_im_step.m against the port, %d steps: largest difference %.1e' % (n, worst))
    assert worst < 1e-10


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--library', type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent/'../../../../../library')
    check(a.parse_args().library.resolve())
