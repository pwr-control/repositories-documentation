#!/usr/bin/env python3
"""Checks of im_fan_drive.py against references that do not come from it.

  1. machine and fan: direct start on the mains, final point against the equivalent circuit, power balance;
  2. observer: the same signals in the C code of the library (bemf_obsv.c, unchanged) and in the port; then in the sketch
     that uses it on the induction motor (../c/im_obsv.c) and in the port;
  3. Kalman filter: the same random signals in the library function (ekf_im_step.m, in Octave) and in the port.

    python3 check_drive.py [--library ../../../../../library]

Checks 2 and 3 need a clone of the repository library (branch dev), gcc and octave, and are skipped without --library.
"""
import argparse
import ctypes
import pathlib
import subprocess
import tempfile

import numpy as np
from numba import njit

import im_fan_drive as D

CCALLER = 'library/user_defined_functions/ccaller'
SKETCH = pathlib.Path(__file__).resolve().parent/'../c'
SHIM = """#include <im_obsv.h>
static BEMF_OBSV o;
static IM_OBSV s;
void init(double ts, double wb, double rs, double lsig, double kr, double lm, double alpha, double g, double wn, double d,
          double f_speed, double w_lim, double w0)
{
    bemf_obsv_init(&o, g, 0.0f, g, 0.0f, wb, 1.0f, rs, lsig, 0.0f, wn*wn*ts, 2.0*d*wn*ts, 3.0*wb*ts, 0.0f, f_speed);
    bemf_obsv_ts(&o, ts);
    obsv_omega_flt_init(&o);
    im_obsv_init(&s, ts, wb, rs, lsig, kr, lm, alpha, g, wn, d, f_speed, w_lim);
    im_obsv_start(&s, w0);
}
void step(double psi, double ua, double ub, double ia, double ib, double *out)
{
    o.motorc_psi_m_norm = psi;
    bemf_obsv_process(&o, ua, ub, ia, ib, 1.0f);
    out[0] = o.theta_hat; out[1] = o.omega_hat_flt; out[2] = o.psi_r_alpha_hat; out[3] = o.psi_r_beta_hat;
}
void step_im(double ua, double ub, double ia, double ib, double *out)
{
    im_obsv_process(&s, ua, ub, ia, ib);
    out[0] = s.theta; out[1] = s.omega_s; out[2] = s.omega_r; out[3] = s.psi; out[4] = s.id; out[5] = s.iq;
}
"""


@njit(cache=True)
def direct_start(m, f, inv, t_end, h, u):
    """Motor on a sinusoidal supply: time, speed, current, torque, power."""
    n = int(t_end/h)
    ps, pr, w, g = 0j, 0j, 0.0, 0.0
    out = np.empty(((n - 1)//50 + 1, 5))
    for k in range(n):
        if k % 50 == 0:
            i = D.currents(m, ps, pr, g)[0]
            out[k//50] = (k*h, w, abs(i), (ps.conjugate()*i).imag*m.tb, (u*np.exp(1j*m.wb*k*h)*i.conjugate()).real)
        ps, pr, w, g = D.plant(m, f, inv, ps, pr, w, u*np.exp(1j*m.wb*(k + 0.5)*h), g, h, 1)
    return out


def check_machine():
    m, f = D.motor(ksat=0.0), D.fan()
    o = direct_start(m, f, D.Inverter(540.0, 0.0, 0.02, 0.0), 6.0, 1e-5, 1.0)
    w, i, te, p = o[-200:, 1:].mean(axis=0)
    speed, amps = w*1500, i*m.ib/np.sqrt(2)
    print('direct start on the mains: %.1f r/min, %.2f Nm, %.2f A' % (speed, te, amps))
    psi, idq, _, slip = D.steady(m, 1.0, te/m.tb, u=1.0)
    print('equivalent circuit, same torque: %.1f r/min, %.2f A' % (1500*(1 - slip), abs(idq)*m.ib/np.sqrt(2)))
    assert abs(speed - 1500*(1 - slip)) < 0.2 and abs(amps - abs(idq)*m.ib/np.sqrt(2)) < 0.02
    p_in = p*1.5*m.ub*m.ib
    p_out = te*speed*np.pi/30 + 1.5*m.ub*m.ib*(m.rs*i**2 + m.rr*(m.lm/(m.lm + m.llr)*idq.imag)**2)
    print('power: electric %.0f W, shaft and copper losses %.0f W' % (p_in, p_out))
    assert abs(p_in/p_out - 1) < 1e-3


def signals(m, ts, n):
    rng = np.random.default_rng(3)
    turn = np.exp(1j*0.6*m.wb*ts*np.arange(n))
    u = 0.6*turn + 0.2*(rng.normal(size=(n, 2)) @ [1, 1j])
    y = 0.5*turn*np.exp(-0.7j) + 0.02*(rng.normal(size=(n, 2)) @ [1, 1j])
    return u, y, 0.8 + 0.1*np.sin(np.arange(n)/50)


def check_observer(lib, tmp):
    m, c = D.motor(), D.control()
    k = D.known(m)
    (tmp/'shim.c').write_text(SHIM)
    src = lib/CCALLER
    so = tmp/'obs.so'
    subprocess.run(['gcc', '-O2', '-Wall', '-shared', '-fPIC', '-I', src/'include', '-I', SKETCH, '-o', so, tmp/'shim.c', SKETCH/'im_obsv.c',
                    src/'src/bemf_obsv.c', '-lm'], check=True)
    dll = ctypes.CDLL(str(so))
    dll.init.argtypes = [ctypes.c_double]*13
    dll.step.argtypes = [ctypes.c_double]*5 + [ctypes.POINTER(ctypes.c_double)]
    dll.step_im.argtypes = [ctypes.c_double]*4 + [ctypes.POINTER(ctypes.c_double)]
    dll.init(c.ts, m.wb, k.rs, k.lsig, k.kr, k.lm, k.alpha, c.g, c.wn_pll, c.d_pll, c.w_flt/(2*np.pi), c.w_lim, c.w_c)
    n, out = 4000, (ctypes.c_double*6)()

    z, a, worst = np.zeros(4, complex), np.zeros(3), np.zeros(3)
    for u, y, psi in zip(*signals(m, c.ts, n)):
        dll.step(psi, u.real, u.imag, y.real, y.imag, out)
        D.bemf_obsv(z, a, u, y, psi, c.g, k.rs, k.lsig, m.wb, c.ts, c.wn_pll, c.d_pll, c.w_flt)
        worst = np.maximum(worst, [abs(D.wrap(a[0] - out[0])), abs(a[2] - out[1]), abs(z[2] - complex(out[2], out[3]))])
    print('bemf_obsv.c against the port, %d steps: angle %.1e rad, speed %.1e, flux %.1e (C in single precision)' % (n, *worst))
    assert worst.max() < 2e-3

    z, a, s, worst = np.zeros(4, complex), np.array([0.0, c.w_c, c.w_c]), np.zeros(2), np.zeros(4)
    for u, y, _ in zip(*signals(m, c.ts, n)):
        dll.step_im(u.real, u.imag, y.real, y.imag, out)
        th, ws, psi, idq = D.im_obsv(z, a, s, u, y, k, c, m.wb)
        worst = np.maximum(worst, [abs(D.wrap(th - out[0])), max(abs(ws - out[1]), abs(ws - s[1] - out[2])), abs(psi - out[3]),
                                   abs(idq - complex(out[4], out[5]))])
    print('im_obsv.c, the sketch of the note, against the port: angle %.1e rad, speeds %.1e, flux %.1e, current %.1e' % tuple(worst))
    assert worst.max() < 2e-3


def check_kalman(lib, tmp):
    m, c, n = D.motor(), D.control(), 400
    k = D.known(m)
    q, r = D.ekf_noise(m, k, c.ts)
    u, y, _ = signals(m, c.ts, n)
    x, p, xs = np.array([0, 0, 1e-3, 0, 0, 0]), np.eye(6)*1e-4, []
    for j in range(n):
        x, p = D.ekf_step(x, p, u[j], y[j], q, r, k, m.wb, c.ts)
        xs.append(x)
    func = next(lib.rglob('ekf_im_step.m')).parent
    np.savetxt(tmp/'in.txt', np.c_[u.real, u.imag, y.real, y.imag], fmt='%.17g')
    (tmp/'go.m').write_text("""addpath('%s'); a = load('%s/in.txt');
e.ts=%.17g; e.omega_b=%.17g; e.sigma_n=%.17g; e.rs_n=%.17g; e.lm_n=%.17g; e.lr_n=%.17g; e.alpha_n=%.17g; e.kr=%.17g;
e.tau_m=%.17g; e.q_diag=[%s]; e.r_diag=[%.17g;%.17g]; e.p0_diag=1e-4*ones(6,1); e.cov_order=1;
x=[0;0;1e-3;0;0;0]; P=1e-4*eye(6); o=zeros(rows(a),6);
for k=1:rows(a) [x,P]=ekf_im_step(x,P,a(k,1:2)',a(k,3:4)',false,e); o(k,:)=x'; end
save('-ascii','-double','%s/out.txt','o');
""" % (func, tmp, c.ts, m.wb, k.lsig, k.rs, k.lm, k.lm/k.kr, k.alpha, k.kr, k.tau_m, ';'.join('%.17g' % v for v in q), r, r, tmp))
    subprocess.run(['octave', '--no-gui', '--norc', '-q', tmp/'go.m'], check=True, cwd=tmp)
    worst = np.abs(np.loadtxt(tmp/'out.txt') - np.array(xs)).max()
    print('ekf_im_step.m against the port, %d steps: largest difference %.1e' % (n, worst))
    assert worst < 1e-10


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--library', type=pathlib.Path, help='clone of the repository library')
    arg = ap.parse_args()
    check_machine()
    if arg.library:
        with tempfile.TemporaryDirectory() as d:
            check_observer(arg.library.resolve(), pathlib.Path(d))
            check_kalman(arg.library.resolve(), pathlib.Path(d))
    print('all checks passed')
