"""Machines and discrete adaptive observer shared by the scripts of the note psm_nonlinear_observer (pwr-control).

obs_step is the single function of the two versions of the note: version 1 (Ld/Lq 0.85 to 1) has ld = lq = ls, version 2
(strongly salient machine) has the two inductances. Everything is in per unit of the machine, except the time and the gains
of the alignment loop. Machines are seen from the inverter: the output inductor is in series with their own R, Ld and Lq.
"""
import os
import numpy as np
from numba import njit

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
# --- data of the motor, all here: one of the six three-phase systems of a 1.1 MNm, 15 rpm machine (data given by Davide, January 2027)
RPM, PP = 15., 60                                                     # rated speed, pole pairs (120 poles)
TNOM, INOM = 1100e3/6, 309.                                           # rated torque [Nm], rated current [A rms], i_d = 0
KLR = 10.                                                             # assumption: L and R ten times the declared ones (1 = as declared)
LDM, LQM, RSM = KLR*6*.053e-3, KLR*6*.073e-3, KLR*6*.783e-3           # [H], [H], [Ohm]
SAL = 2.5                                                             # Lq/Ld of the salient version: same motor, same Ld
JM = 900e3/6/6                                                        # [kg m2] assumption: inertia of the machine of inv_psm, per system
# --- inverter inv690V_250kW of the model inv_psm
TS = 125e-6                                                           # 4 kHz PWM, double update
LF, RF = .23e-3, 1.8e-3                                               # output inductor
UDC, TDEAD, FPWM = 1070., 3e-6, 4e3
# --- tuning
WI, WX, WG = 2*np.pi*100, 30., 60.                                    # bandwidths: current error, chi, speed law [rad/s]
ZA, WA = 1., 10.                                                      # alignment loop: damping, natural frequency [rad/s]
KA, KAI = 2*ZA*WA, WA**2
WS = 60.                                                              # natural frequency of the alignment loop on the injection [rad/s]
KPSI = .2                                                             # k_psi [pu]


class Machine:
    """machine seen from the inverter: the output inductor is in series with R, Ld and Lq; salient: current at maximum torque
    per ampere, otherwise i_d = 0"""
    def __init__(s, ld, lq, rs=RSM, salient=False, jm=JM):
        s.pp, s.ib, s.salient = PP, INOM*np.sqrt(2), salient
        s.phi = TNOM/(1.5*PP*s.ib)                                    # magnet flux from rated torque and current, i_d = 0
        s.rsm, s.ldm, s.lqm = rs, ld, lq                              # machine alone
        s.rs, s.ld, s.lq = rs + RF, ld + LF, lq + LF                  # seen from the inverter
        s.wm = RPM/60*2*np.pi; s.wb = s.wm*PP; s.ub = s.phi*s.wb; s.zb = s.ub/s.ib; s.lb = s.zb/s.wb
        s.tb = 1.5*PP*s.phi*s.ib; s.ta = jm*s.wm/s.tb                 # torque base, starting time with the base torque [s]
        s.m = (s.rs/s.zb, s.ld/s.lb, s.lq/s.lb, 1.)                   # rs, ld, lq, phi_m in per unit
        s.dt = TDEAD*FPWM*UDC/s.ub                                    # dead-time voltage error per phase, pu

    def gains(s, kpsi, wi=WI, wx=WX, wg=WG, wa=WA, ws=WA):
        """kp, ki, 1/gamma, k_psi, kA, kAi, kAs, kAis: per unit, the last four in 1/s and 1/s^2"""
        rs, _, lq, _ = s.m
        return (wi/s.wb*lq - rs, wx*wi/s.wb**2*lq, wg*wi/s.wb**2*lq, kpsi, 2*ZA*wa, wa**2, 2*ZA*ws, ws**2)

    def current(s, a):
        """i_d + j i_q (pu) of the current a (pu, with sign)"""
        if not s.salient:
            return complex(0, a)
        dl = s.m[2] - s.m[1]; d = (1 - np.sqrt(1 + 8*(dl*a)**2))/(4*dl)
        return complex(d, np.sign(a)*np.sqrt(a*a - d*d))


M1 = Machine(LDM, LQM)                                                # version 1, low saliency
M2 = Machine(LDM, SAL*LDM, salient=True)                              # version 2, strongly salient

VALUES = {}


def val(name, x, nd=None):
    """store a number of the note (nd decimals, or a ready string) and return its text"""
    s = x if isinstance(x, str) else f'{x:.{nd}f}'
    if s.startswith('-') and not s.strip('-0.'):
        s = s[1:]                                                     # no "-0.00"
    VALUES[name] = s
    return s


fm = lambda x, n: '\\num{' + val('tmp', x, n) + '}'


def dat(name, head, cols, fmt='%.5g'):
    np.savetxt(os.path.join(FIG, name + '.dat'), np.column_stack(cols), fmt=fmt, header=' '.join(head), comments='')


def rows(name, lines):
    with open(os.path.join(FIG, name + '.tex'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def write_values(name, script):
    with open(os.path.join(FIG, name + '.tex'), 'w') as f:
        f.write(f'% written by {script}\n' + ''.join(f'\\setval{{{k}}}{{{v}}}\n' for k, v in VALUES.items() if k != 'tmp'))


@njit
def obs_step(s, isab, uab, o, g, wb, T, ver=3., ds=0., c=1.):
    """one step of the observer (Appendix A of the note).
    s: theta0 [rad], omega_hat, i_hat, psi_hat, chi_hat, x0 [rad/s]; isab: current sampled now; uab: voltage of the next period
    o: rs, ld, lq, phi_m; g: see Machine.gains; ds: angle error given by the start method, c: weight of the EMF angle
    ver: 0 A, 1 B, 2 C, 3 C with the term -omega_hat*xi faded out between 0.2 and 0.4 pu"""
    th0, wh, ih, psi, chi, x0 = s; rs, ld, lq, phm = o; kp, ki, gi, kpsi, kA, kAi, kAs, kAis = g
    i = isab*np.exp(-1j*th0); f = psi - lq*i; ep = wh*f + chi; e = i - ih
    a = f if ver == 0 else (ep if wh >= 0 else -ep)
    da = c*np.arctan2(a.imag, a.real); ds = (1 - c)*ds
    w0 = wh + (kA*da + kAs*ds + x0)/wb; xi = -kpsi*(psi - (phm + ld*i.real + 1j*lq*i.imag))
    m = max(ver - 1, 0.) if ver <= 2 else min(1., max(0., (.4 - abs(wh))/.2))
    h = np.exp(-.5j*w0*wb*T); u = uab*np.exp(-1j*th0)*h
    psi2 = h*(h*psi + wb*T*(u - rs*i + xi))
    chi2 = h*(h*chi + wb*T*(c*(1j*ki*e - m*wh*xi) - (1 - c)*kpsi*chi))
    v = u - rs*ih + kp*e - 1j*(wh*psi + chi) + (w0 - wh)*(ld*i.imag - 1j*lq*i.real)
    ih2 = ih + wb*T*(v.real/ld + 1j*v.imag/lq)
    wh2 = wh + wb*T*gi*((psi.imag - ld*i.imag)*e.real - (psi.real - lq*i.real)*e.imag)
    return (th0 + w0*wb*T, wh2, ih2, psi2, chi2, x0 + T*(kAi*da + kAis*ds)), i, w0, ep


@njit
def didt(i, v, w, m, wb):
    """current derivative of the machine in the rotor frame, per second"""
    rs, ld, lq, ph = m
    return wb*((v.real - rs*i.real + w*lq*i.imag)/ld + 1j*(v.imag - rs*i.imag - w*(ld*i.real + ph))/lq)


@njit
def dead(us, isab, dv):
    """mean voltage applied with the dead-time error dv per phase, opposed to the current"""
    ia = isab.real; ib = -.5*ia + .8660254*isab.imag; ic = -ia - ib; a = -.5 + .8660254j
    return us - dv*2/3*(np.sign(ia) + np.sign(ib)*a + np.sign(ic)*np.conj(a))


# --- error system of the adaptive observer with currents held constant in the estimated frame, per unit (salient machine included)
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
