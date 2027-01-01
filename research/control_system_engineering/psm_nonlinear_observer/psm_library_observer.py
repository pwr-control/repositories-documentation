"""Observers of the library (repository pwr-control/library, C Caller bemf_obsv and bemf_obsv_ipm) for the note
psm_nonlinear_observer: the same operations of the C code, in double precision, plus the equations in continuous time.

lib_step is one call of bemf_obsv_ipm_process (commit 2fb7d51). With ld = lq, hf_voltage = 0 and fb_compensation = 0 it is bemf_obsv_process.
Everything is in per unit, in the frame of the stator (alpha + j beta), except the time [s] and the gains of the PLL.
Compared with the C code compiled in double precision: the states of bemf_obsv are the same within 1e-12, those of bemf_obsv_ipm with the
injection within 1e-7; without injection, near zero speed, the observer is not stable and the rounding differences grow up to 2e-2 rad.
"""
import math
import numpy as np
from numba import njit

LISTEN, FIND, PUSH, RUN = 0., 1., 2., 3.                              # start_state
NZ, NR, NMAX = 9, 22, 64                                              # complex states, real states, samples of the buffers
# real states
TH, WH, WF, STATE, COUNT, TRAVEL, MXX, MXY, LEVEL, SIGN, HFN, DC, DS, QC, QS, UHF, IQS, DHF, WEIGHT, IDH, IQH, EPS = range(NR)


def pll(ts, w1, w2):
    """kalman_omega and kalman_theta for two real poles w1, w2 [rad/s], as the function di_obs of the models"""
    p1, p2 = math.exp(-w1*ts), math.exp(-w2*ts); l1 = 2 - (p1 + p2)
    return (p1*p2 - 1 + l1)/ts, l1


def lib_par(m, wb, ts, fb_p=(.2, .2), p=(0., 0.), poles=(1., 4.), comp=None, fb_comp=1., fcut=20., uh=0., fh=500., whf=60., w1=.1, w2=.2, iq_push=.5):
    """parameters of lib_step. m: rs, ld, lq, psi_m of the observer; poles of the PLL over wb; comp: phase_compensation_omega (None: 2 wb ts);
    uh, fh: voltage [pu] and frequency [Hz] of the injection"""
    rs, ld, lq, ph = m; kw, kt = pll(ts, poles[0]*wb, poles[1]*wb)
    nh = 4*int(min(max(.25/(fh*ts) + .5, 2), 16)); dl = lq - ld
    ihf = .5*nh*uh*wb*ts/(2*math.sin(math.pi/nh)*ld)
    return (ts, wb, rs, ld, lq, ph, fb_p[0], p[0], fb_p[1], p[1], kw, kt, 2*wb*ts if comp is None else comp, fb_comp, fcut*ts*2*math.pi,
            uh, float(nh), whf**2*ts, 2*whf*ts, lq/dl if abs(dl) > .01*lq else 0., .04*ihf**2 + 1e-12, .1/nh, w1, w2, iq_push, whf)


def lib_state(par):
    """state after reset: z complex (psi_s, psi_r, psi_r of the next call, lq*i, u - rs*i, sum of i over a period, back-EMF filtered, means of the
    straight line x and y), r real, b buffers"""
    r = np.zeros(NR); r[SIGN] = 1.; r[WEIGHT] = 1.; r[STATE] = LISTEN if par[15] > 0 else RUN
    return np.zeros(NZ, np.complex128), r, np.zeros((2, NMAX), np.complex128)


@njit
def clip(x, a, b):
    return min(b, max(a, x))


@njit
def turn_angle(x):
    """into -pi ... pi"""
    return x - 2*np.pi*np.floor((x + np.pi)/(2*np.pi))


@njit
def change(r, z, state):
    r[STATE] = state; r[COUNT] = 0.; r[IQS] = 0.; r[TRAVEL] = 0.; r[MXX] = r[MXY] = 0.; z[7] = z[8] = 0.


@njit
def line(z, r, g, x, y):
    """one more sample of the straight line y = slope*x + constant, x and y vectors: means, gain g"""
    z[7] += g*(x - z[7]); z[8] += g*(y - z[8]); r[MXX] += g*(abs(x)**2 - r[MXX]); r[MXY] += g*((x*np.conj(y)).real - r[MXY])


@njit
def slope(z, r, k, xx):
    """slope of the line; k: 1 any constant, less than 1 a small constant is preferred; xx: change of x below which y tells nothing, squared"""
    return (r[MXY] - k*(z[7]*np.conj(z[8])).real)/(r[MXX] - k*abs(z[7])**2 + xx)


@njit
def frame(r, th, w, i, par):
    """the estimated frame goes to this angle at the next sample, with this speed; i: current at this sample"""
    f = i*np.exp(-1j*(th - w*par[1]*par[0])); r[TH] = turn_angle(th); r[WH] = r[WF] = w; r[IDH], r[IQH] = f.real, f.imag


@njit
def flux_start(r, z, i, par):
    """the angle is that of the magnets: the flux starts from them"""
    change(r, z, RUN); z[1] = z[2] = par[5]*np.exp(1j*r[TH]); z[3] = par[4]*i; z[0] = z[1] + z[3]


@njit
def lib_step(z, r, b, u, i, par):
    """u: voltage applied from this sample to the next one (injection included), i: current at this sample. Afterwards r[TH] is the angle at
    the next sample, r[IDH], r[IQH] the current without the injection in the frame of the angle at this sample, r[UHF] the next voltage to inject"""
    (ts, wb, rs, ld, lq, ph, fb1, p1, fb2, p2, kw, kt, comp, fbc, g0, uh, nh, hkw, hkt, hgain, hfloor, lstep, w1, w2, iqp, whf) = par
    th, wh, wf = r[TH], r[WH], r[WF]; e = np.exp(1j*th); idq = i*np.conj(e); dl = lq - ld
    pa = max(ph - dl*idq.real, .2*ph); ea = pa - (z[1]*np.conj(e)).real                                  # active flux and its error along d
    s = clip((abs(wf) - .25)/.5, 0., 1.); fb, p = fb1 + s*(fb2 - fb1), p1 + s*(p2 - p1)                  # gains against the speed
    kq = dl*idq.imag/pa
    psi = z[0] + wb*ts*(u - rs*i - p*z[0] + fb*(pa*e - z[1] + 1j*kq*ea*e))                              # flux of the stator
    psir = z[0] - z[3]                                                                                  # two samples before it is used
    ufb = fb*ea - p*(z[0]*np.conj(e)).real
    dfb = clip(fbc*ufb/pa*wh/(wh*wh + max(.05, .7*fb*abs(kq))**2), -.25, .25)
    eps = turn_angle(np.arctan2(z[1].imag, z[1].real) + comp*wf + dfb - th); wgt = 1.
    if uh > 0:
        inject(r, z, b, i, idq, e, par)
        wgt = clip((abs(wh) - w1)/max(w2 - w1, .001), 0., 1.) if r[STATE] == RUN else (1. if r[STATE] == LISTEN else 0.)
    else:
        r[IDH], r[IQH] = idq.real, idq.imag
    r[WEIGHT] = wgt; r[EPS] = eps = wgt*eps + (1 - wgt)*r[DHF]
    wh2 = wh + eps*(wgt*kw + (1 - wgt)*hkw)/wb; dth = eps*(wgt*kt + (1 - wgt)*hkt) + wh*wb*ts; emf = z[4] - (lq*i - z[3])/(wb*ts)
    z[4] = u - rs*i; z[0] = psi; z[3] = lq*i; z[1] = z[2]; z[2] = psir
    r[TH] = turn_angle(th + dth); r[WH] = wh2; r[WF] = wf + g0*(wh2 - wf)
    if r[STATE] != RUN:
        start(r, z, emf, (emf*np.conj(e)).imag, i, dth, par)


@njit
def inject(r, z, b, i, idq, e, par):
    """current without the injection, error of the angle and next sample of the voltage"""
    ts, wb, lq, ld, uh, nh, hgain, hfloor, lstep, w2 = par[0], par[1], par[4], par[3], par[15], par[16], par[19], par[20], par[21], par[23]
    n = int(r[HFN]); a = 2*np.pi/nh; c, s = np.cos(a*n), np.sin(a*n)
    on = r[STATE] == FIND or r[STATE] == PUSH or (r[STATE] == RUN and abs(r[WF]) < 1.1*w2)
    r[LEVEL] = lev = clip(r[LEVEL] + (lstep if on else -lstep), 0., 1.)
    z[5] += i - b[0, n]; b[0, n] = i; mean = z[5]/nh*np.conj(e)                                          # mean of a period, frame of the stator
    d = .5*(nh - 1)*r[WH]*wb*ts; x = r[SIGN]*(idq - mean); y = b[1, n]; b[1, n] = x
    r[DC] += c*(x.real - y.real); r[DS] += s*(x.real - y.real); r[QC] += c*(x.imag - y.imag); r[QS] += s*(x.imag - y.imag)
    r[DHF] = clip(hgain*(r[DC]*r[QC] + r[DS]*r[QS])/max(r[DC]**2 + r[DS]**2, hfloor), -.5, .5)
    f = idq + lev*(mean*(1 + 1j*d) - idq); r[IDH], r[IQH] = f.real, f.imag
    r[UHF] = lev*r[SIGN]*uh*c; r[HFN] = 0. if n == int(nh) - 1 else n + 1.


@njit
def emf_angle(e, w):
    """angle of the magnets that, turning at speed w, give the back-EMF e"""
    return np.arctan2(e.real, -e.imag) if w < 0 else np.arctan2(-e.real, e.imag)


@njit
def listen(r, z, emf, i, par):
    """is the rotor turning? With no current the back-EMF is a vector that turns plus a constant, the error of inverter and sensors: its
    change in a sample, turned back by 90 degrees, is the straight line w*wb*ts*(e - constant)"""
    h = par[1]*par[0]; g = min(4.*h, .5); delay = h/g + .5*h; wmin = max(par[23], .1); ph = par[5]; n = r[COUNT]
    last = z[6]; z[6] = e = last + g*(emf - last); line(z, r, min(3./n, 1.), last, -1j*(e - last))      # weight: square of the time
    if n*h*wmin < 4.:                                                 # in the meantime a frame for the regulators, the whole e along q
        w = abs(e)/ph; w = -w if r[MXY] < 0 else w; frame(r, emf_angle(e, w) + w*delay, w, i, par)
        return
    k = slope(z, r, 1., 1e-6); w = k/h
    if abs(w) > wmin:
        e = e - z[7] + z[8]/k                                         # without the constant
        if abs(e) > .75*wmin*ph:
            frame(r, emf_angle(e, w) + w*delay, w, i, par); flux_start(r, z, i, par)
            return
    frame(r, .3, 0., i, par); change(r, z, FIND)


@njit
def start(r, z, emf, eq, i, dth, par):
    """LISTEN: is the rotor turning? FIND: axis of the magnets by injection. PUSH: north or south, from the back-EMF eq along q against the speed"""
    ts, ph, lstep, iqp, whf = par[0], par[5], par[21], par[24], par[25]
    r[COUNT] += 1; n = r[COUNT]
    if r[STATE] == LISTEN:
        listen(r, z, emf, i, par)
        return
    if r[STATE] == FIND:
        if n*ts*whf > 12.:
            change(r, z, PUSH)
        return
    r[IQS] = iqp*min(1., n*lstep); r[TRAVEL] += dth; line(z, r, 1./n, r[WH] + 0j, eq + 0j)
    if abs(r[TRAVEL]) < .5:
        return
    flux = slope(z, r, .975, .01**2)
    if abs(flux) < .5*ph:
        if abs(r[TRAVEL]) > 10.:
            change(r, z, FIND)
        return
    if flux < 0:                                                      # estimated d axis on the south: half a turn, same voltage
        r[SIGN] *= -1; r[UHF] *= -1; r[IDH] *= -1; r[IQH] *= -1; r[TH] += -np.pi if r[TH] > 0 else np.pi
    flux_start(r, z, i, par)


@njit
def lib_rhs(psi, th, wh, wf, u, i, k, p, Kt, Kw, wc, m, wb, fbc):
    """equations of the note in continuous time, without injection: derivatives of psi_s, theta, omega, omega_flt [per second].
    k, p: fb_p and p; Kt = kalman_theta/ts, Kw = kalman_omega/ts; wc: bandwidth of the filter of the speed [rad/s]"""
    rs, ld, lq, ph = m; e = np.exp(1j*th); idq = i*np.conj(e); dl = lq - ld; pr = psi - lq*i
    pa = max(ph - dl*idq.real, .2*ph); ea = pa - (pr*np.conj(e)).real; kq = dl*idq.imag/pa
    dfb = clip(fbc*(k*ea - p*(psi*np.conj(e)).real)/pa*wh/(wh*wh + max(.05, .7*k*abs(kq))**2), -.25, .25); eps = turn_angle(np.arctan2(pr.imag, pr.real) + dfb - th)
    return wb*(u - rs*i - p*psi + k*(pa*e - pr + 1j*kq*ea*e)), wb*wh + Kt*eps, Kw/wb*eps, wc*(wh - wf), eps
