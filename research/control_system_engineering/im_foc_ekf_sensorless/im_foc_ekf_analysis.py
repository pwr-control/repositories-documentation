#!/usr/bin/env python3
"""Companion script of the note im_foc_ekf_sensorless (pwr-control, repositories-documentation), rev. 01.

Induction machine of the models im_analysis_and_design and inv_im of modelization-and-control (ABB M3BP 355MLB 6, 261 kW,
460 V, 60 Hz, six poles) fed by a two-level inverter (4 kHz PWM, double update, control at 8 kHz) through a 230 uH inductor
from a 1200 V DC link. The script computes every number and curve of the note and writes them in figures/:

  values.tex      numbers printed in the note with \\val{name}
  table_*.tex     rows of the tables
  *.dat           data of the charts, drawn by pgfplots in the note

Sections: 1 machine, per unit and drive data; 2 filter; 3 drive simulation; 4 loops; 5 discretization of the prediction and
observability; 6 runs R1 to R4; 7 tuning of Q of the flux, limits of the dead-time compensation, sensitivity, switched bridge.

Run: python3 im_foc_ekf_analysis.py   (numpy, scipy, numba; about half a minute on four cores)
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
from scipy.linalg import expm
from scipy.optimize import brentq

T_START = time.time()
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(FIG, exist_ok=True)
VALUES = {}


def val(name, x, nd=None):
    """store a number of the note (nd decimals, or a ready string) and return its text"""
    s = x if isinstance(x, str) else f'{x:.{nd}f}'
    if s.startswith('-') and not s.strip('-0.'):
        s = s[1:]                                                     # no "-0.00"
    VALUES[name] = s
    return s


def dat(name, head, cols, fmt='%.5g'):
    np.savetxt(os.path.join(FIG, name + '.dat'), np.column_stack(cols), fmt=fmt, header=' '.join(head), comments='')


def rows(name, lines):
    with open(os.path.join(FIG, name + '.tex'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ---------------------------------------------------------------------------------------------------------------------
# 1. machine (formulas of im_setup of the library), bases, per unit coefficients, drive
# ---------------------------------------------------------------------------------------------------------------------
def im_machine(P=261e3, U=460., I=411., f=60., rpm=1195., poles=6, eta=.95, Rs=2e-3, U0=460., I0=180., Ucc=77., Icc=470., fcc=50.,
               J=5., friction=.75):
    """equivalent circuit from the nameplate, the no-load test (U0, I0) and the locked-rotor test (Ucc, Icc, fcc)"""
    m = dict(Rs=Rs, J=J, pp=poles/2, wb=2*np.pi*f, I=I, U=U, rpm=rpm)
    m['wm'] = m['wb']/m['pp']; m['slip'] = 1 - rpm/(60*f/m['pp'])
    m['Tn'] = P/eta/m['wm']; m['Tshaft'] = P/(rpm*2*np.pi/60)
    Ls = U0/np.sqrt(3)/I0/m['wb']; Ll = np.sqrt((Ucc/np.sqrt(3)/Icc)**2 - (2*Rs)**2)/(2*np.pi*fcc)/2; Lm = Ls - Ll; Lr = Lm + Ll

    def circuit(Rr):
        zr = Rr/m['slip'] + 1j*m['wb']*Ll; zm = 1j*m['wb']*Lm; i = U/np.sqrt(3)/(Rs + 1j*m['wb']*Ll + zr*zm/(zr + zm))
        return 3*abs(i*zm/(zr + zm))**2*Rr/m['slip']/m['wm'], abs(i)
    Rr = Rs/5
    while not .95*m['Tn'] <= circuit(Rr)[0] <= 1.05*m['Tn']:          # search of im_setup: torque within 5 %
        Rr += Rs/100
    m['Tcircuit'], m['Icircuit'] = circuit(Rr)
    m.update(Ls=Ls, Lm=Lm, Lr=Lr, Ll=Ll, Rr=Rr, Lsig=Ls - Lm**2/Lr, taur=Lr/Rr, ub=np.sqrt(2/3)*U, ib=np.sqrt(2)*I)
    m['zb'] = m['ub']/m['ib']; m['lb'] = m['zb']/m['wb']; m['psib'] = m['ub']/m['wb']; m['Tb'] = 1.5*m['pp']*m['psib']*m['ib']
    m['fric'] = friction*m['Tn']/m['wm']; m['taum'] = J*m['wm']/m['Tb']
    return m


M = im_machine()
UDC, TS, FPWM, TD = 1200., 125e-6, 4000., 3e-6                        # DC link, control period, PWM frequency, dead time
LFI, RFI = 230e-6, 157*.05*230e-6                                     # output inductor: resistance as in the library
WB, TAUM = M['wb'], M['taum']
SIG0, RS0 = M['Lsig']/M['lb'], M['Rs']/M['zb']                        # machine alone
SIG, RST = SIG0 + LFI/M['lb'], RS0 + RFI/M['zb']                      # with the output inductor
LMN, LRN, AL, KR = M['Lm']/M['lb'], M['Lr']/M['lb'], M['Rr']/M['Lr']/WB, M['Lm']/M['Lr']
BETA = LMN/(SIG*LRN); GAMMA = RST/SIG + BETA*AL*LMN
UC = UDC/np.sqrt(3)/M['ub']                                           # unit of control voltage in pu
DV = TD*FPWM*UDC                                                      # dead-time voltage error per phase [V]
TNOM = M['Tn']/M['Tb']; BFR = M['fric']*M['wm']/M['Tb']               # rated torque; friction torque at 1 pu of speed
QADC, SIGI = 1049.835/2048, 1.                                        # current measurement: step and noise [A]

print('=== 1. machine and drive ===')
print(f"Rr {M['Rr']*1e3:.3f} mOhm, Ls {M['Ls']*1e3:.4f} mH, Lm {M['Lm']*1e3:.4f} mH, Lsigma {M['Lsig']*1e3:.4f} mH, tau_r {M['taur']:.3f} s")
print(f"ub {M['ub']:.1f} V, ib {M['ib']:.1f} A, Zb {M['zb']:.4f} Ohm, Lb {M['lb']*1e3:.4f} mH, psib {M['psib']:.4f} Wb, Tb {M['Tb']:.0f} Nm, tau_m {TAUM:.4f} s")
print(f"torque_nom {M['Tn']:.0f} Nm = {TNOM:.3f} pu, shaft torque {M['Tshaft']:.0f} Nm = {M['Tshaft']/M['Tb']:.3f} pu, circuit at {M['rpm']:.0f} rpm "
      f"{M['Tcircuit']:.0f} Nm and {M['Icircuit']:.0f} A, friction {BFR:.3f} pu at 1 pu")
print(f"machine: sigma {SIG0:.5f}, Rs {RS0:.5f}, Lm {LMN:.4f}, Lr {LRN:.4f}, alpha {AL:.6f}, kr {KR:.4f}, beta {LMN/(SIG0*LRN):.3f}, gamma {RS0/SIG0 + LMN**2/(SIG0*LRN)*AL:.5f}")
print(f"with LFi: sigma {SIG:.5f} ({SIG/SIG0:.2f} times), Rs {RST:.5f}, beta {BETA:.3f}, gamma {GAMMA:.5f}; "
      f"L' {(M['Lsig'] + LFI)*1e3:.3f} mH, R' {(M['Rs'] + RFI + KR**2*M['Rr'])*1e3:.2f} mOhm")
print(f"dead time: {DV:.1f} V per phase, vector {4/3*DV:.1f} V = {4/3*DV/M['ub']:.4f} pu, {4/3*DV/((M['Rs'] + RFI)*M['ib']):.1f} times (Rs + RFi) ib")

# ---------------------------------------------------------------------------------------------------------------------
# 2. filter: one step of the library function ekf_im_step.m (rev. 01), and the filter of rev. 00 for comparison
# ---------------------------------------------------------------------------------------------------------------------
RMEAS = (SIGI**2 + QADC**2/12)/M['ib']**2                             # R: sensor noise and quantization
QI = (TS*WB*.02/SIG)**2                                               # Q of the currents: 2 % of voltage uncertainty
Q_NEW, Q_OLD = 1e-7, 1e-10                                            # Q of the flux: proposed; rev. 00 of the note and library
ENOM = np.array([TS, WB, SIG, RST, LMN, LRN, AL, TAUM])               # data of the filter


def qdiag(q_psi):
    return np.array([QI, QI, q_psi, q_psi, 1e-10, 1e-6])


@njit(nogil=True)
def mul(A, B, C, transposed):
    """C = A B, or A B^T (no allocation: the filter runs 8000 times per simulated second)"""
    for i in range(6):
        for j in range(6):
            s = 0.
            for k in range(6):
                s += A[i, k]*(B[j, k] if transposed else B[k, j])
            C[i, j] = s


@njit(nogil=True)
def ekf_step(x, P, u, y, hold, wake, e, q, r, order, cov, W):
    """prediction with the voltage applied in the last interval, correction with the current sampled now: x and P are updated in place.
    order of the state prediction (1 Euler, 2 Taylor) and of the transition matrix of the covariance; W: work space (6, 6, 6)"""
    ts, wb, s, rs, lm, lr, a, tm = e
    b = lm/(s*lr); g = rs/s + b*a*lm; kr = lm/lr; A, F, S, V, G, K = W[0], W[1], W[2], W[3], W[4], W[5]
    if hold:
        for i in range(6):
            P[i, 4] = P[i, 5] = P[4, i] = P[5, i] = 0.
        x[4] = x[5] = 0.
    elif wake:
        P[4, 4] = P[5, 5] = 1e-4
    ia, ib, pa, pb, om, tl = x
    f = (wb*(-g*ia + b*a*pa + b*om*pb + u.real/s), wb*(-g*ib + b*a*pb - b*om*pa + u.imag/s),
         wb*(a*lm*ia - a*pa - om*pb), wb*(a*lm*ib - a*pb + om*pa), (kr*(pa*ib - pb*ia) - tl)/tm, 0.)
    # Jacobian A = df/dx [1/s]
    A[0, 0] = A[1, 1] = -wb*g; A[0, 2] = A[1, 3] = wb*b*a; A[0, 3] = wb*b*om; A[1, 2] = -wb*b*om; A[0, 4] = wb*b*pb; A[1, 4] = -wb*b*pa
    A[2, 0] = A[3, 1] = wb*a*lm; A[2, 2] = A[3, 3] = -wb*a; A[2, 3] = -wb*om; A[3, 2] = wb*om; A[2, 4] = -wb*pb; A[3, 4] = wb*pa
    A[4, 0] = -kr*pb/tm; A[4, 1] = kr*pa/tm; A[4, 2] = kr*ib/tm; A[4, 3] = -kr*ia/tm; A[4, 5] = -1/tm
    for i in range(6):                                                # prediction of the state and transition matrix
        x[i] += ts*f[i]
        for j in range(6):
            if order == 2:
                x[i] += ts*ts/2*A[i, j]*f[j]
            F[i, j] = ts*A[i, j] + (1. if i == j else 0.)
    if cov == 2:
        mul(A, A, V, False)
        for i in range(6):
            for j in range(6):
                F[i, j] += ts*ts/2*V[i, j]
    mul(F, P, V, False); mul(V, F, S, True)                           # covariance of the prediction
    for i in range(6):
        S[i, i] += 0. if hold and i > 3 else q[i]
    s00 = S[0, 0] + r; s11 = S[1, 1] + r; s01 = S[0, 1]; d = s00*s11 - s01*s01; e0 = y.real - x[0]; e1 = y.imag - x[1]
    for i in range(6):                                                # gain, correction, G = I - K C
        K[i, 0] = (S[i, 0]*s11 - S[i, 1]*s01)/d; K[i, 1] = (S[i, 1]*s00 - S[i, 0]*s01)/d
        x[i] += K[i, 0]*e0 + K[i, 1]*e1
        for j in range(6):
            G[i, j] = (1. if i == j else 0.) - (K[i, j] if j < 2 else 0.)
    mul(G, S, V, False); mul(V, G, S, True)                           # Joseph form
    for i in range(6):
        for j in range(6):
            P[i, j] = (S[i, j] + S[j, i])/2 + r*(K[i, 0]*K[j, 0] + K[i, 1]*K[j, 1])


@njit(nogil=True)
def replay(u, y, e, q, r, order, cov, nhold):
    """filter in open loop on recorded voltage and current"""
    x = np.array([0., 0., 1e-3, 0., 0., 0.]); P = np.eye(6)*1e-4; o = np.zeros((len(y), 6)); W = np.zeros((6, 6, 6))
    for k in range(len(y)):
        ekf_step(x, P, u[k], y[k], k < nhold, k == nhold, e, q, r, order, cov, W); o[k] = x
    return o


@njit(nogil=True)
def replay_rev00(u, y, scale, s, rs, lm, lr, a, mu, jn, ts, wb):
    """filter of the library before November 2026: x+ = Ad(x) x + ts wb B u with the Jacobian in Ad, data of the machine alone"""
    b = lm/(s*lr); g = rs/s + b*a*lm; x = np.array([0., 0., 1., 1., 0., 0.])*ts; P = np.zeros((6, 6)); o = np.zeros((len(y), 6))
    Q = np.diag(np.array([ts**2, ts**2, ts, ts, 1., 1.]))*ts/10
    for k in range(len(y)):
        i1, i2, p1, p2, w, tl = x
        A = np.array([[-g, 0, b*a, 0, b*p2, 0], [0, -g, 0, b*a, -b*p1, 0], [a*lm, 0, -a, 0, -p2, 0], [0, a*lm, 0, -a, p1, 0],
                      [-mu*p2, mu*p1, mu*i2, -mu*i1, 0, -1/jn], [0, 0, 0, 0, 0, 0.]])
        A6 = np.zeros((6, 6)); A6[0, 3] = b; A6[1, 2] = -b; A6[2, 3] = -1; A6[3, 2] = 1
        xp = (np.eye(6) + ts*wb*A + ts*A6*w)@x; xp[0] += ts*wb/s*u[k].real*scale; xp[1] += ts*wb/s*u[k].imag*scale
        F = np.eye(6) + ts*wb*(A + A6*w); S = F@P@F.T + Q; Z = S[:2, :2].copy(); Z[0, 0] += ts; Z[1, 1] += ts
        K = S[:, :2].copy()@np.linalg.inv(Z); x = xp + K@np.array([y[k].real - xp[0], y[k].imag - xp[1]])
        G = np.eye(6); G[:, :2] -= K; P = G@S; o[k] = x
    return o


# ---------------------------------------------------------------------------------------------------------------------
# 3. drive: machine in physical units, discrete control at 8 kHz, averaged or switched bridge
# ---------------------------------------------------------------------------------------------------------------------
RA = np.exp(2j*np.pi/3); RB = np.conj(RA)


@njit(nogil=True)
def sgn(v):
    return 1. if v > 0 else (-1. if v < 0 else 0.)


@njit(nogil=True)
def sat(v, lim):
    return min(max(v, -lim), lim)


@njit(nogil=True)
def deriv(i, p, w, u, m, Tx):
    L, R, kr, itr, Lm, pp, J, B = m
    return (u - R*i + kr*(itr - 1j*pp*w)*p)/L, itr*(Lm*i - p) + 1j*pp*w*p, (1.5*pp*kr*(np.conj(p)*i).imag - B*w - Tx)/J


@njit(nogil=True)
def plant(i, p, w, th, u, h, n, m, Tx):
    """n Runge-Kutta steps of length h: stator current [A], rotor flux [Vs], shaft speed [rad/s], electrical angle; u voltage vector [V]"""
    for _ in range(n):
        a1, b1, c1 = deriv(i, p, w, u, m, Tx); a2, b2, c2 = deriv(i + h/2*a1, p + h/2*b1, w + h/2*c1, u, m, Tx)
        a3, b3, c3 = deriv(i + h/2*a2, p + h/2*b2, w + h/2*c2, u, m, Tx); a4, b4, c4 = deriv(i + h*a3, p + h*b3, w + h*c3, u, m, Tx)
        th += h*m[5]*(w + h/6*(c1 + c2 + c3))
        i += h/6*(a1 + 2*a2 + 2*a3 + a4); p += h/6*(b1 + 2*b2 + 2*b3 + b4); w += h/6*(c1 + 2*c2 + 2*c3 + c4)
    return i, p, w, th


@njit(nogil=True)
def sim_loop(wref, Text, noise, pl, e, q, r, g, o):
    """one pass per control period. pl: data of the machine; e, q, r: filter; g: gains; o: options (see simulate)"""
    Rs, Rr, Lm, Ll, LF, RF, J, B, pp, ib_, ub_, psib, Tb = pl
    sless, comp, band, td, bridge, order, cov, thold, ndel, off_a, off_b, gain_b, ku, stop = o
    kpc, kic, kpf, kif, kpw, kiw, Tlim, ixmax = g
    Lr = Lm + Ll; kr = Lm/Lr; L = Lr - Lm*Lm/Lr + LF; m = (L, Rs + RF + kr*kr*Rr, kr, Rr/Lr, Lm, pp, J, B)
    N = len(wref); out = np.zeros((N, 15)); ue = np.zeros(N, np.complex128); ye = np.zeros(N, np.complex128)
    i = 0j; p = 0j; w = 0.; th = 0.
    x = np.array([0., 0., 1e-3, 0., 0., 0.]); P = np.eye(6)*1e-4; W = np.zeros((6, 6, 6)); held = True
    uh = np.zeros(4, np.complex128); uc = np.zeros(4, np.complex128); ad = np.exp(-TS*2*np.pi*10)
    f1 = f2 = xw = xf = 0.; xi = 0j; ob = 0j; wm = WB/pp; dv = td*FPWM*UDC
    d = np.zeros(3); tr = np.zeros(3); lv = np.zeros(3); ev = np.zeros(8)
    for k in range(N):
        # measurement of the currents of phases a and b: offset, gain error, noise, 12 bit
        ia = i.real + SIGI*noise[k, 0] + off_a; ib = (1 + gain_b)*(i*RB).real + SIGI*noise[k, 1] + off_b
        ia = np.round(ia/QADC)*QADC; ib = np.round(ib/QADC)*QADC; y = complex(ia, (ia + 2*ib)/np.sqrt(3))/ib_
        # estimators: filter with the voltage applied in the last interval (command of ndel steps before); current model with the encoder
        hold = k*TS < thold; wake = held and not hold; held = hold
        uf = uh[int(ndel) - 1]*ku; ue[k] = uf; ye[k] = y
        ekf_step(x, P, uf, y, hold, wake, e, q, r, order, cov, W)
        oo = ob; ob = oo + TS*WB*AL*(LMN*y*np.exp(-1j*th) - oo)
        ph = complex(x[2], x[3]) if sless else oo*np.exp(1j*th); wf = x[4] if sless else w/wm
        mg = abs(ph); ths = np.angle(ph) if mg > 1e-6 else 0.; ixy = y*np.exp(-1j*ths)
        # speed loop (output: torque), flux loop, current loop
        f1 = ad*f1 + (1 - ad)*wref[k]; f2 = ad*f2 + (1 - ad)*f1
        er = f2 - wf; T = kpw*er + xw; Ts = sat(T, Tlim)
        if Ts == T or er*T < 0:
            xw += kiw*TS*er
        ep = 1. - mg; v = 1. + kpf*ep + xf; vs = min(max(v, .05*LMN), ixmax*LMN)
        if vs == v:
            xf += kif*TS*ep
        ix = vs/LMN; iy = sat(Ts/(KR*max(mg, .3)), 1.4); ws = wf + AL*iy/max(ix, .05)
        ei = complex(ix, iy) - ixy; ux = kpc*ei + xi + 1j*ws*(SIG*ixy + KR*mg); a = abs(ux)/UC
        if a > 1:
            ux /= a
        else:
            xi += kic*TS*ei
        # stationary frame with the angle advanced by 1.5 ts, compensation of the dead time with the reference currents
        ta = ths + 1.5*TS*WB*ws; un = ux*np.exp(1j*ta); c = 0j
        if comp > 0:
            ir = complex(ix, iy)*np.exp(1j*ta)*ib_/band
            c = comp*DV*2/3*(sat(ir.real, 1.) + sat((ir*RB).real, 1.)*RA + sat((ir*RA).real, 1.)*RB)/ub_
        ua = uc[0]*ub_; ur = uh[0]                                    # voltage of the interval [k, k+1]: computed at k-1
        for n in range(3, 0, -1):
            uh[n] = uh[n-1]; uc[n] = uc[n-1]
        uh[0] = un; uc[0] = un + c
        # record
        tt = np.angle(p) if abs(p) > 1e-9 else 0.; ang = np.degrees(np.angle(np.exp(1j*(ths - tt))))
        out[k, 0] = f2; out[k, 1] = w/wm; out[k, 2] = wf; out[k, 3] = abs(p)/psib; out[k, 4] = mg; out[k, 5] = ang
        out[k, 6] = 1.5*pp*kr*(np.conj(p)*i).imag/Tb; out[k, 7] = Text[k] + B*w/Tb; out[k, 8] = x[5]
        out[k, 9] = abs(i)/np.sqrt(2); out[k, 10] = abs(ur)/UC; out[k, 11] = (pp*w + Rr/Lr*Lm*(np.conj(p)*i).imag/max(abs(p)**2, 1e-9))/WB
        out[k, 12] = tt; out[k, 13] = ix; out[k, 14] = iy
        if stop and k*TS > 1.5 and abs(ang) > 90:
            return out[:k+1], ue[:k+1], ye[:k+1]
        # machine over the control period
        Tx = Text[k]*Tb
        if not bridge:                                                # averaged bridge: mean error of the dead time, sign of the current
            s = sgn(i.real) + sgn((i*RB).real)*RA + sgn((i*RA).real)*RB
            i, p, w, th = plant(i, p, w, th, ua - dv*2/3*s, TS/4, 4, m, Tx)
        else:                                                         # switched legs: centred PWM, dead time at each commutation
            v0 = ua.real/UDC; v1 = (ua*RB).real/UDC; v2 = (ua*RA).real/UDC; cm = .5 - (max(v0, v1, v2) + min(v0, v1, v2))/2
            d[0] = min(max(v0 + cm, 0.), 1.); d[1] = min(max(v1 + cm, 0.), 1.); d[2] = min(max(v2 + cm, 0.), 1.)
            first = 1. if k % 2 == 0 else 0.                          # level of the legs at the start of the half period
            ev[0] = 0.; ev[7] = TS
            for z in range(3):
                tr[z] = d[z]*TS if k % 2 == 0 else (1 - d[z])*TS; ev[1 + 2*z] = tr[z]; ev[2 + 2*z] = min(tr[z] + td, TS)
            es = np.sort(ev)
            for n in range(7):
                h = es[n+1] - es[n]
                if h < 1e-12:
                    continue
                tm = (es[n] + es[n+1])/2
                for z in range(3):
                    iz = i.real if z == 0 else ((i*RB).real if z == 1 else (i*RA).real)
                    lv[z] = first if tm < tr[z] else ((0. if iz > 0 else 1.) if tm < tr[z] + td else 1. - first)
                ns = int(np.ceil(h/2e-5)); i, p, w, th = plant(i, p, w, th, 2/3*UDC*(lv[0] + lv[1]*RA + lv[2]*RB), h/ns, ns, m, Tx)
    return out, ue, ye


FC_I, FC_W, KPSI = 200., 3., 6.                                       # crossover of current and speed loops [Hz], flux gain
KP_I, KI_I = 2*np.pi*FC_I*SIG/WB, 2*np.pi*FC_I*(RST + KR**2*AL*LRN)   # pu of ub per pu of ib
KP_W = 2*np.pi*FC_W*TAUM; KI_W = KP_W*2*np.pi*FC_W/4                  # torque (pu) per pu of speed
GAINS = np.array([KP_I, KI_I, KPSI, KPSI/M['taur'], KP_W, KI_W, 1.4*KR, .8])
COL = dict(ref=0, w=1, wh=2, psi=3, psih=4, ang=5, T=6, TL=7, TLh=8, irms=9, u=10, ws=11, th=12, ix=13, iy=14)


class Run:
    """result of simulate: columns by name (COL), 'err' = estimated minus true speed"""
    def __init__(s, out, u, y):
        s.o, s.u, s.y = out, u, y; s.t = np.arange(len(out))*TS

    def __getitem__(s, c):
        return s.o[:, 2] - s.o[:, 1] if c == 'err' else s.o[:, COL[c]]

    def win(s, a, b):
        return slice(int(round(a/TS)), int(round(b/TS)))

    def mean(s, c, a, b):
        return float(np.mean(s[c][s.win(a, b)]))

    def std(s, c, a, b):
        return float(np.std(s[c][s.win(a, b)]))

    def lost(s, lim=60.):
        """time at which the angle error exceeds lim (orientation lost), 0 if it never does"""
        b = (np.abs(s['ang']) > lim) & (s.t > 1.2); return float(s.t[np.argmax(b)]) if b.any() else 0.

    def peak(s, c, a=1.2, b=1e9):
        k = (s.t >= a) & (s.t < b); j = np.argmax(np.abs(s[c])*k); return float(s[c][j]), float(s.t[j])

    def dat(s, name, cols, step=.02, t0=0., t1=1e9):
        """mean values over step seconds, for the charts"""
        n = int(round(step/TS)); a = int(round(t0/TS)); b = min(len(s.t), int(round(min(t1, 1e6)/TS))); m = (b - a)//n
        f = lambda v: v[a:a + m*n].reshape(m, n).mean(axis=1)
        dat(name, ['t'] + list(cols), [f(s.t) + TS/2] + [f(s[c]) if isinstance(c, str) else f(c) for c in cols.values()])


def simulate(profile, t_end, sensorless=True, comp=1., band=10., td=TD, bridge=False, rs=1., rr=1., lm=1., lf=1., jm=1., q_psi=Q_NEW, order=2, cov=1,
             hold=1., delay=2, seed=1, off=(0., 0.), gain_b=0., ku=1., stop=False):
    """profile(t) -> speed reference, external torque [pu]. comp, band: amplitude and band [A] of the dead-time compensation. rs, rr, lm, lf,
    jm (inertia): parameters of the simulated machine over the nominal ones of the filter. off, gain_b: errors of the current sensors. ku: voltage given to
    the filter over the true one. hold: time with speed and load torque of the filter held at zero. delay: samples of delay of the voltage"""
    t = np.arange(int(round(t_end/TS)))*TS; wr, Tx = profile(t); nz = np.random.default_rng(seed).standard_normal((len(t), 2))
    pl = (M['Rs']*rs, M['Rr']*rr, M['Lm']*lm, M['Ll'], LFI*lf, RFI, M['J']*jm, M['fric'], M['pp'], M['ib'], M['ub'], M['psib'], M['Tb'])
    o = (bool(sensorless), float(comp), float(band), float(td), bool(bridge), int(order), int(cov), float(hold), int(delay), float(off[0]),
         float(off[1]), float(gain_b), float(ku), bool(stop))
    return Run(*sim_loop(np.asarray(wr, float), np.asarray(Tx, float), nz, pl, ENOM, qdiag(q_psi), RMEAS, GAINS, o))


def pmap(f, items):
    with ThreadPoolExecutor(min(os.cpu_count() or 1, 8)) as ex:
        return list(ex.map(f, items))


def ramp(t, t0, v, rate=1.):
    return np.sign(v)*np.minimum(np.maximum(t - t0, 0)*rate, abs(v))


def steady(v, T, t0=2.5):
    """constant speed v (ramp from 1 s, 1 pu/s), then the external torque that gives the load T at that speed, in 1 s from t0"""
    return lambda t: (ramp(t, 1., v), (T - BFR*v)*np.clip(t - t0, 0, 1))


def p_r1(t):
    return ramp(t, 1., 1.), np.where(t >= 2.5, .2, 0.)


def p_r2(t):
    return ramp(t, 1., 1.) - ramp(t, 3.5, .95), np.where(t >= 2.5, .2, 0.) + .6*np.clip(t - 5.5, 0, 1)


def p_r4(t):
    return np.where(t < 1, 0., np.clip(.05 - .05*(t - 2.5), -.05, .05)), np.where(t >= 1.5, .2, 0.)


ERR = dict(comp=.9, rs=1.3, rr=1.3)                                   # errors of R3: hot machine, compensation at 90 %

# ---------------------------------------------------------------------------------------------------------------------
# 4. loops of the field-oriented control: gains of im_analysis_and_design and proposed gains
# ---------------------------------------------------------------------------------------------------------------------
print('\n=== 4. loops ===')
freq = np.logspace(-2, np.log10(.5/TS), 6001); wf = 2*np.pi*freq; zi = TS/(1 - np.exp(-1j*wf*TS)); RI = RST + KR**2*AL*LRN


def margins(L):
    k = np.nonzero((np.abs(L[:-1]) >= 1) & (np.abs(L[1:]) < 1))[0][0]; a = np.abs(L[k:k+2]); x = (a[0] - 1)/(a[0] - a[1]); ph = np.degrees(np.unwrap(np.angle(L)))
    return freq[k] + x*(freq[k+1] - freq[k]), 180 + ph[k] + x*(ph[k+1] - ph[k])


def current_loop(kp, ki):                                             # gains in the unit of control voltage per pu of current
    return (kp + ki*zi)*UC/(RI + 1j*wf*SIG/WB)*np.exp(-1.5j*wf*TS)


loops = dict(im=current_loop(.25, 18.), ip=current_loop(KP_I/UC, KI_I/UC),
             fm=(2 + 20*zi)/(1 + 1j*wf*M['taur']), fp=(KPSI + KPSI/M['taur']*zi)/(1 + 1j*wf*M['taur']))
fb = {k: margins(loops[k])[0] for k in ('im', 'ip')}                  # closed current loop: first order
loops['wm'] = (2.5 + 18*zi)*KR/TAUM/(1j*wf + BFR/TAUM)/(1 + 1j*freq/fb['im'])        # output isy, flux 1 pu
loops['wp'] = (KP_W + KI_W*zi)/TAUM/(1j*wf + BFR/TAUM)/(1 + 1j*freq/fb['ip'])        # output torque
print(f"proposed gains: current kp {KP_I/UC:.3f}, ki {KI_I/UC:.2f} 1/s (control unit), {SIG/WB/RI*1e3:.1f} ms; flux kp {KPSI:.0f}, ki {KPSI/M['taur']:.2f} 1/s; "
      f"speed kp {KP_W:.2f}, ki {KI_W:.1f} 1/s; friction pole {BFR/TAUM:.2f} rad/s; flux after 1 s {.8*LMN*(1 - np.exp(-1/M['taur'])):.2f} pu of {.8*LMN:.2f}")
for k, L in loops.items():
    b, m = margins(L); print(f"  {k}: crossover {b:.3g} Hz, phase margin {m:.1f} deg")
kk = np.unique(np.round(np.linspace(0, len(freq) - 1, 113)).astype(int))
dat('loops', ['f'] + [a + k for k in loops for a in ('m', 'p')],
    [freq[kk]] + [v[kk] for L in loops.values() for v in (20*np.log10(np.abs(L)), np.degrees(np.unwrap(np.angle(L))))])


def encoder_error(T, x):
    """angle error [deg] of the current model with the encoder at steady state, rotor resistance of the machine x times that of the model"""
    q = T/KR*LMN; return np.degrees(np.arctan(q/x) - np.arctan(q))


tq = np.linspace(.01, 1.3, 1000); ee = encoder_error(tq, 1.3)
print(f"observer with the encoder, Rr +30 %: {val('encA', encoder_error(.1, 1.3), 1)} deg at 0.1 pu, {val('encB', ee.min(), 1)} deg at {val('encT', tq[ee.argmin()], 1)} pu (largest), "
      f"{val('encC', encoder_error(TNOM, 1.3), 1)} deg at rated torque")


def p_step(t):                                                        # load step of 0.6 pu at 5 % speed
    return ramp(t, 1., .05), .2*np.clip(t - 1.5, 0, 1) + .6*(t >= 4.)


step = simulate(p_step, 5., sensorless=False); k = step.win(4., 4.5); mn, tmn = step['w'][k].min(), np.argmin(step['w'][k])*TS
print(f"load step 0.6 pu at 5 %: dip {val('dipSim', .05 - mn, 3)} pu after {tmn:.2f} s, minimum speed {val('dipMin', mn, 3)} pu; "
      f"2 dT/(e kp) = {val('dipEq', 1.2/np.e/KP_W, 3)} pu after {val('dipT', 2/(2*np.pi*FC_W), 2)} s")

# ---------------------------------------------------------------------------------------------------------------------
# 5. discretization of the prediction; observability of the linearized model
# ---------------------------------------------------------------------------------------------------------------------
print('\n=== 5. discretization and observability ===')
TH = WB*TS                                                            # rotation per step at 1 pu [rad]


def eig_max(om, kind):
    """largest modulus of the eigenvalues of the electrical model (current, flux) over one step"""
    A = TH*np.array([[-GAMMA, BETA*(AL - 1j*om)], [AL*LMN, -AL + 1j*om]])
    return np.abs(np.linalg.eigvals(expm(A) if kind == 'exact' else np.eye(2) + A + (A@A/2 if kind == 'taylor' else 0))).max()


print(f"rotation at 1 pu {np.degrees(TH):.2f} deg per step; alpha wb ts {AL*TH:.3e}, (wb ts)^2/2 {TH**2/2:.3e}, ratio {TH/2/AL:.1f}")
print(f"equivalent damping zero at {val('euW', np.sqrt(2*AL/TH), 3)} pu; electrical model unstable with Euler above "
      f"{val('euWfull', brentq(lambda o: eig_max(o, 'euler') - 1, .3, 1.2), 2)} pu; largest eigenvalue at 1 pu: Euler {val('euEig', eig_max(1., 'euler'), 6)}, "
      f"Taylor {val('taEig', eig_max(1., 'taylor'), 6)}, exact {val('exEig', eig_max(1., 'exact'), 6)}; Taylor: modulus +{TH**4/8:.1e}, speed {-TH**2/6:.1e}")


def estimate(r, o, a, b):
    """mean errors of an estimator run in open loop on the data of r: angle [deg], speed, flux over the true one, flux, load torque"""
    k = r.win(a, b); e = np.degrees(np.angle(np.exp(1j*(np.arctan2(o[:, 3], o[:, 2]) - r['th'])))); psi = np.hypot(o[:, 2], o[:, 3])
    return dict(e=e, w=o[:, 4], tl=o[:, 5], ang=e[k].mean(), err=(o[k, 4] - r['w'][k]).mean(), ratio=(psi[k]/r['psi'][k]).mean(), psi=psi[k].mean(), TL=o[k, 5].mean())


def open_loop(r, q_psi, order):
    return replay(r.u, r.y, ENOM, qdiag(q_psi), RMEAS, order, 1, int(round(1/TS)))


def bias(v):
    r = simulate(steady(v, TNOM), 8., sensorless=False)
    return [estimate(r, open_loop(r, k, n), 6.5, 8.) for k, n in ((Q_OLD, 1), (Q_NEW, 1), (Q_OLD, 2), (Q_NEW, 2))]


SPEEDS = (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)
B = pmap(bias, SPEEDS)
dat('euler', ['w', 'ao', 'ro', 'eo', 'an', 'rn', 'en', 'at', 'rt', 'et', 'au', 'ru', 'eu'], [SPEEDS] + [[b[j][c] for b in B] for j in range(4) for c in ('ang', 'ratio', 'err')])
for v, b in zip(SPEEDS, B):
    print(f"  {v:.2f} pu: " + ' | '.join(f"{n} {x['ang']:+.2f} deg, flux {x['ratio']:.3f}, speed {x['err']:+.4f}" for n, x in zip(('Euler old Q', 'Euler new Q', 'Taylor old Q', 'Taylor new Q'), b)))
for n, j, i in (('eoA', 0, -1), ('enA', 1, -1), ('eoB', 0, 1)):
    val(n + 'ang', B[i][j]['ang'], 1); val(n + 'err', B[i][j]['err'], 4); val(n + 'flux', B[i][j]['ratio'], 2)


def sync_model(ws, T, n, psi=1.):
    """model linearized around a steady state, in the frame of the stator frequency ws: n = 5 (constant speed) or 6 states, time in pu"""
    iy = T/(KR*psi); ix = psi/LMN; om = ws - AL*iy/ix; A = np.zeros((n, n))
    def put(r, c, a):
        A[r:r+2, c:c+2] = [[a.real, -a.imag], [a.imag, a.real]]
    put(0, 0, complex(-GAMMA, -ws)); put(0, 2, BETA*(AL - 1j*om)); put(2, 0, complex(AL*LMN)); put(2, 2, complex(-AL, om - ws)); A[1, 4] = -BETA*psi; A[3, 4] = psi
    if n == 6:
        A[4] = np.array([0, KR*psi, KR*iy, -KR*ix, 0, -1])/(TAUM*WB)
    return A, om


def sigma_min(ws, T, n):
    A, C = sync_model(ws, T, n)[0], np.eye(n)[:2]
    return np.linalg.svd(np.vstack([C@np.linalg.matrix_power(A, k) for k in range(n)]), compute_uv=False)[-1]


fine = np.concatenate([-np.logspace(np.log10(9), -2, 60), np.logspace(-2, np.log10(9), 60)])
for name, f_ in (('observ', fine), ('observ_sym', np.array([-8.5, -7, -5.5, -4, -2.5, -1.2, -.5, -.15, .15, .5, 1.2, 2.5, 4, 5.5, 7, 8.5]))):
    dat(name, ['f', 'a5', 'b5', 'a6', 'b6'], [f_] + [[sigma_min(f/60, T, n) for f in f_] for n in (5, 6) for T in (0., TNOM)])
for n in (5, 6):
    for T, t in ((0., 'z'), (TNOM, 'n')):
        s = [sigma_min(f/60, T, n) for f in (.6, 3., 9.)]; print(f"  observability, {n} states, torque {T:.2f}: " + ', '.join(f'{x:.1e}' for x in s) + f' at 0.6, 3, 9 Hz; at 0 Hz {sigma_min(0., T, n):.0e}')
        for x, f in zip(s, 'abc'):
            val(f'ob{n}{t}{f}', f'{x:.1e}')
sl = AL*TNOM/KR*LMN
print(f"  slip at rated torque {val('slip', sl, 4)} pu = {val('slipHz', sl*60, 2)} Hz = {val('slipRpm', sl*1200, 1)} rpm; at 1 pu {AL/KR*LMN:.4f} pu")


def time_constant(v, T, q_psi):
    """slowest time constant of the estimation error around a steady state (gain of the stationary filter)"""
    from scipy.linalg import solve_discrete_are
    ws = v + AL*T/KR*LMN; F = expm(sync_model(ws, T, 6)[0]*TH); C = np.eye(6)[:2]; R = RMEAS*np.eye(2)
    P = solve_discrete_are(F.T, C.T, np.diag(qdiag(q_psi)), R); K = P@C.T@np.linalg.inv(C@P@C.T + R)
    return -TS/np.log(np.abs(np.linalg.eigvals((np.eye(6) - K@C)@F)).max())


for v, n in ((1., 'A'), (.05, 'B'), (-.05, 'C'), (-.2, 'D')):
    print(f"  slowest mode of the estimation error at {v:+.2f} pu, rated torque: {val('tcO' + n, time_constant(v, TNOM, Q_OLD), 2)} s with Q = 1e-10, {val('tcN' + n, time_constant(v, TNOM, Q_NEW), 2)} s with 1e-7")

# ---------------------------------------------------------------------------------------------------------------------
# 6. runs R1 to R4
# ---------------------------------------------------------------------------------------------------------------------
print('\n=== 6. runs ===')


def point(r, n, a, b, text=''):
    """mean errors of a run in the window [a, b], stored as values n + ang, err, psi, sd (noise of the angle), I"""
    v = [val(n + 'ang', r.mean('ang', a, b), 2), val(n + 'err', r.mean('err', a, b), 4), val(n + 'psi', r.mean('psi', a, b), 3), val(n + 'sd', r.std('ang', a, b), 2),
         val(n + 'I', r.mean('irms', a, b), 0)]
    print(f"  {text:42s} angle {v[0]} deg (std {v[3]}), speed error {v[1]} pu, flux {v[2]} pu (estimated {r.mean('psih', a, b):.3f}), "
          f"load {r.mean('TL', a, b):.3f} (estimated {r.mean('TLh', a, b):.3f}), {v[4]} A, speed {r.mean('w', a, b):+.4f}")


# R1: control with the encoder, estimators in open loop on the same data
r1 = simulate(p_r1, 3.5, sensorless=False); JN = .5*M['J']*M['wm']/M['Tn']; MU = LMN/(JN*LRN); S00 = (2/3)**2*np.sqrt(3)
val('scA', S00, 3); val('scB', S00*1070/1200, 3); val('gainM', TAUM*WB/JN, 0)
e1 = {'P': open_loop(r1, Q_NEW, 2), 'O': open_loop(r1, Q_OLD, 2), 'E': open_loop(r1, Q_OLD, 1), 'F': open_loop(r1, Q_NEW, 1)}
for n, sc in (('L', 1.), ('M', S00*1070/1200)):
    e1[n] = replay_rev00(r1.u, r1.y, sc, SIG0, RS0, LMN, LRN, AL, MU, JN, TS, WB)
e1 = {n: estimate(r1, o, 3., 3.5) for n, o in e1.items()}
for n, t in (('P', 'proposed (Taylor, Q 1e-7)'), ('O', 'Taylor, Q 1e-10'), ('E', 'Euler, Q 1e-10'), ('F', 'Euler, Q 1e-7'), ('L', 'library rev. 00, true voltage'), ('M', 'library rev. 00, voltage scale of inv_im')):
    x = e1[n]; print(f"R1 {t:42s} angle {val('ra' + n + 'ang', x['ang'], 2)} deg, speed error {val('ra' + n + 'err', x['err'], 4)}, flux {val('ra' + n + 'psi', x['psi'], 3)}, load {val('ra' + n + 'TL', x['TL'], 3)}")
print(f"   true flux {val('raPsi', r1.mean('psi', 3, 3.5), 3)}, true load {val('raTL', r1.mean('TL', 3, 3.5), 3)}; mechanical row of rev. 00: gain {VALUES['gainM']} times")
r1.dat('r1', dict(w='w', wh=e1['P']['w'], ap=e1['P']['e'], ae=e1['E']['e'], al=e1['L']['e'], TL='TL', TLh=e1['P']['tl']), .025, 1.)

# R2: sensorless, nominal parameters. R2b: no compensation of the dead time. Euler prediction in the loop. R3, R3b: errors of parameters
RUNS = pmap(lambda a: simulate(a[0], a[1], **a[2]), [
    (p_r2, 7.5, {}), (p_r2, 7.5, dict(q_psi=Q_OLD)), (p_r2, 7.5, dict(comp=0.)), (p_r2, 7.5, dict(order=1, q_psi=Q_OLD)), (p_r2, 7.5, dict(order=1)),
    (p_r2, 10., ERR), (p_r2, 10., dict(ERR, comp=.8)), (p_r4, 12., {}), (p_r4, 12., ERR), (p_r4, 12., dict(q_psi=Q_OLD)), (p_r4, 12., dict(ERR, q_psi=Q_OLD)),
    (p_r4, 12., dict(td=0., comp=0.)), (p_r4, 12., dict(band=3.))])
r2, r2o, r2b, r2e, r2f, r3, r3b, r4, r4e, r4o, r4oe, r4z, r4s = RUNS
for r, n, t in ((r2, 'rb', 'R2'), (r2o, 'rbO', 'R2, Q 1e-10'), (r2f, 'rbF', 'R2, Euler in the loop, Q 1e-7'), (r3, 'rc', 'R3')):
    print(t); e = 10. if r is r3 else 7.5
    point(r, n + 'A', 3., 3.5, 'rated speed and torque'); point(r, n + 'B', 5., 5.5, '5 % speed, 0.23 pu'); point(r, n + 'C', e - .5, e, '5 % speed, rated torque')
    a, b = r.peak('err', 1.), r.peak('ang'); print(f"  largest speed error {val(n + 'emax', abs(a[0]), 4)} pu at {a[1]:.2f} s, largest angle error {val(n + 'amax', abs(b[0]), 1)} deg at {b[1]:.2f} s")
print('R2b (no compensation)'); point(r2b, 'rbN', 3., 3.5, 'rated speed and torque'); print(f"  lost at {val('rbNlost', r2b.lost(), 1)} s; flux estimated {r2b.mean('psih', 5, 5.5):.2f}, true speed {r2b.mean('w', 5, 5.5):+.3f} (5-5.5 s)")
print('Euler in the loop, Q 1e-10'); point(r2e, 'rbE', 3., 3.5, 'rated speed and torque'); print(f"  lost at {val('rbElost', r2e.lost(), 1)} s")
print('R3b'); point(r3b, 'rd', 3., 3.5, 'rated speed and torque'); point(r3b, 'rdB', 5., 5.5, '5 % speed, 0.23 pu'); print(f"  lost at {val('rdlost', r3b.lost(), 1)} s")
z = pmap(lambda a: simulate(a[0], a[1], **a[2]), [(p_r2, 7.5, dict(cov=2)), (p_r2, 3.5, dict(delay=1)), (p_r2, 3.5, dict(delay=3)), (lambda t: (0*t, 0*t), 20., dict(hold=0.))])
print(f"R2 with the covariance at the second order: angle {z[0].mean('ang', 3, 3.5):+.2f}, {z[0].mean('ang', 5, 5.5):+.2f}, {z[0].mean('ang', 7, 7.5):+.2f} deg in the three windows")
print(f"voltage of the filter one step early or late: angle {val('delA', z[1].mean('ang', 3, 3.5), 1)}, {val('delC', z[2].mean('ang', 3, 3.5), 1)} deg at rated speed and torque")
print(f"magnetization without the hold of speed and load torque: angle {val('holdA', z[3].mean('ang', .95, 1.), 1)} deg after 1 s, {val('holdB', abs(z[3].mean('ang', 19.9, 20.)), 0)} deg after 20 s")
r2.dat('r2', dict(ref='ref', w='w', wh='wh', psi='psi', psih='psih', ang='ang', TL='TL', TLh='TLh', i=r2['irms']/M['I'], u='u'), .025, 1.)
r3.dat('r3', dict(w='w', wh='wh', ang='ang', psi='psi', psih='psih'), .025, 2.5); r3b.dat('r3b', dict(w='w', wh='wh', ang='ang', psi='psi', psih='psih'), .025, 2.5, r3b.lost() + .1)
k = np.nonzero(r4['ws'][r4.win(2.6, 5.)] < 0)[0][0]*TS + 2.6; val('rzero', k, 2)
b = np.abs(r4['ws']*60) < .1; b[:int(2.6/TS)] = False; print(f"R4: stator frequency zero at {k:.2f} s, below 0.1 Hz from {r4.t[np.argmax(b)]:.2f} to {r4.t[len(b) - 1 - np.argmax(b[::-1])]:.2f} s")
for r, n, t in ((r4, 're', 'nominal, Q 1e-7'), (r4e, 'rf', 'errors of R3, Q 1e-7'), (r4o, 'reO', 'nominal, Q 1e-10'), (r4oe, 'rfO', 'errors of R3, Q 1e-10'), (r4z, 'reZ', 'no dead time'), (r4s, 'reS', 'band 3 A')):
    l = r.lost(); a = r.peak('ang', 2.6, l if l else 1e9)
    print(f"  {t:24s} largest angle error {val(n + 'amax', abs(a[0]), 1)} deg at {a[1]:.2f} s; lost: {val(n + 'lost', l, 1)}"); point(r, n + 'S', 5.5, 6., '-5 %, 5.5-6 s'); point(r, n + 'L', 11., 12., '-5 %, 11-12 s')
    if n in ('re', 'rf', 'reO', 'rfO'):
        r.dat({'re': 'r4n', 'rf': 'r4e', 'reO': 'r4no', 'rfO': 'r4eo'}[n], dict(w='w', wh='wh', ang='ang', psi='psi'), .05, 1.5, l + .1 if l else 12.)


def p_rev(T, rate):
    """5 % speed with the external torque T (ramp from 2 s to 3 s), reversal to -5 % from 4 s at the given rate [pu/s]"""
    return lambda t: (ramp(t, 1., .05) - ramp(t, 4., .1, rate), T*np.clip(t - 2, 0, 1))


def p_stop(T):
    """5 % speed with the external torque T, standstill from 5 s on"""
    return lambda t: (ramp(t, 1., .05) - ramp(t, 4., .05, .05), T*np.clip(t - 2, 0, 1))


print('reversals from 5 % to -5 % and stop under load, errors of R3, Q 1e-7')
L = [(p_rev(T, x), T, x, f"rev{'AB'[i]}{'abc'[j]}") for i, x in enumerate((.05, .2)) for j, T in enumerate((.2, .5, .8))] + [(p_stop(T), T, 0., f"stop{'abc'[j]}") for j, T in enumerate((.2, .5, .8))]
for (p, T, x, n), r in zip(L, pmap(lambda a: simulate(a[0], 14., **ERR), L)):
    l = r.lost(); print(f"  {'reversal at ' + str(x) + ' pu/s' if x else 'stop':22s} external torque {T}: largest angle error {val(n + 'amax', abs(r.peak('ang', 3.5, l if l else 1e9)[0]), 0)} deg, lost: {val(n + 'lost', l, 1)}")

# ---------------------------------------------------------------------------------------------------------------------
# 7. tuning of Q of the flux, map of the dead-time compensation, sensitivity, switched bridge
# ---------------------------------------------------------------------------------------------------------------------
print('\n=== 7. tuning, limits, sensitivity ===')


def failed(r, v):
    """orientation lost, or speed away from the reference in the last second"""
    return r.lost() > 0 or abs(r.mean('w', r.t[-1] - 1, r.t[-1]) - v) > .02


def cell(r, v):
    """angle error and true flux at steady state, or the time at which the machine is lost"""
    l = r.lost(); e = r.t[-1]
    return f"persa a \\SI{{{l:.1f}}}{{s}}" if l else ('persa' if failed(r, v) else f"\\num{{{val('tmp', r.mean('ang', e - 1, e), 1)}}} / \\num{{{r.mean('psi', e - 1, e):.2f}}}")


Q_LIST = (1e-10, 1e-9, 1e-8, 1e-7, 1e-6); T_LIGHT = .2 + .05*BFR
CASES = [(.05, T_LIGHT, .9), (.05, TNOM, .9), (-.05, TNOM, .95), (-.05, TNOM, .9), (-.2, TNOM, .9)]
R = pmap(lambda a: simulate(steady(a[0][0], a[0][1]), 12., comp=a[0][2], q_psi=a[1], stop=True), [(c, q) for q in Q_LIST for c in CASES])
N = pmap(lambda q: simulate(p_r2, 3.5, q_psi=q).std('ang', 3., 3.5), Q_LIST); lines = []
for j, q in enumerate(Q_LIST):
    c = [cell(R[j*len(CASES) + n], CASES[n][0]) for n in range(len(CASES))]; lines.append(f"\\num{{e{int(np.log10(q)*1.0001)}}} & \\num{{{N[j]:.3f}}} & " + ' & '.join(c) + ' \\\\')
    print('  ' + lines[-1])
rows('table_tuning', lines)

V_MAP = (-.3, -.2, -.1, -.05, -.03, .03, .05, .1, .2, .3); C_MAP = np.round(np.arange(.7, 1.301, .05), 2)
for q, n in ((Q_OLD, 'o'), (Q_NEW, 'n')):
    items = [(v, c) for v in V_MAP for c in C_MAP]; F = pmap(lambda a: failed(simulate(steady(a[0], TNOM), 12., comp=a[1], q_psi=q, stop=True), a[0]), items)
    with open(os.path.join(FIG, f'map_{n}.dat'), 'w') as f:
        f.write('w c s\n' + ''.join(f"{V_MAP.index(v) + 1} {100*c:.0f} {'x' if b else 'o'}\n" for (v, c), b in zip(items, F)))
    for i, v in enumerate(V_MAP):
        ok = [f"{100*c:.0f}" for c, b in zip(C_MAP, F[i*len(C_MAP):]) if not b]; print(f"  Q {q:.0e}, {v:+.2f} pu: holds with the compensation at " + ', '.join(ok))

ERRORS = [('nominale', {}), ('compensazione all\'\\SI{85}{\\percent}', dict(comp=.85)), ('compensazione al \\SI{90}{\\percent}', dict(comp=.9)),
          ('compensazione al \\SI{110}{\\percent}', dict(comp=1.1)), ('compensazione al \\SI{115}{\\percent}', dict(comp=1.15)), ('banda della compensazione \\SI{30}{A}', dict(band=30.)),
          ('$u_{dc}$ misurata $+\\SI{2}{\\percent}$', dict(ku=1.02)), ('$R_s$ $+\\SI{30}{\\percent}$', dict(rs=1.3)), ('$R_s$ $-\\SI{30}{\\percent}$', dict(rs=.7)),
          ('$R_r$ $+\\SI{30}{\\percent}$', dict(rr=1.3)), ('$R_r$ $-\\SI{30}{\\percent}$', dict(rr=.7)), ('$L_m$ $+\\SI{10}{\\percent}$', dict(lm=1.1)), ('$L_m$ $-\\SI{10}{\\percent}$', dict(lm=.9)),
          ('offset di \\SI{2}{A} nella fase $a$', dict(off=(2., 0.)))]
POINTS = [(.05, T_LIGHT), (.05, TNOM), (-.05, TNOM)]; lines = []
R = pmap(lambda a: simulate(steady(*a[1]), 12., stop=True, **a[0][1]), [(e, p) for e in ERRORS for p in POINTS])
for i, (n, kw) in enumerate(ERRORS):
    c = []
    for j, (v, T) in enumerate(POINTS):
        r = R[i*3 + j]
        c.append(f"\\multicolumn{{3}}{{c}}{{persa a \\SI{{{r.lost():.1f}}}{{s}}}}" if r.lost() else f"\\num{{{val('tmp', r.mean('err', 11, 12), 4)}}} & \\num{{{val('tmp', r.mean('ang', 11, 12), 1)}}} & \\num{{{r.mean('psi', 11, 12):.2f}}}")
    lines.append(n + ' & ' + ' & '.join(c) + ' \\\\'); print('  ' + lines[-1])
rows('table_sensitivity', lines)

print('true inertia 0.5, 2 and 4 times that of the filter: largest angle error after the start')
L = [(p, e, j) for p in (p_r2, p_r4) for e in ({}, ERR) for j in (.5, 2., 4.)]; R = pmap(lambda a: simulate(a[0], 7.5 if a[0] is p_r2 else 12., jm=a[2], **a[1]), L)
for i, n in enumerate(('jaA', 'jaB', 'jaC', 'jaD')):                   # R2 and R2 with the errors of R3, R4 and R4 with the errors of R3
    a = [abs(r.peak('ang', 1.6 if i < 2 else 2.6)[0]) for r in R[3*i:3*i + 3]]
    print(f"  {('R2', 'R2, errors of R3', 'R4', 'R4, errors of R3')[i]:18s} " + ' '.join(f'{x:.1f}' for x in a) + f" deg; largest {val(n + 'amax', max(a), 0)}, lost {val(n + 'lost', max(r.lost() for r in R[3*i:3*i + 3]), 1)}")

print('\n=== switched bridge, dead time at each commutation ===')
S = [('velocità nominale, coppia nominale', p_r2, 3.5, {}, (3., 3.5)), ('\\SI{5}{\\percent}, coppia nominale', steady(.05, TNOM), 7., {}, (6., 7.)), ('\\SI{5}{\\percent}, coppia nominale, compensazione al \\SI{90}{\\percent}', steady(.05, TNOM), 7., dict(comp=.9), (6., 7.)),
     ('$-\\SI{5}{\\percent}$, coppia nominale', steady(-.05, TNOM), 7., {}, (6., 7.)), ('$-\\SI{5}{\\percent}$, coppia nominale, compensazione al \\SI{90}{\\percent}', steady(-.05, TNOM), 7., dict(comp=.9), (6., 7.)),
     ('R4 a fine prova, errori di R3', p_r4, 7., ERR, (6., 7.))]
R = pmap(lambda a: simulate(a[0][1], a[0][2], bridge=a[1], **a[0][3]), [(s, b) for s in S for b in (False, True)]); lines = []
for i, s in enumerate(S):
    lines.append(s[0] + ' & ' + ' & '.join(f"\\num{{{val('tmp', r.mean('err', *s[4]), 4)}}} & \\num{{{val('tmp', r.mean('ang', *s[4]), 1)}}} & \\num{{{r.mean('psi', *s[4]):.2f}}}" for r in R[2*i:2*i+2]) + ' \\\\')
    print('  ' + lines[-1], ' peak angle', [round(r.peak('ang')[0], 1) for r in R[2*i:2*i+2]])
rows('table_switched', lines)

with open(os.path.join(FIG, 'values.tex'), 'w') as f:
    f.write('% written by im_foc_ekf_analysis.py\n' + ''.join(f'\\setval{{{k}}}{{{v}}}\n' for k, v in VALUES.items() if k != 'tmp'))
print(f'\nvalues, tables and data written in figures/ ({time.time() - T_START:.0f} s)')
