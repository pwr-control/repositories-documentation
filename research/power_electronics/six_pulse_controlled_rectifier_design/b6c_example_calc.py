"""Worked example of b6c_sizing_formulas.tex -- six-pulse thyristor bridge with arm fuses, RC snubbers
and DC LC filter. Step numbers S1-S14 and section numbers refer to the document.
Representative thyristor data, not a specific part.
Run:  python b6c_example_calc.py          (example)
      python b6c_example_calc.py table    (also the snubber design table and the pgfplots coordinates)"""
import sys
import numpy as np
pi = np.pi

# ---------------- specification ----------------
Vd, Id, Idmin = 440.0, 1000.0, 100.0        # V, A, A
kol, tol = 1.5, 60.0                         # overload factor, s
V1, dVm, dVp, f = 400.0, 0.10, 0.10, 50.0    # grid V, -tol, +tol, Hz
uk, ur = 0.06, 0.01                          # transformer p.u.
i0 = 0.015                                   # transformer magnetizing current, p.u. (assumed)
amin = np.deg2rad(10.0)
rpp = 0.03                                   # pk-pk ripple, p.u. of Vd
# representative thyristor
VT0, rT = 0.85, 0.35e-3
RthJC, RthCH, Ths, Ta = 0.030, 0.010, 70.0, 40.0
Tjmax, dTm = 125.0, 15.0                     # maximum junction temperature, design margin (C)
ITSM = 15e3
VRRM = 1600.0                                # voltage class chosen in S5
Qrr_ref, didt_ref = 1.0e-3, 10e6             # recovered charge at Tj,max and the di/dt it is given at
S_soft = 0.3                                 # softness factor tb/ta
dvdt_cr, didt_cr = 500e6, 150e6              # V/s, A/s
w, w6, w12 = 2*pi*f, 12*pi*f, 24*pi*f


# ---------------- RC snubber: normalised snap-off transient (Sec. 5) ----------------
def snap_off(zeta, chi, tmax=20.0, n=4001):
    """Series V_com - 2Lk - Rs - Cs with i(0) = I_RM, v_C(0) = 0 (ideal snap-off).
    x = i*Z0/V_com, tau = w0*t:  x'' + 2 zeta x' + x = 0,  x(0) = chi,  x'(0) = 1 - 2 zeta chi,
    v_T/V_com = 1 - x'.  Returns (V_RM/V_com, max d(v_T/V_com)/dtau)."""
    if abs(zeta - 1.0) < 1e-6:
        zeta += 1e-6
    s = np.roots([1.0, 2*zeta, 1.0]).astype(complex)
    x0, dx0 = chi, 1.0 - 2*zeta*chi
    c2 = (dx0 - s[0]*x0)/(s[1] - s[0])
    c1 = x0 - c2
    tau = np.linspace(0.0, tmax, n)
    e1, e2 = np.exp(s[0]*tau), np.exp(s[1]*tau)
    dx = (c1*s[0]*e1 + c2*s[1]*e2).real
    ddx = (c1*s[0]**2*e1 + c2*s[1]**2*e2).real
    return 1.0 - dx.min(), (-ddx).max()


def zeta_opt(chi, zmax=2.0):
    """Damping that minimises V_RM/V_com for a given chi (coarse grid, then refined)."""
    zc = np.arange(0.20, zmax + 1e-9, 0.05)
    k = int(np.argmin([snap_off(z, chi)[0] for z in zc]))
    zf = np.arange(max(0.20, zc[k] - 0.05), min(zmax, zc[k] + 0.05) + 1e-9, 0.005)
    F = [snap_off(z, chi)[0] for z in zf]
    k = int(np.argmin(F))
    return zf[k], F[k]


def chi_max(rho):
    """Largest chi whose optimally damped peak F_min(chi) does not exceed rho (F_min grows with chi)."""
    lo, hi = 0.0, 5.0
    if zeta_opt(lo)[1] > rho:
        return 0.0
    for _ in range(30):
        mid = 0.5*(lo + hi)
        lo, hi = (mid, hi) if zeta_opt(mid)[1] <= rho else (lo, mid)
    return lo


E12 = (1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2)


def e12_up(x):
    """Smallest E12 value >= x."""
    dec = 10.0**np.floor(np.log10(x))
    return min(m*dec for m in E12 + (10.0,) if m*dec >= x*(1 - 1e-9))


def e12_near(x):
    dec = 10.0**np.floor(np.log10(x))
    return min((m*dec for m in E12 + (10.0,)), key=lambda v: abs(np.log(v/x)))


def recovery(Vcom, Lk):
    didt = Vcom/(2*Lk)
    Qrr = Qrr_ref*np.sqrt(didt/didt_ref)
    IRM = np.sqrt(2*Qrr*didt/(1 + S_soft))
    return didt, Qrr, IRM, Qrr*Vcom/(1 + S_soft)


# ---------------- S2-S3: Vdo iteration (Sec. 2) ----------------
Vdo = Vd/np.cos(amin)
for it in range(50):
    V2 = Vdo*pi/(3*np.sqrt(2))
    I2 = np.sqrt(2/3)*Id
    ST = np.sqrt(3)*V2*I2
    Xk, Rk = uk*V2**2/ST, ur*V2**2/ST
    Lk = Xk/w
    Dx, Dr, Dt = 3/pi*Xk*Id, 2*Rk*Id, 2*(VT0 + rT*Id)
    Vdo_new = (Vd + Dx + Dr + Dt)/np.cos(amin)/(1 - dVm)
    if abs(Vdo_new - Vdo) < 1e-3:
        break
    Vdo = Vdo_new
print(f"S2-S3: {it+1} iterations  Vdo={Vdo:.1f} V  V2={V2:.1f} V  n={V1/V2:.3f}  I2={I2:.0f} A  ST={ST/1e3:.0f} kVA")
print(f"       Xk={Xk*1e3:.2f} mOhm  Lk={Lk*1e6:.1f} uH  Rk={Rk*1e3:.2f} mOhm  Dx={Dx:.1f} V  Dr={Dr:.1f} V  Dt={Dt:.2f} V")

# ---------------- S4: operating points (Sec. 3) ----------------
def op_point(g, Idc):
    """Firing angle, overlap, displacement factor, reactive power and output harmonics at the grid voltage
    g*V1 and the DC current Idc (drops at that current)."""
    Vdog, V2g = Vdo*g, V2*g
    a = np.arccos((Vd + 3/pi*Xk*Idc + 2*Rk*Idc + 2*(VT0 + rT*Idc))/Vdog)
    mu = np.arccos(np.cos(a) - np.sqrt(2)*Xk*Idc/V2g) - a
    cosphi = (np.cos(a) + np.cos(a+mu))/2
    Q = Vd*Idc*np.tan(np.arccos(cosphi))
    A6 = 2*Vdog*np.sqrt(1 + 35*np.sin(a)**2)/35
    A12 = 2*Vdog*np.sqrt(1 + 143*np.sin(a)**2)/143
    didt = np.sqrt(2)*V2g*np.sin(a)/(2*Lk)
    return dict(V2=V2g, Vdo=Vdog, a=a, mu=mu, cosphi=cosphi, Q=Q, A6=A6, A12=A12, didt=didt, Id=Idc)


ops = []                                     # the three grid voltages at rated current
for g, lab in [(1-dVm, 'min'), (1.0, 'nom'), (1+dVp, 'max')]:
    o = op_point(g, Id)
    ops.append((lab, o['V2'], o['a'], o['mu']))
    print(f"S4 grid {lab}, Id={Id:.0f} A: alpha={np.rad2deg(o['a']):.1f} deg  mu={np.rad2deg(o['mu']):.1f} deg  cosphi1={o['cosphi']:.3f}"
          f"  Q1={o['Q']/1e3:.0f} kvar  A6={o['A6']:.1f} V  A12={o['A12']:.1f} V  di/dt_on={o['didt']/1e6:.1f} A/us")
    if lab == 'max':
        opfl = o                             # full load at the highest grid voltage
# largest firing angle in steady state: highest grid voltage, lightest load (eq. alpha); the filter is sized here
opll = op_point(1+dVp, Idmin)
amax, mumax, Vdomax, A6max, A12max = opll['a'], opll['mu'], opll['Vdo'], opll['A6'], opll['A12']
print(f"S4 grid max, Id={Idmin:.0f} A: alpha_max={np.rad2deg(amax):.1f} deg  mu={np.rad2deg(mumax):.1f} deg  cosphi1={opll['cosphi']:.3f}"
      f"  Q1={opll['Q']/1e3:.0f} kvar  A6={A6max:.1f} V  A12={A12max:.1f} V  di/dt_on={opll['didt']/1e6:.1f} A/us")

# ---------------- S5-S6: thyristor (Sec. 4) ----------------
Vpk = np.sqrt(2)*V2*(1+dVp)
ITav, ITrms = Id/3, Id/np.sqrt(3)
PT = VT0*ITav + rT*ITrms**2
Pol = VT0*kol*ITav + rT*(kol*ITrms)**2
print(f"S5: Vpk_max={Vpk:.0f} V  VRRM >= {2*Vpk:.0f} (kv=2) ... {2.5*Vpk:.0f} V (kv=2.5)  -> class {VRRM:.0f} V (kv={VRRM/Vpk:.2f})")
print(f"S6: ITav={ITav:.0f} A  ITrms={ITrms:.0f} A  PT={PT:.0f} W  overload {kol*ITav:.0f}/{kol*ITrms:.0f} A  Pol={Pol:.0f} W")
print(f"    Tj={Ths + PT*(RthJC+RthCH):.1f} C  Tj_ol={Ths + Pol*(RthJC+RthCH):.1f} C (Ths const)  RthHA <= {(Tjmax-dTm-Ta)/PT - RthJC - RthCH:.3f} K/W")

# ---------------- S7: dynamic data (Sec. 4) ----------------
print(f"S7: Qrr={Qrr_ref*1e6:.0f} uC at {didt_ref/1e6:.0f} A/us, S={S_soft}, (dv/dt)cr={dvdt_cr/1e6:.0f} V/us, (di/dt)cr={didt_cr/1e6:.0f} A/us")

# ---------------- S8: RC snubber (Sec. 5) ----------------
k_rep, k_dv = 0.55, 2.0


def snubber_design(VRRM_, Vcom):
    didt, Qrr, IRM, EL = recovery(Vcom, Lk)
    rho = k_rep*VRRM_/Vcom
    cm = chi_max(rho)
    Cmin = 2*Lk*(IRM/(cm*Vcom))**2
    Cs = e12_up(Cmin)
    Z0 = np.sqrt(2*Lk/Cs)
    chi = IRM*Z0/Vcom
    zo, _ = zeta_opt(chi)
    Rs = e12_near(2*zo*Z0)
    zeta = Rs/(2*Z0)
    F, _ = snap_off(zeta, chi)
    return dict(didt=didt, Qrr=Qrr, IRM=IRM, EL=EL, rho=rho, chimax=cm, Cmin=Cmin, Cs=Cs, Z0=Z0, chi=chi,
                zopt=zo, Rs=Rs, zeta=zeta, F=F, VRM=F*Vcom)


def snubber_loss(Cs, V2pk, a, mu, EL):
    """P_Rs: turn-on discharge, turn-off step, three commutations of the other arms (two half-steps each),
    plus the recovery energy. Each step dV through Rs dissipates Cs*dV^2/2."""
    return f*(7/8*Cs*V2pk**2*(np.sin(a)**2 + np.sin(a+mu)**2) + EL)


Vcom = Vpk                                      # alpha + mu = 90 deg (soft start, current limit)
sd = snubber_design(VRRM, Vcom)
Cs, Rs, Z0, zeta = sd['Cs'], sd['Rs'], sd['Z0'], sd['zeta']
w0 = 1/np.sqrt(2*Lk*Cs)
dVC = k_rep*VRRM - Vcom
print(f"S8: design point alpha+mu=90 deg: Vcom={Vcom:.0f} V  (di/dt)off={sd['didt']/1e6:.2f} A/us  Qrr={sd['Qrr']*1e6:.0f} uC"
      f"  IRM={sd['IRM']:.0f} A  EL={sd['EL']:.2f} J")
print(f"    VRM,adm={k_rep*VRRM:.0f} V  rho={sd['rho']:.3f}  chi_max={sd['chimax']:.2f}  Cs >= {sd['Cmin']*1e6:.2f} uF"
      f"  (energy bound 2Lk(IRM/dVC)^2 = {2*Lk*(sd['IRM']/dVC)**2*1e6:.1f} uF with dVC={dVC:.0f} V)")
print(f"    Cs={Cs*1e6:.2f} uF  Z0={Z0:.2f} Ohm  f0={w0/2/pi/1e3:.1f} kHz  chi={sd['chi']:.2f}  zeta_opt={sd['zopt']:.2f}"
      f"  Rs={Rs:.1f} Ohm  zeta={zeta:.2f}  VRM={sd['VRM']:.0f} V ({sd['VRM']/VRRM:.2f} VRRM)  Rs*IRM={Rs*sd['IRM']:.0f} V")
_, g0 = snap_off(zeta, 0.0)
print(f"    dv/dt (forward step Vpk, chi=0) = {g0*w0*Vpk/1e6:.0f} V/us  (Rs*Vpk/2Lk = {Rs*Vpk/(2*Lk)/1e6:.0f} V/us)"
      f"  limit (dv/dt)cr/k_dv = {dvdt_cr/k_dv/1e6:.0f} V/us  -> Rs <= {2*Lk*dvdt_cr/(k_dv*Vpk):.0f} Ohm")
print(f"    turn-on discharge Idis={Vpk/Rs:.0f} A  Edis={0.5*Cs*Vpk**2:.2f} J")
for lab, V2g, a, mu in ops:
    Vc = np.sqrt(2)*V2g*np.sin(a+mu)
    didt, Qrr, IRM, EL = recovery(Vc, Lk)
    F, _ = snap_off(zeta, IRM*Z0/Vc)
    P = snubber_loss(Cs, np.sqrt(2)*V2g, a, mu, EL)
    print(f"    grid {lab}: alpha+mu={np.rad2deg(a+mu):.1f} deg  Vcom={Vc:.0f} V  IRM={IRM:.0f} A  chi={IRM*Z0/Vc:.2f}"
          f"  VRM={F*Vc:.0f} V  EL={EL:.2f} J  P_Rs={P:.0f} W")
# largest firing angle (highest grid voltage, lightest load): Q_rr of the rated current is kept, hence conservative
Vc = Vpk*np.sin(amax+mumax)
didt, Qrr, IRM, EL = recovery(Vc, Lk)
F, _ = snap_off(zeta, IRM*Z0/Vc)
print(f"    grid max, Id={Idmin:.0f} A: alpha+mu={np.rad2deg(amax+mumax):.1f} deg  Vcom={Vc:.0f} V  IRM={IRM:.0f} A"
      f"  chi={IRM*Z0/Vc:.2f}  VRM={F*Vc:.0f} V  EL={EL:.2f} J  P_Rs={snubber_loss(Cs, Vpk, amax, mumax, EL):.0f} W")


def loss_ss(Cs_):
    """Largest steady-state P_Rs: full load and lightest load at the highest grid voltage."""
    return max(snubber_loss(Cs_, Vpk, o['a'], o['mu'], recovery(Vpk*np.sin(o['a']+o['mu']), Lk)[3]) for o in (opfl, opll))


P90 = snubber_loss(Cs, Vpk, pi/2, 0.0, sd['EL'])
Pmax = loss_ss(Cs)
print(f"    P_Rs at alpha=90 deg: {P90:.0f} W ; steady state (worst S4 point): {Pmax:.0f} W -> I_Cs,rms={np.sqrt(Pmax/Rs):.2f} A"
      f" ({np.sqrt(P90/Rs):.2f} A at 90 deg)  pulse energy {max(0.5*Cs*Vpk**2, sd['EL'] + 0.5*Cs*Vcom**2):.2f} J"
      f"  Ipk={max(sd['IRM'], Vpk/Rs):.0f} A  six snubbers {6*Pmax:.0f} W")
for V_, lab in [(1600.0, 'class 1600 V'), (1800.0, 'class 1800 V')]:
    d = snubber_design(V_, Vcom)
    print(f"    trade-off {lab}: VRM,adm={k_rep*V_:.0f} V  Cs={d['Cs']*1e6:.2f} uF  Rs={d['Rs']:.1f} Ohm  VRM={d['VRM']:.0f} V"
          f"  P_Rs(steady)={loss_ss(d['Cs']):.0f} W  P_Rs(90)={snubber_loss(d['Cs'], Vpk, pi/2, 0.0, d['EL']):.0f} W")
# bridge level: magnetizing energy at primary switch-off, upper bound (all energy into the capacitors,
# worst distribution among the phases): Vmax^2 = Vpk^2 + 4 Wm/CY
Wm = i0*ST/(2*w)
CY_arm = 2*Cs
Vmax_arm = np.sqrt(Vpk**2 + 4*Wm/CY_arm)
Vmax_ac = 0.75*VRRM
CY_req = 4*Wm/(Vmax_ac**2 - Vpk**2)
print(f"    bridge level: Wm={Wm:.1f} J  arm snubbers alone (CY=2Cs={CY_arm*1e6:.1f} uF) -> {Vmax_arm:.0f} V ;"
      f" CY >= {CY_req*1e6:.0f} uF per phase for {Vmax_ac:.0f} V (Q_C={V2**2*w*CY_req/1e3:.1f} kvar) or MOV >= {Wm:.0f} J")

# ---------------- S9: fault currents (Sec. 6) ----------------
V2max = V2*(1+dVp)
Zk = np.hypot(Rk, Xk)
Ik3, Ik2 = V2max/(np.sqrt(3)*Zk), V2max/(2*Zk)
kappa = 1.02 + 0.98*np.exp(-3*Rk/Xk)
ip2, ip3 = kappa*np.sqrt(2)*Ik2, kappa*np.sqrt(2)*Ik3
print(f"S9: Zk={Zk*1e3:.2f} mOhm  X/R={Xk/Rk:.1f}  Ik3''={Ik3/1e3:.1f} kA  Ik2''={Ik2/1e3:.1f} kA  kappa={kappa:.2f}"
      f"  ip={ip2/1e3:.1f} kA (two-phase), {ip3/1e3:.1f} kA (three-phase)")

# ---------------- S10-S11: fuse (Sec. 6) ----------------
I2tT = ITSM**2*0.01/2
print(f"S10: IFn >= {1.3*ITrms:.0f} A  UFn >= {V2max:.0f} V  Icn >= {Ik3/1e3:.0f} kA")
print(f"S11: I2t_T={I2tT:.3e} A2s -> fuse I2t_tot(U2={V2max:.0f} V, {Ik2/1e3:.1f} kA) <= {0.8*I2tT:.3e} A2s ; t_m({kol*ITrms:.0f} A) >= {3*tol/60:.0f}-{5*tol/60:.0f} min")

# ---------------- S12: filter (Sec. 7) ----------------
dv = rpp*Vd/2
LC = (A6max/dv + 1)/w6**2
kcc = 3/pi - np.sqrt(3)/2                       # trough of the inductor current below its mean, stiff output voltage
Lmin = kcc*Vpk*np.sin(amax)/(w*Idmin)           # exact for tan(alpha) >= 2 kcc, i.e. alpha >= 10.1 deg (eq. Lmin)
Lmin6 = A6max/(w6*Idmin)                        # sixth harmonic alone: exact only for alpha -> 0
print(f"S12: alpha_max={np.rad2deg(amax):.1f} deg  Vdo={Vdomax:.1f} V  A6={A6max:.1f} V  A12={A12max:.1f} V  target amp={dv:.1f} V"
      f"  LC >= {LC:.3e} s2 (f0 <= {1/(2*pi*np.sqrt(LC)):.1f} Hz)")
print(f"     Lmin={Lmin*1e3:.3f} mH (0.0931 Vdo sin(alpha)/(w Idmin); valid above {np.rad2deg(np.arctan(2*kcc)):.1f} deg)"
      f"  sixth harmonic alone {Lmin6*1e3:.3f} mH  alpha=0: Rmax/(105 w)={Vd/Idmin/(105*w)*1e3:.3f} mH")
L, C = 1.5e-3, 3.9e-3
R = Vd/Id
H = lambda wx, R: 1/abs(1 - wx**2*L*C + 1j*wx*L/R)
f0 = 1/(2*pi*np.sqrt(L*C))
R0 = np.sqrt(L/C)
print(f"     L={L*1e3} mH ({L/Lmin:.2f} Lmin)  C={C*1e3} mF  LC={L*C:.3e} s2  f0={f0:.1f} Hz  R0={R0:.3f} Ohm")
for lab, o, Rx in (('minimum load', opll, Vd/Idmin), ('full load', opfl, R)):
    print(f"     sixth harmonic, {lab}: |H(6f)|={H(w6,Rx):.4f} -> ripple pp={2*o['A6']*H(w6,Rx):.1f} V"
          f" ({2*o['A6']*H(w6,Rx)/Vd*100:.2f} %)  12th amplitude={o['A12']*H(w12,Rx):.2f} V")
zeta_f = lambda R: 0.5/R*np.sqrt(L/C)
print(f"     zeta full={zeta_f(R):.3f}  zeta 10%={zeta_f(10*R):.3f}  |H(f)|={H(w,R):.2f} ({H(w,10*R):.2f} @10%)  |H(2f)|={H(2*w,R):.2f} ({H(2*w,10*R):.2f} @10%)")


def damped(wx, Rd, Cd, R=np.inf):
    """|H| = |v_C/v_d| and |Z_out| (output impedance seen by the load, source shorted) with the
    R_d-C_d branch across C (Sec. 7, eq. Rd)."""
    s = 1j*wx
    Y = s*C + 1/(Rd + 1/(s*Cd)) + (0.0 if np.isinf(R) else 1/R)
    return abs(1/(1 + s*L*Y)), abs(1/(Y + 1/(s*L)))


wg = 2*pi*np.linspace(5.0, 400.0, 40001)
for nd in (3, 4, 5):
    Cd = nd*C
    RdH = R0*np.sqrt((nd+1)*(nd+2)/(2*nd**2))                    # minimum peak of |H|, = 1 + 2/nd
    RdE = R0*np.sqrt((2+nd)*(4+3*nd)/(2*nd**2*(4+nd)))           # minimum peak of |Z_out| (Erickson)
    HH = max(damped(x, RdH, Cd)[0] for x in wg)
    HE, ZE = (max(v) for v in zip(*(damped(x, RdE, Cd) for x in wg)))
    print(f"     damping nd=Cd/C={nd} (Cd={Cd*1e3:.1f} mF): Rd={RdH*1e3:.0f} mOhm -> |H|max={HH:.3f} (1+2/nd={1+2/nd:.3f});"
          f"  Erickson Rd={RdE*1e3:.0f} mOhm -> |Zout|max={ZE*1e3:.0f} mOhm (R0 sqrt(2(2+nd))/nd={R0*np.sqrt(2*(2+nd))/nd*1e3:.0f}),"
          f" |H|max={HE:.2f}")
nd = 4
Cd, Rd = nd*C, R0*np.sqrt((nd+1)*(nd+2)/(2*nd**2))


def ripple(a, Vdog, Rload, damping, N=3600):
    """Fourier synthesis over one sixth of the period (ideal commutation): the bridge voltage harmonics of order 6k
    through the filter. Returns the peak-to-peak output ripple, the trough and the crest of the inductor current
    about its mean, and the RMS currents of C and of the damping branch."""
    th = (np.arange(N) + 0.5)*(pi/3)/N
    X = np.fft.rfft(Vdog*pi/3*np.cos(th + a - pi/6))/N
    k = np.arange(len(X))
    s = 1j*6*k*w
    s[0] = 1.0                                                      # DC term removed below
    Yd = 1/(Rd + 1/(s*Cd)) if damping else 0.0
    Y = s*C + Yd + 1/Rload
    Hk = 1/(1 + s*L*Y)
    Hk[0] = 0.0
    vC, iL = (np.fft.irfft(X*Hk*g, N)*N for g in (1.0, Y))
    rms = lambda Z: np.sqrt(2*np.sum(np.abs(X*Hk*Z)**2))
    return vC.max() - vC.min(), -iL.min(), iL.max(), rms(s*C), rms(Yd*np.ones(len(X)))


for dmp in (False, True):
    for lab, o, Rx, Ix in (('minimum load', opll, Vd/Idmin, Idmin), ('full load', opfl, R, Id)):
        pp, tr, cr, ICr, ICdr = ripple(o['a'], o['Vdo'], Rx, dmp)
        print(f"     waveform, {lab}, {'with' if dmp else 'no'} damping branch: ripple pp={pp:.2f} V ({pp/Vd*100:.2f} %)"
              f"  inductor trough -{tr:.1f} A / crest +{cr:.1f} A about {Ix:.0f} A  I_C,rms={ICr:.1f} A"
              + (f"  I_Cd,rms={ICdr:.1f} A  P_Rd={Rd*ICdr**2:.0f} W" if dmp else ""))

# ---------------- S13: ratings (Sec. 7) ----------------
ILamp = A6max/abs(w6*L - 1/(w6*C))
print(f"S13: dIL={ILamp:.1f} A (sixth harmonic at alpha_max)  ICrms~{ILamp/np.sqrt(2):.1f} A  VC >= {1.1*Vdomax:.0f} V"
      f"  hard start Ihat={Vdomax*np.sqrt(C/L)+Id:.0f} A ({Vdomax*np.sqrt(C/L):.0f} + {Id:.0f})")


def load_rejection(I0, Rd_=None, dt=2e-6, tend=30e-3):
    """Load current I0 removed at t = 0, constant bridge voltage Vd, no reverse inductor current: peak of v_C - Vd.
    Rd_ = None: no damping branch; otherwise the Rd_-Cd branch across C."""
    f_ = lambda x: np.array([-x[1]/L,
                             (x[0] - (0.0 if Rd_ is None else (x[1] - x[2])/Rd_))/C,
                             0.0 if Rd_ is None else (x[1] - x[2])/(Rd_*Cd)])
    x, vmax = np.array([I0, 0.0, 0.0]), 0.0      # inductor current, v_C - Vd, v_Cd - Vd
    for _ in range(int(tend/dt)):
        k1 = f_(x)
        k2 = f_(x + dt/2*k1)
        k3 = f_(x + dt/2*k2)
        x = x + dt/6*(k1 + 2*k2 + 2*k3 + f_(x + dt*k3))
        vmax = max(vmax, x[1])
        if x[0] <= 0.0:
            break
    return vmax


RdZ = R0*np.sqrt((2+nd)*(4+3*nd)/(2*nd**2*(4+nd)))
dvu, dvH, dvZ = load_rejection(Id), load_rejection(Id, Rd), load_rejection(Id, RdZ)
print(f"     load rejection {Id:.0f} A: undamped dv=Id*R0={Id*R0:.0f} V (simulated {dvu:.0f} V) -> v_C up to {Vd+dvu:.0f} V;"
      f" with Cd={Cd*1e3:.1f} mF and Rd={Rd*1e3:.0f} mOhm: {dvH:.0f} V -> {Vd+dvH:.0f} V; Rd={RdZ*1e3:.0f} mOhm: {dvZ:.0f} V -> {Vd+dvZ:.0f} V;"
      f" quarter period {1/(4*f0)*1e3:.1f} ms")
didt_dc = np.sqrt(2)*V2max/(2*Lk+L)
tprot = 10e-3                                   # DC-side short until the pulses are blocked / phased back
iLf = min(Id + didt_dc*tprot, ip3)
print(f"     DC-side short di/dt={didt_dc/1e6:.3f} A/us  device fault di/dt={np.sqrt(2)*V2max/(2*Lk)/1e6:.2f} A/us")
print(f"     inductor saturation: I_sat > max(I_ol={kol*Id:.0f} A, i_L,f={iLf/1e3:.2f} kA) with t_prot={tprot*1e3:.0f} ms"
      f" (bound kappa sqrt2 Ik3''={ip3/1e3:.1f} kA)  W_L={0.5*L*Id**2:.0f} J")
# ---------------- S14: grid (Sec. 8) ----------------
I1 = np.sqrt(6)/pi*Id
print(f"S14: I1={I1:.0f} A  I5={I1/5:.0f}  I7={I1/7:.0f}  I11={I1/11:.0f} A  THDi={np.sqrt((I2/I1)**2-1)*100:.1f} %")

# ---------------- snubber design table and chart (Sec. 5) ----------------
if len(sys.argv) > 1 and sys.argv[1] == 'table':
    chis = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
    print("\nV_RM/V_com = F(zeta, chi)")
    print("zeta  " + " ".join(f"{c:6.2f}" for c in chis))
    for z in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2):
        print(f"{z:4.2f}  " + " ".join(f"{snap_off(z, c)[0]:6.3f}" for c in chis))
    print("chi    " + " ".join(f"{c:6.2f}" for c in chis))
    print("z_opt  " + " ".join(f"{zeta_opt(c)[0]:6.2f}" for c in chis) + "   (chi < 0.5: no interior optimum)")
    print("F_min  " + " ".join(f"{zeta_opt(c)[1]:6.3f}" for c in chis))
    print("g(zeta) = max dv/dt/(w0 dV), chi = 0: " +
          " ".join(f"{z}:{snap_off(z, 0.0)[1]:.2f}" for z in (0.3, 0.4, 0.5, 0.6, 0.7, 1.0)))
    print("\npgfplots coordinates (zeta, F):")
    for c in (0.0, 0.5, 1.0, 1.5, 2.0):
        print(f"chi={c}: " + " ".join(f"({z:.2f},{snap_off(z, c)[0]:.3f})" for z in np.arange(0.2, 1.501, 0.05)))
    print("optimum locus: " + " ".join(f"({zeta_opt(c)[0]:.2f},{zeta_opt(c)[1]:.3f})" for c in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)))
