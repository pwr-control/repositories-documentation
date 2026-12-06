#!/usr/bin/env python3
"""Design check of single_phase_afe.slx (modelization-and-control,
foundations_of_power_electronics/single_phase_afe_with_active_power_decoupling), rev. 01, December 2026.

Companion of init_model.m: the numbers below are the ones of the init (param.*) of the model on dev 3bec8f9:
buffer of two 7.2 mF halves (3.6 mF in series) at 1500 V with two T-type legs, LCL filter with the 250 uH
converter-side inductor, the 200 uF capacitor and the 250 uH grid-side inductor, grid behind the short-circuit
impedance of a 1 MVA transformer (ucc 5 %, ur 1 %), and a DC current source that INJECTS 275 kW into the
DC link (the AFE works as an inverter). The script prints
  1. the ratings and the passive components (DC link, LCL filter, ripple port) against the single-phase
     power pulsation at 2f;
  2. the loop analyses in the frequency domain: grid current loop (dq vector PI seen from the stationary frame,
     LCL plant with the converter-side current), PLL, DC-link voltage loop, buffer current loop, buffer voltage
     loop, and the envelope (dq) dynamics of the 100 Hz ripple loop;
  3. the neutral-point balancing of the split buffer: plant gain, PI design, and the effective gain of the
     variant dclink_balancing, whose current sign comes after a 20 ms low-pass;
  4. an averaged time-domain simulation (no switching, ideal PLL, balanced buffer halves) of the DC-link side
     with the discrete control loops of the model at ts = 100 us: source ramp, ripple loop enabled at 0.5 s,
     THD of the grid current before and after the decoupling,
and writes the figures of the note to ./figures (vector PDF): the power pulsation and the Bode diagrams of the
grid-side loops and of the ripple-port loops. The figures of the averaged simulation are written only with
--sim-figures (the note shows the switching model instead, see single_phase_afe_switching_results.py).
Run: python3 single_phase_afe_design_check.py [--no-sim] [--sim-figures] [--png]
Dependencies: numpy, scipy, matplotlib.
"""
import os, sys, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)
# same look as single_phase_afe_switching_results.py: neutral ink for the first series, then the validated
# categorical slots blue and orange; every series also has its own line style (gray-scale print)
INK = '#191919'
C1, C2 = '#257de0', '#f47230'
REF = '#888888'
plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7.5, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5, 'axes.linewidth': 0.6, 'axes.edgecolor': '#666666', 'xtick.color': '#444444',
    'ytick.color': '#444444', 'axes.grid': True, 'grid.color': '#d9d9d9', 'grid.linewidth': 0.5,
    'legend.frameon': False, 'lines.linewidth': 0.9, 'figure.dpi': 110, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'pdf.fonttype': 42,
})
W_FULL = 6.3                                   # [in] text width of the note (16 cm)


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'))
    if '--png' in sys.argv:
        fig.savefig(os.path.join(FIG, name + '.png'), dpi=150)
    plt.close(fig)


# ============================================================================================================
# 1. parameters (init_model.m)
# ============================================================================================================
f_nom = 50.0; w = 2*math.pi*f_nom
fpwm = 5e3; ts = 1/(2*fpwm); tc = 1e-6; dead_time = 1e-6
U_ll = 690.0                                   # [V] rms grid voltage between the two phases
P_nom = 225e3                                  # [W] AFE rating
P_load = 275e3                                 # [W] DC current source of the model (it injects: the AFE inverts)
# legacy bases of the library single-phase data set
us_nom = U_ll*1.35*0.9/math.sqrt(2); is_nom = P_nom/us_nom
udc_nom = 2/math.sqrt(3)*1.1*U_ll*math.sqrt(2)
ubez = us_nom*math.sqrt(2); ibez = is_nom*math.sqrt(2)
# passives
Cdc = 7.2e-3/3; L1 = 250e-6; L2 = 250e-6; R1 = 157*0.05*500e-6/2; R2 = R1; Cf = 200e-6; Rcf = 50e-3
# transformer short-circuit impedance per phase (grid_emulator_param: 1 MVA, ucc 5 %, ur 1 %); the AFE is between
# phases a and b, so two of them are in series with the grid-side inductor
S_tr = 1e6; Z_tr = U_ll**2/S_tr
Rtr = 0.01*Z_tr; Ltr = math.sqrt(0.05**2 - 0.01**2)*Z_tr/w
L2g = L2 + 2*Ltr; R2g = R2 + 2*Rtr
Lt = L1 + L2g; Rt = R1 + R2g                     # series inductance seen by the bridge (averaged model, no Cf)
Cb_half = 7.2e-3; Cb = Cb_half/2                 # two halves of 7.2 mF in series (param.afe.buffer.C = 3.6 mF)
Lb = 2*250e-6; Rb = 2*4e-3; Vb_ref = 1500.0; ib_bez = 750.0
# neutral-point balancing (private/np_balancing_param)
K_np = ib_bez/(Cb_half*udc_nom); f_np = 5.0
kp_np = 2*math.pi*f_np/K_np; ki_np = kp_np*2*math.pi*f_np/4; c_lim = 0.15; tau_i_np = 20e-3
# control
kp_udc, ki_udc, i_ref_lim, tau_udc_ref = 2.0, 35.0, 1.65, 20e-3
kp_i, ki_i, u_lim = 0.5, 45.0, 1.0
fht_delta = 0.05
kp_pll, ki_pll = 1.0, 80.0                    # pll_stageB: PI on the normalized eta, output omega in pu
kp_apd, ki_apd, lim_apd, t_apd = 1.0, 18.0, 1.0, 0.5
kp_bu, ki_bu, lim_bu, tau_b_ref = 2.0, 18.0, 1.0, 20e-3
kp_bi, ki_bi, lim_bi = 1.0, 18.0, 1.0
# observers (closed-form Ackermann, two states, C = [1 0]) as private/afe_ctrl_param
def observer_gain_2x2(A, p):
    a1 = -(p[0] + p[1]); a0 = p[0]*p[1]
    l1 = A[0, 0] + A[1, 1] + a1
    l2 = A[1, 0] + (a0 - (A[0, 0] - l1)*A[1, 1])/A[0, 1]
    return np.array([l1, l2])
poles = np.array([-1, -4])*w
A_di = np.array([[1, ts], [0, 1.0]])
Ld_di = observer_gain_2x2(A_di, np.exp(poles*ts)); ktheta, komega = Ld_di/ts
A_fht = np.array([[0, 1], [-w**2, -fht_delta*w]]); Ad_fht = np.eye(2) + A_fht*ts
Ld_fht = observer_gain_2x2(Ad_fht, np.exp(poles*ts))

U_pk = U_ll*math.sqrt(2); I_nom = P_nom/U_ll; I_pk = I_nom*math.sqrt(2)
I_load_pk = P_load/U_ll*math.sqrt(2)

print('=' * 100)
print('single_phase_afe: design check (numbers of init_model.m)')
print('=' * 100)
print(f'grid {U_ll:.0f} V rms between phases a and b ({U_pk:.1f} V peak), {f_nom:.0f} Hz; PWM {fpwm/1e3:.0f} kHz double update, ts = {ts*1e6:.0f} us')
print(f'bases: ubez = {ubez:.1f} V, ibez = {ibez:.1f} A, udc_nom = {udc_nom:.1f} V  ->  grid voltage {U_pk/ubez:.3f} pu, udc_nom/U_pk = {udc_nom/U_pk:.3f}')
print(f'rating {P_nom/1e3:.0f} kW: {I_nom:.1f} A rms = {I_pk:.1f} A peak = {I_pk/ibez:.3f} pu; model load {P_load/1e3:.0f} kW: {I_load_pk:.1f} A peak = {I_load_pk/ibez:.3f} pu ({P_load/P_nom*100:.0f} % of the rating)')

# ----- 1a. modulation index and LCL
u_conv = math.sqrt(U_pk**2 + (w*Lt*I_pk)**2)
m_nom = u_conv/udc_nom
f_res = math.sqrt((L1 + L2)/(L1*L2*Cf))/2/math.pi
f_res_tr = math.sqrt((L1 + L2g)/(L1*L2g*Cf))/2/math.pi
f_lc1 = 1/(2*math.pi*math.sqrt(L1*Cf))
q_cf = U_ll**2*w*Cf
di_sw = udc_nom/(8*fpwm*L1)                     # unipolar modulation: ripple at 2 fpwm, worst case m = 0.5
print(f'converter voltage at {P_nom/1e3:.0f} kW: {u_conv:.0f} V peak -> modulation index {m_nom:.3f} (limit u_lim = {u_lim}); at {P_load/1e3:.0f} kW: {math.sqrt(U_pk**2 + (w*Lt*I_load_pk)**2)/udc_nom:.3f}')
print(f'transformer per phase: {Ltr*1e6:.1f} uH, {Rtr*1e3:.2f} mOhm (two in series between a and b: {2*Ltr*1e6:.1f} uH)')
print(f'LCL: L1 = {L1*1e6:.0f} uH, Cf = {Cf*1e6:.0f} uF ({q_cf/P_nom*100:.1f} % of Pnom), L2 = {L2*1e6:.0f} uH; f_res = {f_res:.0f} Hz stiff grid, {f_res_tr:.0f} Hz with the transformer (fs/6 = {2*fpwm/6:.0f} Hz), f(L1,Cf) = {f_lc1:.0f} Hz; X_Lt = {w*Lt/(ubez/ibez)*100:.1f} % of Zbez')
print(f'converter-side switching ripple (unipolar, 2 fpwm): {di_sw:.0f} A pk-pk worst case = {di_sw/I_pk*100:.0f} % of the peak current')
print(f'dead time {dead_time*1e6:.1f} us vs FF1200R17IP5 td_off + tf = {1.25 + 0.49:.2f} us; dead-time voltage error {dead_time*2*fpwm*udc_nom:.0f} V (unipolar, 2 commutations per period per leg)')

# ----- 1b. pulsating power, DC link and buffer
I_ripple = P_nom/udc_nom
dU = P_nom/(2*w*Cdc*udc_nom)
E_rip = P_nom/w
Vb_max = math.sqrt(Vb_ref**2 + E_rip/Cb); Vb_min = math.sqrt(Vb_ref**2 - E_rip/Cb)
Ib_ac = P_nom/udc_nom
m_b = udc_nom/Vb_ref
uL_b = 2*w*Lb*Ib_ac
Cb_10 = E_rip/(0.5*((1.05*Vb_ref)**2 - (0.95*Vb_ref)**2))
Cb_2000 = E_rip/(0.5*((1.05*2000)**2 - (0.95*2000)**2))
print(f'power pulsation at 2f: {I_ripple:.0f} A amplitude into the DC link, udc ripple {dU:.0f} V = {dU/udc_nom*100:.1f} % (capacitor alone, {Cdc*1e3:.1f} mF), Cdc rms current {I_ripple/math.sqrt(2):.0f} A')
print(f'at {P_load/1e3:.0f} kW: {P_load/udc_nom:.0f} A, {P_load/(2*w*Cdc*udc_nom):.0f} V = {P_load/(2*w*Cdc*udc_nom)/udc_nom*100:.1f} %')
print(f'energy to buffer: {E_rip:.0f} J pk-pk ({P_load/w:.0f} J at {P_load/1e3:.0f} kW); buffer {Cb*1e3:.1f} mF at {Vb_ref:.0f} V = {0.5*Cb*Vb_ref**2:.0f} J -> swing {Vb_min:.0f}-{Vb_max:.0f} V ({(Vb_max - Vb_min)/Vb_ref*100:.1f} %)')
# three-level port (two T-type legs, phase-disposition carrier, references m and -m): for m > 0.5 the bridge voltage
# steps between u_b/2 and u_b at 2 fpwm, ripple u_b (2m - 1)(1 - m)/(2 fpwm L), largest at m = 0.75: u_b/(16 fpwm L)
di_b3 = Vb_ref*(2*m_b - 1)*(1 - m_b)/(2*fpwm*Lb)
print(f'buffer current {Ib_ac:.0f} A peak at 100 Hz = {Ib_ac/ib_bez:.2f} pu of {ib_bez:.0f} A; modulation index of the ripple port {m_b:.2f}; {uL_b:.0f} V on the {Lb*1e6:.0f} uH at 100 Hz; '
      f'switching ripple of the three-level port {di_b3:.0f} A pk-pk at m = {m_b:.2f} ({Vb_ref/(16*fpwm*Lb):.1f} A at m = 0.75, the largest; a two-level port would have {Vb_ref/(8*fpwm*Lb):.0f} A)')
print(f'buffer capacitor for a +-5 % swing: {Cb_10*1e3:.2f} mF at {Vb_ref:.0f} V, {Cb_2000*1e3:.2f} mF at 2000 V')
Vb_max_l = math.sqrt(Vb_ref**2 + P_load/w/Cb)
print(f'at {P_load/1e3:.0f} kW: buffer swing {math.sqrt(Vb_ref**2 - P_load/w/Cb):.0f}-{Vb_max_l:.0f} V ({Vb_max_l - math.sqrt(Vb_ref**2 - P_load/w/Cb):.0f} V pk-pk), current {P_load/udc_nom:.0f} A')
print(f'T-type legs on a {Vb_ref:.0f} V buffer: the outer switches block the whole buffer ({Vb_max_l:.0f} V at the top of the swing = {Vb_max_l/1700*100:.0f} % of a 1700 V device), the inner (neutral-point) switches half of it')

# ============================================================================================================
# 2. loops in the frequency domain
# ============================================================================================================
def margins(L, f, ph_deg=None):
    """gain crossover(s) and phase margin, phase crossover and gain margin of the open loop L(jw) on the grid f.
    ph_deg: continuous phase in degrees, when np.unwrap cannot follow a lightly damped resonance."""
    mag = np.abs(L)
    if ph_deg is None:
        ph_deg = np.degrees(np.unwrap(np.angle(L)))
    out = {}
    idx = np.where(np.diff(np.sign(mag - 1)) != 0)[0]
    out['fc'] = [f[i] for i in idx]
    out['pm'] = [180 + ph_deg[i] for i in idx]
    # phase crossover: first crossing of -180 (modulo)
    pm180 = np.where(np.diff(np.sign(ph_deg + 180)) != 0)[0]
    out['f180'] = [f[i] for i in pm180]
    out['gm_db'] = [-20*np.log10(mag[i]) for i in pm180]
    return out

f = np.logspace(0, np.log10(5e3), 4000); s = 2j*np.pi*f
delay = np.exp(-1.5*s*ts)                                  # ZOH (ts/2) + one computation step

# ----- 2a. grid current loop: dq PI -> stationary frame PR, plant = LCL converter-side current (grid = short behind
#            the transformer impedance of the two phases)
def lcl_plant(s):
    Z1 = R1 + s*L1; Z2 = R2g + s*L2g; Zc = Rcf + 1/(s*Cf)
    return udc_nom/ibez/(Z1 + Z2*Zc/(Z2 + Zc))             # i1_pu / u (u = PI output in pu of udc_nom)
def l_plant(s):
    return udc_nom/ibez/(Rt + s*Lt)
C_pr = kp_i + ki_i*s/(s**2 + w**2)                         # dq PI of the symmetric (positive-sequence) component
L_i_lcl = C_pr*delay*lcl_plant(s)
L_i_l = C_pr*delay*l_plant(s)
# phase of the LCL loop = phase of the L-only loop + angle of the ratio LCL/L (anti-resonance +180 deg, resonance
# -180 deg): np.unwrap alone can take the two sharp steps the same way and leave the curve 360 deg too high
ph_i_l = np.degrees(np.unwrap(np.angle(L_i_l)))
ph_i_lcl = ph_i_l + np.degrees(np.angle(L_i_lcl/L_i_l))
mi = margins(L_i_lcl, f, ph_i_lcl); mi2 = margins(L_i_l, f)
print('-' * 100)
print(f'grid current loop (kp {kp_i}, ki {ki_i}, delay 1.5 ts): crossover {", ".join(f"{x:.0f} Hz" for x in mi["fc"])}, phase margin {", ".join(f"{x:.0f} deg" for x in mi["pm"])} with the LCL; '
      f'{mi2["fc"][0]:.0f} Hz / {mi2["pm"][0]:.0f} deg with L only; gain margin {", ".join(f"{x:.1f} dB at {y:.0f} Hz" for x, y in zip(mi["gm_db"], mi["f180"]))}')
print(f'  loop gain at the LCL resonance {f_res_tr:.0f} Hz: {20*np.log10(np.abs(L_i_lcl[np.argmin(np.abs(f - f_res_tr))])):.1f} dB')
k_i_static = udc_nom/(ibez*Lt); print(f'  static estimate kp*udc_nom/(ibez*Lt)/2pi = {kp_i*k_i_static/2/math.pi:.0f} Hz; PI zero ki/kp = {ki_i/kp_i:.0f} rad/s ({ki_i/kp_i/2/math.pi:.1f} Hz) vs R/L = {Rt/Lt:.1f} rad/s')
wc_i = 2*math.pi*mi2['fc'][0]

# ----- 2a'. PLL (stage B): eta/|u+| = sin(angle error) ~ angle error; PI -> omega_pu -> x omega_nom -> integrator,
#            one sample of delay; the first harmonic trackers in front of it are left out (fast: poles -w, -4w)
L_pll = (kp_pll + ki_pll/s)*w/s*np.exp(-s*ts)
mp = margins(L_pll, f)
print(f'PLL (kp {kp_pll}, ki {ki_pll}, on the normalized eta): crossover {mp["fc"][0]:.0f} Hz, phase margin {mp["pm"][0]:.0f} deg (without the FHT in front); PI zero {ki_pll/kp_pll:.0f} rad/s ({ki_pll/kp_pll/2/math.pi:.1f} Hz)')

# ----- 2b. DC-link voltage loop (plant: integrator through the power balance, current loop as first order)
K_u = 0.5*U_pk*ibez/(Cdc*udc_nom**2)                       # [1/s] d(udc_pu)/dt per pu of current amplitude
T_i = 1/(1 + s/wc_i)
L_u = (kp_udc + ki_udc/s)*K_u/s*T_i*np.exp(-s*ts)
mu = margins(L_u, f)
print(f'DC-link voltage loop (kp {kp_udc}, ki {ki_udc}): plant gain {K_u:.1f} 1/s, crossover {mu["fc"][0]:.1f} Hz, phase margin {mu["pm"][0]:.0f} deg; reference filter {tau_udc_ref*1e3:.0f} ms; PI zero {ki_udc/kp_udc:.1f} rad/s')
g100 = abs(kp_udc + ki_udc/(2j*w))
print(f'  100 Hz ripple through the PI: |PI(j2w)| = {g100:.2f} -> with {dU/udc_nom*100:.1f} % of udc ripple the current amplitude reference carries {g100*dU/udc_nom:.3f} pu at 100 Hz = {g100*dU/udc_nom/(I_pk/ibez)*100:.0f} % of the fundamental -> 3rd harmonic about {g100*dU/udc_nom/(I_pk/ibez)/2*100:.0f} % (and a 50 Hz negative sequence of the same size)')

# ----- 2c. buffer current loop
K_bi = Vb_ref/(ib_bez)                                     # [V/pu]
P_bi = K_bi/(Rb + s*Lb)                                    # i_b_pu per unit of modulation index (pu/pu)
L_bi = (kp_bi + ki_bi/s)*delay*P_bi
mbi = margins(L_bi, f)
print(f'buffer current loop (kp {kp_bi}, ki {ki_bi}, V_buf {Vb_ref:.0f} V, L {Lb*1e6:.0f} uH, base {ib_bez:.0f} A): crossover {mbi["fc"][0]:.0f} Hz, phase margin {mbi["pm"][0]:.0f} deg, gain margin {mbi["gm_db"][0]:.1f} dB at {mbi["f180"][0]:.0f} Hz')
T_bi = L_bi/(1 + L_bi)
i100 = np.argmin(np.abs(f - 2*f_nom))
print(f'  closed loop at 100 Hz: gain {np.abs(T_bi[i100]):.3f}, phase {np.degrees(np.angle(T_bi[i100])):.1f} deg; feed-forward udc_pu = udc/udc_nom while the bridge needs udc/V_buf = {m_b:.2f}: the PI holds {m_b - 1:.2f}')

# ----- 2d. buffer voltage loop (plant: C_b dV/dt = m_b i_b, m_b = udc/V_buf, in pu of udc_nom and ib_bez)
K_bu = m_b*ib_bez/(Cb*udc_nom)                              # [1/s]
wc_bi = 2*math.pi*mbi['fc'][0]
L_bu = (kp_bu + ki_bu/s)*K_bu/s/(1 + s/wc_bi)*np.exp(-s*ts)
mbu = margins(L_bu, f)
print(f'buffer voltage loop (kp {kp_bu}, ki {ki_bu}): plant gain {K_bu:.0f} 1/s, crossover {mbu["fc"][0]:.0f} Hz, phase margin {mbu["pm"][0]:.0f} deg; reference filter {tau_b_ref*1e3:.0f} ms')
print(f'  the loop sees the 100 Hz swing of the buffer voltage ({(Vb_max - Vb_min)/2/udc_nom:.3f} pu amplitude): |PI(j2w)| = {abs(kp_bu + ki_bu/(2j*w)):.2f} -> {abs(kp_bu + ki_bu/(2j*w))*(Vb_max - Vb_min)/2/udc_nom:.3f} pu of 100 Hz current reference added to the ripple loop output (same frequency: the ripple loop absorbs it)')

# ----- 2e. ripple loop: envelope dynamics around 2f (complex-coefficient loop on the dq components)
# chain: I_ref (dq, pu of ib_bez) -> buffer current loop T_bi(s + j2w) -> i_b -> DC link: udc = -i_b/(C s) -> pu
#        -> derivative observer v_hat/w_base: H_v(s) = kv s/(s^2 + kx s + kv) -> quadrature pair (ideal) -> dq
def H_v(sv):
    return komega*sv/(sv**2 + ktheta*sv + komega)
def T_bi_c(sv):
    Lb_ = (kp_bi + ki_bi/sv)*np.exp(-1.5*sv*ts)*K_bi/(Rb + sv*Lb)
    return Lb_/(1 + Lb_)
sb = 2j*np.pi*np.concatenate([-f[::-1], f])                 # baseband frequencies, both signs (complex loop)
# the model applies the BETA output of dq2alphabeta (alpha terminated): a -90 deg rotation of the applied vector
ROT = -1j
G_env = ROT*T_bi_c(sb + 2j*w)*(-ib_bez/(Cdc*(sb + 2j*w)))/udc_nom*H_v(sb + 2j*w)/w
PI_apd = kp_apd + ki_apd/sb
L_env = PI_apd*G_env
g0 = abs(T_bi_c(2j*w)*(ib_bez/(Cdc*2j*w))/udc_nom*H_v(2j*w)/w)
print(f'ripple loop (vector PI {kp_apd}/{ki_apd} on the detected 100 Hz ripple): static gain of the chain {g0:.2f} pu/pu, phase {np.degrees(np.angle(ROT*T_bi_c(2j*w)*(-1/(2j*w))*H_v(2j*w))):.0f} deg (capacitor +90, beta output -90, observer and current loop the rest) '
      f'(observer at 2f: |H_v|/w = {abs(H_v(2j*w))/w:.2f}, {np.degrees(np.angle(H_v(2j*w))):.0f} deg instead of 2 and 90 deg of a true derivative)')
# closed-loop poles of the envelope with the quasi-static complex gain G = g0*exp(j*phi): s*(1 + G*kp) + G*ki = 0
G0 = ROT*T_bi_c(2j*w)*(-ib_bez/(Cdc*2j*w))/udc_nom*H_v(2j*w)/w
p_env = -G0*ki_apd/(1 + G0*kp_apd)
print(f'  envelope pole with the quasi-static chain: {p_env.real:.1f} {p_env.imag:+.1f}j rad/s -> time constant {-1/p_env.real*1e3:.0f} ms, ripple settles in about {-4/p_env.real:.2f} s after the enable at {t_apd} s')
# numerical closed-loop poles including the observer and the current loop (rational approximation of the delay)
import scipy.signal as sig
# polynomial model: PI = (kp s + ki)/s ; T_bi(s+j2w) approximated by 1/(1 + (s+j2w)/wc_bi) ; H_v, capacitor exact
def env_poly_roots():
    # unknown s; build 1 + L(s) = 0 with L = (kp s + ki)/s * K * H_v(s') * (-1/(C s')) * 1/(1 + s'/wc) , s' = s + j2w
    import numpy.polynomial.polynomial as Pn
    j2w = 2j*w
    K = ib_bez/(Cdc*udc_nom*w)
    # numerators/denominators in s (complex coefficients), low -> high
    sp = np.array([j2w, 1.0])                               # s' = s + j2w
    pi_n = np.array([ki_apd, kp_apd]); pi_d = np.array([0, 1.0])
    hv_n = komega*sp; hv_d = Pn.polyadd(Pn.polymul(sp, sp), Pn.polyadd(ktheta*sp, [komega]))
    cap_n = np.array([-1.0]); cap_d = sp
    tb_n = np.array([1.0]); tb_d = Pn.polyadd([1.0], sp/wc_bi)
    num = ROT*K*Pn.polymul(Pn.polymul(pi_n, hv_n), Pn.polymul(cap_n, tb_n))
    den = Pn.polymul(Pn.polymul(pi_d, hv_d), Pn.polymul(cap_d, tb_d))
    char = Pn.polyadd(den, num)
    return np.roots(char[::-1])
r_env = env_poly_roots()
r_dom = r_env[np.argsort(-r_env.real)][:2]
print('  envelope poles with the observer and the buffer current loop dynamics: ' + ', '.join(f'{r.real:.1f}{r.imag:+.1f}j' for r in np.sort_complex(r_env)) + ' rad/s')

# ----- 2g. neutral-point balancing of the split buffer
# average current pushed into the neutral point by the two T-type legs (leg references m + c and -m + c, buffer
# current i entering leg 1): i_np = (|r2| - |r1|) i = -2 c sign(m) i; C_half d(u1 - u2)/dt = -i_np.
print('-' * 100)
print(f'NP balancing: plant d(du_pu)/dt = K_np i_bal_pu, K_np = {ib_bez:.0f}/({Cb_half*1e3:.1f} mF x {udc_nom:.1f} V) = {K_np:.1f} 1/s; '
      f'PI crossover {f_np:.0f} Hz: kp {kp_np:.3f}, ki {ki_np:.2f} 1/s (zero at {ki_np/kp_np/2/math.pi:.2f} Hz)')
I_b_pu = P_load/udc_nom/ib_bez
phi_lpf = math.atan(2*w*tau_i_np)
g_v0 = 2*(2/math.pi)*I_b_pu*math.cos(phi_lpf)
print(f'  variant 1 (np_balancing_ctrl): c = k sign(m) sat(i/i_band), k = i_req/(2 mean|i|): i_bal = i_req, loop gain independent of the load')
print(f'  variant 0 (dclink_balancing): c = PI((u1 - u2) sign(lpf(i))); the {tau_i_np*1e3:.0f} ms low-pass delays the 100 Hz current by {math.degrees(phi_lpf):.1f} deg, '
      f'so the mean of 2 sign(i_flt) i is 2 (2/pi) I cos(phi) = {g_v0:.4f} pu per unit of c at {I_b_pu*ib_bez:.0f} A peak '
      f'(variant 1 gives 2 (2/pi) I = {2*(2/math.pi)*I_b_pu:.3f}); the integrator input (u1 - u2) sign(i_flt) changes sign every 5 ms: '
      f'P-only crossover {kp_np*K_np*g_v0/2/math.pi:.2f} Hz, a DC drain needs |u1 - u2| = i_drain/(kp {kp_np:.3f} x {g_v0:.4f}) '
      f'= {0.000900/(kp_np*g_v0)*udc_nom:.0f} V for 0.68 A (1 kOhm across one half)')

# ----- 2f. figures: Bode diagrams of the loops, grid side and ripple port (two small figures)
def bode_pair(ax_mag, ax_ph, L, mg, title, L_alt=None, alt_label=None, ylim_mag=(-40, 60), ph=None):
    ax_mag.semilogx(f, 20*np.log10(np.abs(L)), color=INK, label='with the LCL' if L_alt is not None else None)
    ax_ph.semilogx(f, np.degrees(np.unwrap(np.angle(L))) if ph is None else ph, color=INK)
    if L_alt is not None:
        ax_mag.semilogx(f, 20*np.log10(np.abs(L_alt)), color=C1, ls='--', label=alt_label)
        ax_ph.semilogx(f, np.degrees(np.unwrap(np.angle(L_alt))), color=C1, ls='--')
        ax_mag.legend(loc='lower left')
    ax_mag.axhline(0, color=REF, lw=0.6)
    ax_ph.axhline(-180, color=REF, lw=0.6)
    ax_mag.set_title(title)
    ax_mag.set_ylim(*ylim_mag)
    ax_ph.set_ylim(-360, 90)
    ax_ph.set_yticks([-360, -270, -180, -90, 0, 90])
    ax_ph.set_xlabel('f [Hz]')
    ax_mag.set_xlim(f[0], f[-1])
    fc, pm = mg['fc'][0], mg['pm'][0]
    for a in (ax_mag, ax_ph):
        a.axvline(fc, color=REF, lw=0.6, ls='-.')
    ax_ph.text(fc*1.12, -340, f'$f_c$ = {fc:.0f} Hz\nPM = {pm:.0f}$^\\circ$', fontsize=7.5, color=INK, va='bottom')


fig, ax = plt.subplots(2, 2, figsize=(W_FULL, 3.9), sharex='col')
bode_pair(ax[0, 0], ax[1, 0], L_i_lcl, mi, '(a) grid current loop', L_alt=L_i_l, alt_label='inductor only', ph=ph_i_lcl)
bode_pair(ax[0, 1], ax[1, 1], L_u, mu, '(b) DC-link voltage loop')
ax[0, 0].set_ylabel('$|L|$ [dB]'); ax[1, 0].set_ylabel('phase [deg]')
fig.align_ylabels(ax[:, 0])
fig.tight_layout(h_pad=0.3, w_pad=0.8); savefig(fig, 'single_phase_afe_bode_grid')

fig, ax = plt.subplots(2, 2, figsize=(W_FULL, 3.9), sharex='col')
bode_pair(ax[0, 0], ax[1, 0], L_bi, mbi, '(a) buffer current loop')
bode_pair(ax[0, 1], ax[1, 1], L_bu, mbu, '(b) buffer voltage loop')
ax[0, 0].set_ylabel('$|L|$ [dB]'); ax[1, 0].set_ylabel('phase [deg]')
fig.align_ylabels(ax[:, 0])
fig.tight_layout(h_pad=0.3, w_pad=0.8); savefig(fig, 'single_phase_afe_bode_buffer')

# ============================================================================================================
# 3. averaged time-domain simulation
# ============================================================================================================
def simulate(enable_apd=True, t_end=1.25, dt=10e-6, log_every=5):
    """DC-link side averaged model with the discrete control loops of the model.
    States: i_g (converter current towards the grid), udc, i_b (buffer current from the DC link into the ripple
    port), V_b (buffer voltage, the two halves equal: the averaged three-level legs act as a full bridge).
    Ideal PLL on u_ab, unipolar PWM as a one-step delay + ZOH, no switching ripple, no LCL capacitor (the series
    inductance includes the transformer). The DC current source INJECTS its current (as in the model): the AFE
    works as an inverter. Initial conditions: a clean start, not the one of the model (see the open points of
    the note): DC link precharged at udc_nom, buffer at its reference (750 V per half, as in the model), the
    reference filters at these values, the integrator of the grid current PI at the grid voltage and the one
    of the buffer current PI at the duty offset udc/V_b - udc_pu, so that the run shows the source ramp and
    the ripple loop and not a start-up transient."""
    n = int(round(t_end/dt)); nctl = int(round(ts/dt))
    # plant
    i_g = 0.0; udc = udc_nom; i_b = 0.0; V_b = Vb_ref
    v_conv = U_pk; m_b = udc/V_b                             # bridge voltage = grid voltage at t = 0
    # controllers
    ref_f = udc/udc_nom; I_udc = 0.0
    fht1 = fht2 = fht_out = 0.0
    Id_i = U_pk/udc_nom; Iq_i = 0.0; clip = False          # grid current PI output = grid voltage at the start
    a11 = 1 - 0.5*w**2*ts**2; a12 = ts - 0.5*fht_delta*w*ts**2
    a21 = -w**2*ts + 0.5*w**2*fht_delta*w*ts**2; a22 = 1 - fht_delta*w*ts + 0.5*(-w**2 + (fht_delta*w)**2)*ts**2
    l1, l2 = Ld_fht
    x_o = v_o = 0.0                                          # derivative observer
    a_ps = 1 + 2*math.pi*ts*2*f_nom; b_ps = 1 - 2*math.pi*ts*2*f_nom; ps_u1 = ps_y1 = 0.0
    Id_a = Iq_a = 0.0
    refb_f = V_b/udc_nom; I_bu = 0.0; I_bi = udc/V_b - udc/udc_nom      # buffer current PI at the duty offset
    i_ref_amp = 0.0; i_b_ref = 0.0
    N = n//log_every + 1
    log = {k: np.zeros(N) for k in ['t', 'i_g', 'udc', 'i_b', 'V_b', 'i_src', 'i_ref', 'd', 'q', 'i_ac_ref', 'ud', 'uq', 'm_b', 'clip', 'm_g']}
    d_det = q_det = 0.0; i_ac_ref = 0.0; ud_a = uq_a = 0.0; m_g = 0.0
    k_log = 0
    for k in range(n):
        t = k*dt
        theta = w*t
        v_g = U_pk*math.cos(theta)
        i_src = min(P_load/udc_nom, 4*P_load/udc_nom*t)     # DC source current INTO the DC link
        if k % nctl == 0:
            # ---------------- control step at ts (measurements at the sampling instant)
            udc_pu = udc/udc_nom; i_pu = i_g/ibez; ib_pu = i_b/ib_bez; Vb_pu = V_b/udc_nom
            # DC-link voltage loop: reference filter, PI with clamping (block dclink_voltage_ctrl)
            ref_f += ts/tau_udc_ref*(1.0 - ref_f)
            e = ref_f - udc_pu
            P_ = kp_udc*e; u = P_ + ki_udc*ts*e + I_udc
            u_sat = max(-i_ref_lim, min(i_ref_lim, u)); I_udc = u_sat - P_
            i_ref_amp = -u_sat                                 # i_xi_pu_ref (positive = inverting, current in phase with u_ab)
            # virtual beta of the current: first harmonic tracker (C code, Taylor-2 state matrix), beta = -x2/w
            if t < 0.0125:
                fht1 = fht2 = fht_out = 0.0
            err = i_pu - fht_out
            s1 = l1*err + a11*fht1 + a12*fht2; s2 = l2*err + a21*fht1 + a22*fht2
            fht_out = fht1; fht1, fht2 = s1, s2
            alpha = i_pu; beta = -fht2/w
            ct, st = math.cos(theta), math.sin(theta)
            i_d = alpha*ct + beta*st; i_q = -alpha*st + beta*ct
            # dq vector PI with the division by udc_pu and the vector clamp (block dq_vector_pi)
            ed = i_ref_amp - i_d; eq = 0.0 - i_q
            if not clip:
                Id_i += ki_i*ts*ed; Iq_i += ki_i*ts*eq
            ud = (kp_i*ed + Id_i)/max(0.25, udc_pu); uq = (kp_i*eq + Iq_i)/max(0.25, udc_pu)
            mag = math.hypot(ud, uq)
            clip = mag > u_lim
            if clip:
                ud *= u_lim/mag; uq *= u_lim/mag
            m_g = ud*ct - uq*st                                # alpha component = modulation index of the bridge
            v_conv_next = m_g*udc
            # ---------------- buffer: voltage loop (block udc_buffer_ctrl)
            refb_f += ts/tau_b_ref*(Vb_ref/udc_nom - refb_f)
            eb = refb_f - Vb_pu
            Pb = kp_bu*eb; ub = Pb + ki_bu*ts*eb + I_bu
            ub_sat = max(-lim_bu, min(lim_bu, ub)); I_bu = ub_sat - Pb
            i_dc_ref = ub_sat
            # ripple loop: derivative observer of udc_pu, quadrature pair at 2f, dq at 2 theta, vector PI
            x_new = x_o + v_o*ts + ts*ktheta*(udc_pu - x_o); v_new = v_o + ts*komega*(udc_pu - x_o)
            x_o, v_o = x_new, v_new
            al = v_o/w
            ps_y = b_ps*ps_y1 + al - a_ps*ps_u1; ps_u1 = al; ps_y1 = ps_y
            be = -ps_y
            c2, s2_ = math.cos(2*theta), math.sin(2*theta)
            d_det = al*c2 + be*s2_; q_det = -al*s2_ + be*c2
            en = 1.0 if (enable_apd and t >= t_apd) else 0.0
            ead = 0.0 - en*d_det; eaq = 0.0 - en*q_det
            Id_a += ki_apd*ts*ead; Iq_a += ki_apd*ts*eaq
            ud_a = kp_apd*ead + Id_a; uq_a = kp_apd*eaq + Iq_a
            maga = math.hypot(ud_a, uq_a)
            if maga > lim_apd:
                ud_a *= lim_apd/maga; uq_a *= lim_apd/maga
                Id_a *= lim_apd/maga; Iq_a *= lim_apd/maga
            # dq -> alphabeta at 2 theta: the model takes the BETA output as i_ac_buffer_ref (alpha is terminated),
            # i.e. the applied vector lags the detected one by 90 deg (it compensates the DC-link capacitor integrator)
            i_ac_ref = ud_a*s2_ + uq_a*c2
            i_b_ref = i_dc_ref + i_ac_ref
            # buffer current PI with the feed-forward udc_pu (block idc_buffer_ctrl: error = i - i_ref, plant gain < 0)
            ei = ib_pu - i_b_ref
            Pi_ = kp_bi*ei; ui = Pi_ + ki_bi*ts*ei + I_bi
            ui_sat = max(-lim_bi, min(lim_bi, ui)); I_bi = ui_sat - Pi_
            m_b_next = max(-lim_bi, min(lim_bi, ui_sat + udc_pu))
            if k > 0:
                v_conv, m_b = v_conv_next, m_b_next           # one-step computation delay (applied at the next step)
            else:
                v_conv, m_b = v_conv_next, m_b_next
        # ---------------- plant (forward Euler at dt)
        di_g = (v_conv - v_g - Rt*i_g)/Lt
        i_dc_bridge = v_conv*i_g/max(udc, 50.0)              # power balance of the grid bridge (inverter convention)
        dudc = (-i_dc_bridge + i_src - i_b)/Cdc
        di_b = (udc - m_b*V_b - Rb*i_b)/Lb
        dV_b = m_b*i_b/Cb
        i_g += dt*di_g; udc += dt*dudc; i_b += dt*di_b; V_b += dt*dV_b
        if k % log_every == 0:
            for key, val in (('t', t), ('i_g', i_g), ('udc', udc), ('i_b', i_b), ('V_b', V_b), ('i_src', i_src),
                             ('i_ref', i_ref_amp), ('d', d_det), ('q', q_det), ('i_ac_ref', i_ac_ref), ('ud', ud_a), ('uq', uq_a), ('m_b', m_b),
                             ('clip', float(clip)), ('m_g', m_g)):
                log[key][k_log] = val
            k_log += 1
    for key in log:
        log[key] = log[key][:k_log]
    return log


def thd(x, t, f0, nh=40):
    """THD (up to harmonic nh) and the amplitude of the harmonics of x over an integer number of periods."""
    T = 1/f0; n_per = int(np.floor((t[-1] - t[0])/T)); dt = t[1] - t[0]
    N = int(round(n_per*T/dt)); xs = x[-N:]
    X = np.fft.rfft(xs)/N*2; fr = np.fft.rfftfreq(N, dt)
    amp = [abs(X[np.argmin(np.abs(fr - h*f0))]) for h in range(1, nh + 1)]
    return math.sqrt(sum(a**2 for a in amp[1:]))/amp[0], np.array(amp), fr, np.abs(X)


if '--no-sim' not in sys.argv:
    print('-' * 100)
    print('averaged simulation (dt 10 us, control at ts, ideal PLL, no switching), ripple loop enabled at %.2f s' % t_apd)
    log = simulate(True)
    t = log['t']
    def win(t0, t1):
        return (t >= t0) & (t < t1)
    w1, w2 = win(0.30, 0.50), win(1.05, 1.25)
    for name, wsel in (('before the decoupling (0.3-0.5 s)', w1), ('with the decoupling (1.05-1.25 s)', w2)):
        udc_w = log['udc'][wsel]; ib_w = log['i_b'][wsel]; vb_w = log['V_b'][wsel]
        th, amp, _, _ = thd(log['i_g'][wsel], t[wsel], f_nom)
        print(f'  {name}: udc {udc_w.mean():.0f} V mean, ripple {(udc_w.max() - udc_w.min())/2:.1f} V amplitude ({(udc_w.max() - udc_w.min())/2/udc_nom*100:.2f} %); '
              f'buffer {vb_w.mean():.0f} V, swing {vb_w.max() - vb_w.min():.0f} V pk-pk, current {np.abs(ib_w).max():.0f} A peak; grid current {amp[0]:.0f} A peak, THD {th*100:.2f} %, '
              f'3rd {amp[2]/amp[0]*100:.2f} %, 5th {amp[4]/amp[0]*100:.2f} %')
    # settling of the ripple after the enable: envelope of the udc ripple per period
    per = int(round(0.01/(t[1] - t[0])))
    env_t = []; env_a = []
    for k0 in range(np.searchsorted(t, 0.45), len(t) - per, per):
        seg = log['udc'][k0:k0 + per]; env_t.append(t[k0]); env_a.append((seg.max() - seg.min())/2)
    env_t = np.array(env_t); env_a = np.array(env_a)
    a0 = env_a[env_t < t_apd].mean(); a_end = env_a[-5:].mean()
    k10 = np.where((env_a < a_end + 0.1*(a0 - a_end)) & (env_t > t_apd))[0]
    t10 = env_t[k10[0]] - t_apd if len(k10) else float('nan')
    print(f'  udc ripple amplitude {a0:.1f} V before, {a_end:.2f} V at the end: 90 % removed {t10*1e3:.0f} ms after the enable')
    for name, wsel in (('before', w1), ('with the decoupling', w2)):
        print(f'  {name}: current controller at the voltage limit u_lim for {log["clip"][wsel].mean()*100:.1f} % of the time, |m| max {np.abs(log["m_g"][wsel]).max():.3f}')
    ud_end = log['ud'][-1]; uq_end = log['uq'][-1]
    print(f'  ripple loop output at the end: |i_ac_ref| = {math.hypot(ud_end, uq_end):.3f} pu = {math.hypot(ud_end, uq_end)*ib_bez:.0f} A (expected {P_load/udc_nom:.0f} A), m_b {log["m_b"][w2].min():.2f}..{log["m_b"][w2].max():.2f}')
    log0 = simulate(False, t_end=0.6)
    th0, amp0, fr0, X0 = thd(log0['i_g'][(log0['t'] >= 0.4) & (log0['t'] < 0.6)], log0['t'][(log0['t'] >= 0.4) & (log0['t'] < 0.6)], f_nom)

    # ----- figures of the averaged simulation (not in the note rev. 01): only with --sim-figures
if '--no-sim' not in sys.argv and '--sim-figures' in sys.argv:
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, log['udc'], 'k', lw=0.6, label='udc'); ax[0].plot(t, log['V_b'], 'C0', lw=0.6, label='buffer voltage')
    ax[0].axhline(udc_nom, color='0.6', lw=0.6, ls='--'); ax[0].axhline(Vb_ref, color='C0', lw=0.6, ls='--')
    ax[0].set_ylabel('[V]'); ax[0].legend(loc='lower right'); ax[0].set_title('averaged simulation: DC source ramp to %.0f kW in 0.25 s, ripple loop enabled at %.1f s' % (P_load/1e3, t_apd), fontsize=9)
    ax[1].plot(t, log['i_b'], 'C1', lw=0.5, label='buffer current (into the ripple port)'); ax[1].plot(t, log['i_src'], 'k', lw=0.8, label='DC source current (into the DC link)')
    ax[1].set_ylabel('[A]'); ax[1].legend(loc='upper right')
    ax[2].plot(t, log['i_g'], 'C2', lw=0.4, label='grid current (from the AFE)'); ax[2].plot(t, log['i_ref']*ibez, 'k', lw=0.8, label='amplitude reference I*')
    ax[2].set_ylabel('[A]'); ax[2].set_xlabel('t [s]'); ax[2].legend(loc='upper right')
    fig.tight_layout(); savefig(fig, 'single_phase_afe_sim_overview')

    fig, ax = plt.subplots(2, 3, figsize=(13, 6))
    for col, (t0, t1, title) in enumerate([(0.44, 0.48, 'before the decoupling'), (0.50, 0.54, 'just after the enable'), (1.20, 1.24, 'steady state with the decoupling')]):
        ws = win(t0, t1)
        ax[0, col].plot(t[ws], log['udc'][ws], 'k', lw=0.8); ax[0, col].set_title(title, fontsize=9); ax[0, col].set_ylabel('udc [V]')
        ax[1, col].plot(t[ws], log['i_b'][ws], 'C1', lw=0.8, label='buffer current'); ax[1, col].plot(t[ws], log['i_g'][ws], 'C2', lw=0.8, label='grid current')
        ax[1, col].set_ylabel('[A]'); ax[1, col].set_xlabel('t [s]')
    ax[1, 0].legend(loc='lower left', fontsize=8)
    fig.tight_layout(); savefig(fig, 'single_phase_afe_sim_zoom')

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    th1, amp1, _, _ = thd(log['i_g'][w1], t[w1], f_nom); th2, amp2, _, _ = thd(log['i_g'][w2], t[w2], f_nom)
    h = np.arange(2, 16)
    ax[0].bar(h - 0.2, amp1[1:15]/amp1[0]*100, 0.4, label=f'before: THD {th1*100:.1f} %', color='0.3')
    ax[0].bar(h + 0.2, amp2[1:15]/amp2[0]*100, 0.4, label=f'with decoupling: THD {th2*100:.1f} %', color='C2')
    ax[0].set_xlabel('harmonic'); ax[0].set_ylabel('% of the fundamental'); ax[0].legend(); ax[0].set_title('grid current harmonics (averaged model, 2-15)', fontsize=9)
    ax[1].plot(env_t, env_a, 'k.-', lw=0.8); ax[1].axvline(t_apd, color='C3', lw=0.8)
    ax[1].set_xlabel('t [s]'); ax[1].set_ylabel('udc ripple amplitude [V]'); ax[1].set_title('100 Hz ripple of udc per period', fontsize=9)
    fig.tight_layout(); savefig(fig, 'single_phase_afe_sim_thd_ripple')

    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    ws = win(0.45, 1.25)
    ax[0].plot(t[ws], log['d'][ws], 'C0', lw=0.6, label='d'); ax[0].plot(t[ws], log['q'][ws], 'C1', lw=0.6, label='q')
    ax[0].set_ylabel('detected ripple [pu]'); ax[0].legend(); ax[0].set_title('ripple loop: detected dq components of the udc ripple and PI outputs', fontsize=9)
    ax[1].plot(t[ws], log['ud'][ws]*ib_bez, 'C0', lw=0.8, label='ud (A)'); ax[1].plot(t[ws], log['uq'][ws]*ib_bez, 'C1', lw=0.8, label='uq (A)')
    ax[1].plot(t[ws], np.hypot(log['ud'][ws], log['uq'][ws])*ib_bez, 'k', lw=0.8, label='|i_ac ref| (A)')
    ax[1].set_ylabel('[A]'); ax[1].set_xlabel('t [s]'); ax[1].legend()
    fig.tight_layout(); savefig(fig, 'single_phase_afe_sim_ripple_loop')

# ----- figure: the power pulsation and the ideal buffer waveforms (for the note), at the operating point of the
#       simulations (the DC source injects P_load; the AFE delivers it to the grid at unity power factor)
tt = np.linspace(0, 0.04, 2000)
# u = U cos(wt), i = I cos(wt): p = U I cos^2(wt) = P (1 + cos(2wt)); the part p - P is taken from the buffer
P_fig = P_load
p = P_fig*(1 + np.cos(2*w*tt)); e_b = P_fig/(2*w)*np.sin(2*w*tt)
vb = np.sqrt(Vb_ref**2 - 2*e_b/Cb); ib = -P_fig*np.cos(2*w*tt)/udc_nom   # i_b positive from the DC link into the port
fig, ax = plt.subplots(4, 1, figsize=(W_FULL, 4.9), sharex=True)
ax[0].plot(tt*1e3, np.cos(w*tt), color=INK)
ax[0].set_ylabel('$u_{ab}/U = i/I$'); ax[0].set_ylim(-1.25, 1.25)
ax[1].plot(tt*1e3, p/1e3, color=INK, label='instantaneous power $p$')
ax[1].axhline(P_fig/1e3, color=REF, lw=0.8, ls='--', label='mean $P$')
ax[1].set_ylabel('[kW]'); ax[1].set_ylim(-30, 720); ax[1].legend(loc='upper right', ncol=2)
ax[2].plot(tt*1e3, ib, color=INK)
ax[2].set_ylabel('$i_\\mathrm{b}$ [A]')
ax[3].plot(tt*1e3, vb, color=INK)
ax[3].axhline(Vb_ref, color=REF, lw=0.8, ls='--')
ax[3].set_ylabel('$u_\\mathrm{b}$ [V]'); ax[3].set_xlabel('t [ms]')
ax[3].set_xlim(0, 40)
for a, lab in zip(ax, ('(a)', '(b)', '(c)', '(d)')):
    a.text(0.005, 0.95, lab, transform=a.transAxes, va='top', ha='left', fontsize=8, fontweight='bold',
           bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85))
fig.align_ylabels(ax)
fig.tight_layout(h_pad=0.3); savefig(fig, 'single_phase_afe_power_pulsation')
print('figures written to', FIG)
