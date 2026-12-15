"""
Clamp heatsink -- Foster and Cauer networks of the transient thermal impedance heatsink-to-inlet-air.
Reads the four-cell Foster fits of the finite-difference step responses (foster.json, written by
clamp_heatsink_fd.py), converts each set to the Cauer ladder with the same impedance (continued-fraction
expansion of the admittance, as foster_to_cauer() of the note
research/power_semiconductor_devices/thermal/foster_to_cauer), checks the conversion and writes
networks.json (both networks, full precision) and ../figures/zth_networks.dat (markers of the Z_th plot).
It also checks the ladder for another flow (only the last resistance changes) and computes the example of
the note: junction temperature of a device on the heatsink, chain of ladders against sum of step responses,
with the heatsink behind the device ladder either as Cauer ladder or as Foster network (same result).
Run:  python clamp_heatsink_networks.py   (NumPy only, about a second)
Units: R in K/W, tau in s, C in J/K.
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FLOWS = {'2.0': 70, '4.0': 139, '8.0': 279}          # channel velocity [m/s] -> flow [m3/h]
REFS = {'Zavg': 'average', 'Zmax': 'centre'}         # contact-area average, contact-area centre

def foster_to_cauer(R, tau):
    """Ladder with the impedance Z(s) = sum_i R_i/(1 + s tau_i): Cc[0] on the contact face, then Rc[0],
    Cc[1], ..., and Rc[-1] to the inlet air. Z = N/D as polynomials in descending powers of s; each pass
    removes from the admittance its pole at infinity (s Cc) and from the remaining impedance its value at
    infinity (Rc): both are ratios of leading coefficients."""
    n = len(R); D = np.array([1.0]); N = np.zeros(1)
    for ti in tau:
        D = np.polymul(D, [ti, 1.0])
    for k in range(n):
        term = np.array([R[k]])
        for j in range(n):
            if j != k: term = np.polymul(term, [tau[j], 1.0])
        N = np.polyadd(N, term)
    num, den, Rc, Cc = D, N, [], []                  # admittance Y = num/den
    for _ in range(n):
        C = num[0]/den[0]
        rem = np.polysub(num, np.polymul([C, 0.0], den))[1:]        # Y - s C
        Rk = den[0]/rem[0]
        num, den = rem, np.polysub(den, Rk*rem)[1:]                 # 1/(Y - s C) - R, inverted
        Rc.append(Rk); Cc.append(C)
    return np.array(Rc), np.array(Cc)

def ladder_modes(Rc, Cc):
    """Eigenvalues and eigenvectors of the ladder equations C dT/dt = -G T + e1 P (last resistance on a
    fixed temperature), in the symmetric form M = C^-1/2 G C^-1/2."""
    n = len(Rc); G = np.zeros((n, n))
    for k in range(n):
        G[k, k] += 1/Rc[k]
        if k + 1 < n:
            G[k+1, k+1] += 1/Rc[k]; G[k, k+1] -= 1/Rc[k]; G[k+1, k] -= 1/Rc[k]
    s = 1/np.sqrt(Cc)
    return np.linalg.eigh(s[:, None]*G*s[None, :])

def cauer_to_foster(Rc, Cc):
    """Foster parameters of a ladder (inverse transformation), shortest time constant first."""
    lam, Q = ladder_modes(Rc, Cc)
    R = Q[0, :]**2/(Cc[0]*lam); o = np.argsort(1/lam)
    return R[o], 1/lam[o]

def zth_foster(R, tau, t):
    return (np.asarray(R)*-np.expm1(-np.asarray(t, float)[:, None]/np.asarray(tau))).sum(1)

def zth_ladder(Rc, Cc, t):
    """Step response of the first node of the ladder, from its own equations (not through the Foster set)."""
    lam, Q = ladder_modes(Rc, Cc)
    return (Q[0, :]**2/(Cc[0]*lam)*-np.expm1(-np.outer(t, lam))).sum(1)

def air_step_ladder(Rc, Cc, t):
    """Temperature of the first node for a unit step of the inlet-air temperature (the source behind the last
    resistance) with no power: what a Foster network cannot give, its face would follow the air at once."""
    lam, Q = ladder_modes(Rc, Cc)
    return (Q[0, :]/np.sqrt(Cc[0])*Q[-1, :]/(np.sqrt(Cc[-1])*Rc[-1]*lam)*-np.expm1(-np.outer(t, lam))).sum(1)

def ladder_for_flow(Rc, Cc, Rth):
    """Ladder for another flow: same elements, last resistance from the steady-state resistance Rth."""
    Rc = np.array(Rc, float); Rc[-1] = Rth - Rc[:-1].sum()
    return Rc, np.array(Cc, float)

def checks(R, tau, Rc, Cc):
    """Quantities that the conversion must preserve (relative errors) and positivity of the elements."""
    theta = np.cumsum(Rc[::-1])[::-1]                # resistance from node k to the inlet air
    Rf, tf = cauer_to_foster(Rc, Cc); o = np.argsort(tau); t = np.logspace(-3, 5, 401)
    return dict(positive=bool((Rc > 0).all() and (Cc > 0).all()),
                sumR=abs(Rc.sum()/R.sum() - 1), C1=abs(Cc[0]*np.sum(R/tau) - 1),
                moment=abs(np.sum(Cc*theta**2)/np.sum(R*tau) - 1),
                roundtrip=max(np.max(np.abs(Rf/R[o] - 1)), np.max(np.abs(tf/tau[o] - 1))),
                step=np.max(np.abs(zth_ladder(Rc, Cc, t)/zth_foster(R, tau, t) - 1)))

# ---- example of the note: a press-pack thyristor on the heatsink, power step ----
# Foster table junction-to-case, double-side cooled, of the 1.8 kV thyristor of the foster_to_cauer note;
# cooled on one side only: the ladder with R x 2 and C / 2 (junction capacitance whole), the other side left out
DEV_R, DEV_TAU = [3.587e-3, 0.838e-3, 0.505e-3, 0.069e-3], [0.4299, 0.0405, 0.0028, 0.0005]
R_CH = 2.0e-3                                        # contact case-heatsink, single-side cooled [K/W]

def chain_step(Rd, Cd, Rch, kind, A, B, t):
    """Junction temperature rise per watt for a power step: device ladder (Rd, Cd), contact resistance Rch and
    the heatsink as kind = 'cauer' (A, B = Rc, Cc: capacitances to the reference) or 'foster' (A, B = R, tau:
    cells R_i || C_i in a string, capacitances between consecutive nodes), last element on the inlet air.
    The case node has no capacitance: the last device resistance and the contact are one resistance.
    Modes of G v = lam C v through the Cholesky factor of the capacitance matrix."""
    nd, nh = len(Rd), len(A); n = nd + nh
    G, C = np.zeros((n, n)), np.zeros((n, n))
    def two_port(M, i, j, val):                      # element between nodes i and j (j = n: reference)
        M[i, i] += val
        if j < n: M[j, j] += val; M[i, j] -= val; M[j, i] -= val
    for i in range(nd):
        two_port(C, i, n, Cd[i]); two_port(G, i, i + 1, 1/(Rd[i] + (Rch if i == nd - 1 else 0.0)))
    for i in range(nh):
        two_port(G, nd + i, nd + i + 1, 1/A[i])
        two_port(C, nd + i, n if kind == 'cauer' else nd + i + 1, B[i] if kind == 'cauer' else B[i]/A[i])
    Li = np.linalg.inv(np.linalg.cholesky(C))
    lam, U = np.linalg.eigh(Li @ G @ Li.T); V = Li.T @ U
    return (V[0, :]**2/lam*-np.expm1(-np.outer(t, lam))).sum(1)

def chain_example(Rc, Cc, R, tau, t):
    """Device of the example on the heatsink, power step: junction rise per watt with (1) the chain device
    ladder - contact - heatsink ladder, (2) the same chain with the heatsink as Foster network, (3) the sum of
    the step responses Z(j-c) + R(c-h) + Z(h-a); (4) Z(j-c) alone, single-side cooled."""
    Rd, Cd = foster_to_cauer(DEV_R, DEV_TAU)
    Rd, Cd = 2*Rd, np.r_[Cd[0], Cd[1:]/2]
    zjc = zth_ladder(Rd, Cd, t)
    return (chain_step(Rd, Cd, R_CH, 'cauer', Rc, Cc, t), chain_step(Rd, Cd, R_CH, 'foster', R, tau, t),
            zjc + R_CH + zth_foster(R, tau, t), zjc)

if __name__ == "__main__":
    fits = json.load(open(os.path.join(HERE, 'foster.json')))
    fd = np.genfromtxt(os.path.join(HERE, '..', 'figures', 'zth_fd.dat'), names=True)   # FD step responses
    sets, worst = {}, {}
    for V, Q in FLOWS.items():
        for key, ref in REFS.items():
            R, tau = np.array(fits[f"{V}_{key}"]['R']), np.array(fits[f"{V}_{key}"]['tau'])
            Rc, Cc = foster_to_cauer(R, tau)
            for name, val in checks(R, tau, Rc, Cc).items():
                worst[name] = (worst.get(name, True) and val) if name == 'positive' else max(worst.get(name, 0.0), val)
            sets[f"Q{Q}_{ref}"] = dict(Q_m3h=Q, V_ch=float(V), reference=ref, Rth_FD=float(fd[key + V[0]][-1]),
                                       foster=dict(R=R.tolist(), tau=tau.tolist(), C=(tau/R).tolist()),
                                       cauer=dict(R=Rc.tolist(), C=Cc.tolist()))
    print("conversion checks, worst of the six sets:", {k: (v if k == 'positive' else f"{v:.1e}") for k, v in worst.items()})
    json.dump(dict(units=dict(R='K/W', tau='s', C='J/K'),
                   note='Foster: cells R_i || C_i in series, Z(t) = sum R_i (1 - exp(-t/tau_i)). Cauer: C[0] on '
                        'the contact face, then R[0], C[1], ..., R[-1] to the inlet air.', sets=sets),
              open(os.path.join(HERE, 'networks.json'), 'w'), indent=1)
    # ---- table of the note: Cauer ladders (R in mK/W, C in J/K), sums, rounding ----
    rnd_dev = 0.0; t = np.logspace(np.log10(0.05), 4.5, 300)
    for Q in FLOWS.values():
        a, c = sets[f"Q{Q}_average"]['cauer'], sets[f"Q{Q}_centre"]['cauer']
        print(f"Q = {Q} m3/h")
        for k in range(4):
            print(f"  {k+1} & {a['R'][k]*1e3:.2f} & {a['C'][k]:.{1 if k < 3 else 0}f} & {c['R'][k]*1e3:.2f} & {c['C'][k]:.{1 if k < 3 else 0}f} \\\\")
        print(f"  sum & {sum(a['R'])*1e3:.1f} & {sum(a['C']):.0f} & {sum(c['R'])*1e3:.1f} & {sum(c['C']):.0f} \\\\")
        for s in (a, c):                             # table values (rounded) against the exact ladder
            Rr = np.round(np.array(s['R'])*1e3, 2)/1e3; Cr = np.r_[np.round(s['C'][:3], 1), np.round(s['C'][3], 0)]
            rnd_dev = max(rnd_dev, np.max(np.abs(zth_ladder(Rr, Cr, t)/zth_ladder(np.array(s['R']), np.array(s['C']), t) - 1)))
    print(f"step response of the rounded table values against the exact ladders: within {rnd_dev*100:.2f} %")
    # ---- reading of the ladder (139 m3/h) ----
    for ref in REFS.values():
        s = sets[f"Q139_{ref}"]; Rc, Cc = np.array(s['cauer']['R']), np.array(s['cauer']['C'])
        theta = np.cumsum(Rc[::-1])[::-1]
        print(f"139 m3/h, {ref}: R1+R2+R3 = {Rc[:3].sum()*1e3:.1f} mK/W, C1+C2+C3 = {Cc[:3].sum():.0f} J/K, sum C = {Cc.sum():.0f} J/K, "
              f"stored heat in steady state sum C_k theta_k = {np.sum(Cc*theta):.0f} J/W, C1 = {Cc[0]:.1f} J/K, "
              f"Z(10 ms) = {zth_foster(s['foster']['R'], s['foster']['tau'], [0.01])[0]*1e3:.2f} mK/W")
    import clamp_heatsink_analytic as an          # convective resistance 1/G of the analytical model
    print("last resistance R4 of the ladders as a share of 1/G:", ", ".join(
        f"{sets[f'Q{Q}_{ref}']['cauer']['R'][3]*an.G_total(an.h_channel(float(V))[0])[0]:.2f}" for V, Q in FLOWS.items() for ref in REFS.values()))
    # ---- another flow: ladder of 139 m3/h with the last resistance changed, against the FD step responses ----
    m = fd['t'] >= 0.05
    for key, ref in REFS.items():
        s = sets[f"Q139_{ref}"]
        for V, Q in FLOWS.items():
            Z = fd[key + V[0]]; own = sets[f"Q{Q}_{ref}"]['cauer']
            Rc, Cc = ladder_for_flow(s['cauer']['R'], s['cauer']['C'], Z[-1])
            d1 = np.max(np.abs(zth_ladder(Rc, Cc, fd['t'][m]) - Z[m]))/Z[-1]
            d0 = np.max(np.abs(zth_ladder(np.array(own['R']), np.array(own['C']), fd['t'][m]) - Z[m]))/Z[-1]
            print(f"{ref:7s} {Q:3d} m3/h: ladder of 139 m3/h with R4 = {Rc[-1]*1e3:.2f} mK/W: within {d1*100:.1f} % of the final value "
                  f"(own ladder, R4 = {own['R'][-1]*1e3:.2f} mK/W: {d0*100:.1f} %)")
    # ---- markers of the Z_th plot: both networks at 139 m3/h, centre, on alternate instants ----
    s = sets['Q139_centre']; tq = np.logspace(-1.25, 4.25, 23)
    F = zth_foster(s['foster']['R'], s['foster']['tau'], tq)
    Cz = zth_ladder(np.array(s['cauer']['R']), np.array(s['cauer']['C']), tq)
    even = np.arange(len(tq)) % 2 == 0
    np.savetxt(os.path.join(HERE, '..', 'figures', 'zth_networks.dat'),
               np.c_[tq, np.where(even, F, np.nan), np.where(even, np.nan, Cz)], fmt='%.5g', header='t Foster Cauer', comments='')
    # ---- example: device on the heatsink (139 m3/h, centre), power step ----
    te = np.logspace(-3, 4, 141)
    chain, chain_f, total, zjc = chain_example(np.array(s['cauer']['R']), np.array(s['cauer']['C']), s['foster']['R'], s['foster']['tau'], te)
    print(f"example: heatsink behind the device ladder as Foster network against Cauer ladder, junction: {np.max(np.abs(chain_f/chain - 1)):.1e}")
    te = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0])
    chain, chain_f, total, zjc = chain_example(np.array(s['cauer']['R']), np.array(s['cauer']['C']), s['foster']['R'], s['foster']['tau'], te)
    print("example, junction rise in mK/W:  t [s]  Z(j-c)  Z(h-a)  sum  chain  sum/chain")
    for i, ti in enumerate(te):
        zha = total[i] - zjc[i] - R_CH
        print(f"  {ti:g} & {zjc[i]*1e3:.1f} & {zha*1e3:.1f} & {total[i]*1e3:.1f} & {chain[i]*1e3:.1f} & {total[i]/chain[i]:.2f} \\\\")
