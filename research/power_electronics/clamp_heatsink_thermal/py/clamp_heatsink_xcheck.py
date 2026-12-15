"""
Clamp heatsink -- cross-checks of Rev. 2 of the note (the tables of the note and the networks do not depend on
this script; it backs the statements of the sensitivity section and of the section on the use of the networks).
 1. Convection: the model of the note (uniform h referred to the inlet air, Teertstra et al.) against a model
    with the local h on the local bulk temperature of the air, which heats up along each channel. The second
    model is that of the note ../../clamp_heatsink_600mm (module chs600_model.py) run on this heatsink; with the
    uniform h it is an independent implementation of clamp_heatsink_fd.py and must give the same resistances.
 2. Module joints in both convection models.
 3. Clamp tie rods through the channels: the channels crossed by a rod carry no air, the others share the flow.
 4. Two devices, one per face: superposition with the temperature of the opposite face.
 5. Corrugated fins: gain when only the developing-flow term of the correlation increases.
 6. Step of the inlet-air temperature with no power: finite-difference model against the Cauer ladder.
 7. Networks below the fitted range (t < 50 ms) against the semi-infinite body.
 8. Only with the option --slow (about ten minutes more): mesh and time step of the finite-difference model.
Writes ../figures/rth_local.dat (points of the resistance plot).
Run:  python clamp_heatsink_xcheck.py [--slow]   (NumPy, SciPy; about two minutes; reads networks.json, written
by clamp_heatsink_networks.py). Resistances in K/W, "avg" and "max": contact-area average and centre.
"""
import json, os, sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'clamp_heatsink_600mm', 'py'))
import chs600_model as m                      # local h and air heating up along the channels
import clamp_heatsink_analytic as an
import clamp_heatsink_fd as fd
import clamp_heatsink_networks as nw

VS = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10]   # channel velocities of the results table [m/s]
pc = lambda x, x0: f"{(x/x0 - 1)*100:+5.1f} %"

def res(model, Q, **kw):
    """R_avg, R_max and position of the hottest point along the channels [mm from the device axis]."""
    d = model.solve(Q, **kw)['discs'][0]
    return d['Ravg'], d['Rmax'], (model.xc[d['imax'][0]] - an.L/2)*1e3

def res_blocked(model, Q, chans, **kw):
    """As res(), with the channels `chans` of the half model closed and the flow Q in the open ones."""
    sec = model.sec; nodes, ch, ix, area = conv = model.conv
    w = model.wch.copy(); w[list(chans)] = 0.0; n_open = 2*w.sum()
    model.conv = (nodes, ch, ix, np.where(np.isin(ch, list(chans)), 0.0, area))     # no exchange in the closed ones
    try:
        r = res(model, Q*sec.Nch/n_open, **kw)       # flow with the same channel velocity when all are open
    finally:
        model.conv = conv
    return r[:2] + (n_open,)

def dp_open(Q, n_open):
    """Pressure drop of the note with n_open channels carrying the flow Q [m3/s]."""
    sigma = an.sigma
    an.sigma = sigma*n_open/an.Nch
    try:
        return an.pressure_drop(Q/(n_open*an.b*an.Lf))
    finally:
        an.sigma = sigma

def h_corrugated(V, gain):
    """Correlation of the note with the developing-flow term multiplied by `gain` (energy-balance term unchanged)."""
    Res = V*an.b/an.nu_a*an.b/an.L
    nu_dev = gain*0.664*np.sqrt(Res)*an.Pr**(1/3)*np.sqrt(1 + 3.65/np.sqrt(Res))
    return ((Res*an.Pr/2)**-3 + nu_dev**-3)**(-1/3)*an.k_a/an.b

if __name__ == "__main__":
    sec = m.Section(Nf=an.Nf, L=an.L)
    assert abs(sec.W - an.W) < 1e-9 and abs(sec.Aff - an.Aff) < 1e-12
    mod = m.Model(sec, discs=((an.L/2, 1.0),), plate=None, half=True)
    tab = np.genfromtxt(os.path.join(HERE, '..', 'figures', 'rth_sweep.dat'), names=True)   # results of the note

    print("1. convection model: uniform h on the inlet air (note) / local h, air heating up (laminar; with transition)")
    print("    Q m3/h  Re_Dh |  uniform avg, max | local laminar avg, max, vs uniform, x_hot mm | with transition max, vs uniform")
    rows, dev = [], 0.0
    for i, V in enumerate(VS):
        Q = V*sec.Aff
        u, l, t = res(mod, Q, mode='inlet'), res(mod, Q, regime='lam'), res(mod, Q, regime='trans')
        dev = max(dev, abs(u[0]/tab['Rfdavg'][i] - 1), abs(u[1]/tab['Rfdmax'][i] - 1))
        turb = sec.Re(Q) > 2300
        rows.append([Q*3600, V, u[0], u[1], l[0], l[1], t[0] if turb else np.nan, t[1] if turb else np.nan])
        print(f"    {Q*3600:5.0f}  {sec.Re(Q):6.0f} |  {u[0]:.4f} {u[1]:.4f}  | {l[0]:.4f} {l[1]:.4f}  {pc(l[1], u[1])}  {l[2]:+5.1f} | "
              + (f"{t[1]:.4f}  {pc(t[1], u[1])}" if turb else "   (laminar)"))
    print(f"    uniform h: this implementation against the table of the note (clamp_heatsink_fd.py): within {dev*100:.3f} %")
    np.savetxt(os.path.join(HERE, '..', 'figures', 'rth_local.dat'), rows, fmt='%.6g',
               header='Q V Runiavg Runimax Rlamavg Rlammax Rtravg Rtrmax', comments='')
    print("    where the difference comes from (centre):  air heating up, parallel plates | + rectangular channel (factor "
          f"{sec.F_rect:.3f} on h)")
    F = sec.F_rect
    for V in (2.0, 4.0, 8.0):
        Q = V*sec.Aff; u = res(mod, Q, mode='inlet'); l = res(mod, Q, regime='lam')
        sec.F_rect = 1.0; lp = res(mod, Q, regime='lam'); sec.F_rect = F
        # isothermal channel between parallel plates: mean h on the inlet air from the local correlation
        mc = m.rho_a*V*m.b*m.cp_a/2                                   # per unit height and per wall
        h_in = mc*(1 - np.exp(-(m.h_lam(sec, V, mod.xe)/F*mod.dx).sum()/mc))/sec.L
        print(f"    {Q*3600:5.0f} m3/h: {pc(lp[1], u[1])} | {pc(l[1], u[1])};   isothermal channel, h on the inlet air: "
              f"local correlation {h_in:.2f}, correlation of the note {an.h_channel(V)[0]:.2f} W/m2K")

    print("2. module joints at 139 m3/h, centre, against the monolithic uniform-h value")
    Q = 4.0*sec.Aff; u0 = res(mod, Q, mode='inlet'); l0 = res(mod, Q, regime='lam')
    print(f"    monolithic: uniform {u0[1]:.4f}, local {l0[1]:.4f} ({pc(l0[1], u0[1])}); design value 1.15 x uniform = {1.15*u0[1]:.4f}"
          f" = local x {1.15*u0[1]/l0[1]:.3f}")
    for hj in (5e4, 3e4, 2.5e4, 2e4, 1.2e4, 1e4, 5e3):
        mj = m.Model(sec, discs=((an.L/2, 1.0),), plate=None, half=True, hj=hj)
        u, l = res(mj, Q, mode='inlet'), res(mj, Q, regime='lam')
        print(f"    h_j = {hj/1e3:4.1f} kW/m2K: uniform {u[1]:.4f} ({pc(u[1], u0[1])}), local {l[1]:.4f} ({pc(l[1], u0[1])})")

    print("3. tie rods: channels crossed by a rod closed, same total flow (uniform h; local h in brackets)")
    cases = (("rods at y = +-90 mm, 3 channels each", (15, 16, 17)), ("rods at y = +-90 mm, 4 channels each", (14, 15, 16, 17)),
             ("rods at x = +-90 mm on y = 0, 3 channels", (0, 1)))
    print("    channel centres of the half model [mm]:", np.round(np.arange(mod.Nch)*m.p*1e3, 1).tolist())
    for V in (2.0, 4.0, 8.0):
        Q = V*sec.Aff; u0 = res(mod, Q, mode='inlet'); l0 = res(mod, Q, regime='lam')
        for name, chans in cases:
            u = res_blocked(mod, Q, chans, mode='inlet'); l = res_blocked(mod, Q, chans, regime='lam')
            print(f"    {Q*3600:4.0f} m3/h, {name}: {u[2]:.0f}/37 open, V_ch x {an.Nch/u[2]:.2f}, avg {pc(u[0], u0[0])} "
                  f"({pc(l[0], l0[0])}), centre {pc(u[1], u0[1])} ({pc(l[1], l0[1])}), dp {pc(dp_open(Q, u[2]), an.pressure_drop(V))}")

    print("4. two devices, one per face (model of the note): own term + temperature of the opposite face")
    for V in (2.0, 3.0, 4.0, 6.0, 8.0):
        K, C, P, g = fd.build(an.h_channel(V)[0]); T, Ts, Ravg, Rmax = fd.steady(K, P, g)
        A = g['Acell']; To = T[g['ibp'][:, :, -1]]                    # outer layer of the second plate
        imax = np.unravel_index(np.argmax(np.where(A > 0, Ts, -np.inf)), Ts.shape)
        Mavg, Mmax = (To*A).sum()/A.sum(), To[imax]
        G = an.G_total(an.h_channel(V)[0])[0]                          # analytical: half heatsink per device
        print(f"    {V*an.Aff*3600:4.0f} m3/h: single {Ravg:.4f} {Rmax:.4f}, opposite face {Mavg:.4f} {Mmax:.4f}, per device "
              f"{Ravg + Mavg:.4f} {Rmax + Mmax:.4f} (x {(Ravg + Mavg)/Ravg:.2f} avg, x {(Rmax + Mmax)/Rmax:.2f} centre)")

    print("5. corrugated fins at 139 m3/h: developing-flow term of the correlation x 1.2 and x 1.4")
    h0 = an.h_channel(4.0)[0]; K, C, P, g = fd.build(h0); _, _, Ra0, Rm0 = fd.steady(K, P, g)
    for gain in (1.2, 1.4):
        h = h_corrugated(4.0, gain); K1, _, P1, g1 = fd.build(h); _, _, Ra, Rm = fd.steady(K1, P1, g1)
        K2, _, P2, g2 = fd.build(gain*h0); _, _, Rb, Rn = fd.steady(K2, P2, g2)
        print(f"    x {gain}: h on the inlet air {pc(h, h0)}, R avg {pc(Ra, Ra0)}, centre {pc(Rm, Rm0)}"
              f"   (whole h x {gain}: avg {pc(Rb, Ra0)}, centre {pc(Rn, Rm0)})")

    print("6. unit step of the inlet-air temperature, no power, 139 m3/h: face temperature, FD model and ladder")
    sets = json.load(open(os.path.join(HERE, 'networks.json')))['sets']
    Gg, A = g['Gg'], g['Acell']; Cd = sp.diags(C); T = np.zeros(len(C)); t = 0.0; ts, Fa, Fm = [], [], []
    T0 = spla.spsolve(K.tocsc(), P); imax = np.unravel_index(np.argmax(np.where(A > 0, fd.surface(T0, g), -np.inf)), A.shape)
    heat = [np.sum(np.array(sets[f"Q139_{r}"]['cauer']['C'])*np.cumsum(sets[f"Q139_{r}"]['cauer']['R'][::-1])[::-1]) for r in ('average', 'centre')]
    print(f"    heat stored in steady state per watt: FD model {(C*T0).sum():.0f} J/W (metal {C.sum():.0f} J/K at {(C*T0).sum()/C.sum()*1e3:.1f} mK/W), "
          f"ladders {heat[0]:.0f} and {heat[1]:.0f} J/W")
    for dec in range(-2, 5):                                           # implicit Euler, 90 steps per decade
        dt = 10.0**dec/10; lu = spla.splu((Cd/dt + K).tocsc())
        for _ in range(90):
            T = lu.solve(C*T/dt + Gg); t += dt; Tf = T[g['itp'][:, :, 0]]
            ts.append(t); Fa.append((Tf*A).sum()/A.sum()); Fm.append(Tf[imax])
    ts = np.array(ts)
    for ref, Zfd in (('average', np.array(Fa)), ('centre', np.array(Fm))):
        s = sets[f"Q139_{ref}"]; y = nw.air_step_ladder(np.array(s['cauer']['R']), np.array(s['cauer']['C']), ts)
        i = np.argmax(np.abs(y - Zfd)); tau4 = s['foster']['tau'][3]
        print(f"    {ref:7s}: largest difference ladder - FD {(y - Zfd)[i]*100:+.1f} % of the step at t = {ts[i]:.0f} s; "
              + ", ".join(f"{tt} s: FD {np.interp(tt, ts, Zfd):.3f} ladder {np.interp(tt, ts, y):.3f} exp(tau4) {1 - np.exp(-tt/tau4):.3f}"
                          for tt in (30, 100, 300, 1000)))

    print("7. networks below the fitted range against the semi-infinite body, 2/(k A_s) sqrt(alpha t/pi)")
    for tt in (1e-3, 1e-2, 5e-2):
        zs = 2/(an.k*an.As)*np.sqrt(fd.alpha*tt/np.pi)
        r = [nw.zth_foster(s['foster']['R'], s['foster']['tau'], [tt])[0]/zs for s in sets.values()]
        print(f"    t = {tt*1e3:4.0f} ms: semi-infinite body {zs*1e3:.3f} mK/W, networks {min(r)*100:.0f} to {max(r)*100:.0f} % of it")

    if '--slow' in sys.argv:
        print("8. finite-difference model at 139 m3/h: mesh and time step")
        for kw in (dict(Nx=100), dict(Nz=14), dict(Ns=20), dict(Nzb=4), dict(Nx=100, Nz=14, Ns=20, Nzb=4)):
            K1, _, P1, g1 = fd.build(h0, **kw); _, _, Ra, Rm = fd.steady(K1, P1, g1)
            print(f"    steady state, {kw}: {g1['N']} unknowns, avg {(Ra/Ra0 - 1)*100:+.2f} %, centre {(Rm/Rm0 - 1)*100:+.2f} %")
        tq = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
        zs = 2/(an.k*an.As)*np.sqrt(fd.alpha*tq/np.pi)
        t7, a7, m7 = fd.transient(K, C, P, g, decades=(-3, 0))
        K1, C1, P1, g1 = fd.build(h0, Nz=28); t28, a28, m28 = fd.transient(K1, C1, P1, g1, decades=(-3, 0))
        print("    step response with layers of 0.5 mm in the loaded plate instead of 2 mm, t [s]:", tq.tolist())
        for name, z7, z28 in (('avg', a7, a28), ('centre', m7, m28)):
            c, f = np.interp(tq, t7, z7), np.interp(tq, t28, z28)
            print(f"    {name:6s}: 2 mm against 0.5 mm " + " ".join(pc(x, y) for x, y in zip(c, f))
                  + ";  0.5 mm against the semi-infinite body " + " ".join(pc(x, y) for x, y in zip(f, zs)))
        ts9, a9, m9 = fd.transient(K, C, P, g, spd=900); ts1, a1, m1 = fd.transient(K, C, P, g)
        mk = ts1 >= 0.05
        print(f"    step response with 90 against 900 steps per decade, t >= 50 ms: avg within "
              f"{np.max(np.abs(a1[mk]/np.interp(ts1[mk], ts9, a9) - 1))*100:.2f} %, centre within "
              f"{np.max(np.abs(m1[mk]/np.interp(ts1[mk], ts9, m9) - 1))*100:.2f} %")
