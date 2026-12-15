"""
Clamp heatsink -- copper plate between the heatsink and the device (Section 7 of the note).
The finite-difference model of the note with a copper plate on the loaded face: the model is that of the note
../../clamp_heatsink_600mm (module chs600_model.py), which has the plate and its contact conductance towards the
aluminium; with the uniform h of the note and no plate it gives the resistances and the step response of
clamp_heatsink_fd.py. Added here: the heat capacities (step response), a contact conductance that differs under
the device (plate pressed by the clamp only) and the analytical spreading resistance of a layered plate.
 1. Checks of the plate in the model and of the series solution.
 2. Steady state against the flow, with and without the plate (reference plate: the whole face, 5 mm,
    contact conductance 20 kW/m2K); analytical chain with the layered plate.
 3. At 139 m3/h: size of the plate, contact, thickness, copper grade, module joints, convection model.
 4. Step response with the plate at 70, 139 and 279 m3/h, four-cell Foster fit, Cauer ladder, example with
    the device of clamp_heatsink_networks.py.
 5. Only with the option --slow (about five minutes more): mesh of the model with the plate.
Writes networks_plate.json (as networks.json) and ../figures/rth_plate.dat, plate_profile_y.dat,
zth_plate.dat, zth_plate_networks.dat.
Run:  python clamp_heatsink_plate.py [--slow]   (NumPy, SciPy; about two minutes; reads networks.json and
../figures/rth_sweep.dat, zth_fd.dat). Resistances in K/W, "avg" and "max": contact-area average and centre,
on the face that carries the device (top face of the copper when there is a plate).
"""
import json, os, sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import jn_zeros, j0, j1
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'clamp_heatsink_600mm', 'py'))
import chs600_model as m                      # conduction model with the copper plate
import clamp_heatsink_analytic as an
import clamp_heatsink_fd as fd
import clamp_heatsink_networks as nw

T_CU = 0.005                                  # plate thickness [m]
NZC = 5                                       # layers of the copper plate (1 mm: step response within 1 % from 50 ms)
K_CU, RHO_CU, CP_CU = m.k_cu, 8940.0, 385.0   # Cu-ETP: 390 W/(m K), kg/m3, J/(kg K)
H_C = 2.0e4                                   # copper-aluminium contact conductance, reference [W/(m2 K)]
SEC = m.Section(Nf=an.Nf, L=an.L)
XD = an.L/2                                   # device axis along the channels
VS = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10]   # channel velocities of the results table [m/s]
FLOWS, REFS = nw.FLOWS, nw.REFS
pc = lambda x, x0: f"{(x/x0 - 1)*100:+5.1f} %"
def tp(x, x0):
    """Change in per cent, written as in the tables of the note."""
    v = int(round((x/x0 - 1)*100))
    return "0\\,\\%" if v == 0 else f"{v:+d}\\,\\%".replace('-', '$-$')

def build(lx=an.L, mcols=20, tcu=T_CU, hc=H_C, press=None, hj=np.inf, **kw):
    """Heatsink of the note with one device; copper plate lx long (centred on the device) covering mcols fin
    columns on each side of the axis (18: the central modules, 207 mm; more: the whole width, 225 mm).
    lx=None: no plate. press=(hc_in, r_in): contact conductance hc_in inside the radius r_in around the device
    axis instead of hc (plate pressed by the clamp only). kw: kcu, kal and the mesh of chs600_model.Model."""
    plate = None if lx is None else dict(x0=XD - lx/2, lp=lx, m=mcols)
    kw.setdefault('Nzc', NZC)
    mod = m.Model(SEC, discs=((XD, 1.0),), plate=plate, tcu=tcu, hc=hc, hj=hj, half=True, **kw)
    if press is not None and plate is not None:
        hc_in, r_in = press; sub = 8; cov = mod.cov; f = np.zeros(cov.shape)
        for ix in range(mod.Nx):                                  # share of each cell inside the radius r_in
            xs = mod.xe[ix] + (np.arange(sub) + 0.5)*mod.dx/sub - XD
            for iy in range(mod.Ny):
                ys = mod.ye[iy] + (np.arange(sub) + 0.5)*mod.wy[iy]/sub
                X, Y = np.meshgrid(xs, ys); f[ix, iy] = np.mean(X**2 + Y**2 <= r_in**2)
        A = (mod.dx*mod.wy[None, :]*np.ones((mod.Nx, 1)))[cov]
        g = lambda h: 1/((mod.dzc/2)/(mod.kcu*A) + 1/(h*A) + (mod.dz/2)/(mod.kal*A))
        dg = g(f[cov]*hc_in + (1 - f[cov])*hc) - g(hc)            # change of the copper-aluminium links
        i, j = mod.icu[:, :, -1][cov], mod.itp[:, :, 0][cov]
        mod.K = (mod.K + sp.coo_matrix((np.r_[dg, dg, -dg, -dg], (np.r_[i, j, i, j], np.r_[i, j, j, i])),
                                       shape=mod.K.shape)).tocsr()
    return mod

def width(mod):
    """Width of the plate across the fins [m]."""
    return 2*mod.wy[mod.cov.any(0)].sum()

def capacity(mod):
    """Heat capacity of each node of the half model [J/K]; the air nodes have none."""
    C = np.zeros(mod.N); dx, wy = mod.dx, mod.wy
    ts = np.where(np.isclose(wy, m.p), m.tf, m.tw)                # fin or side wall in the column
    Ns, Nzb = mod.isl.shape[2], mod.ibp.shape[2]
    C[mod.itp] = fd.rho*fd.cp*dx*wy[None, :, None]*mod.dz
    C[mod.isl] = fd.rho*fd.cp*dx*ts[None, :, None]*(m.Lf/Ns)
    C[mod.ibp] = fd.rho*fd.cp*dx*wy[None, :, None]*(m.tb/Nzb)
    cov = mod.cov
    if cov.any():
        C[mod.icu[cov]] = (RHO_CU*CP_CU*dx*wy[None, :]*np.ones((mod.Nx, 1)))[cov][:, None]*mod.dzc
    return C

def steady(mod, V, local=None):
    """R_avg, R_max [K/W] and the solution: uniform h of the note, or local='lam' / 'trans' (local h on the
    local air temperature, air heating up along the channels)."""
    Q = V*SEC.Aff
    r = mod.solve(Q, mode='inlet') if local is None else mod.solve(Q, regime=local)
    return r['discs'][0]['Ravg'], r['discs'][0]['Rmax'], r

def surface(mod, T):
    """Temperature of the face that carries the device: node value + half-cell correction."""
    return T[mod.top] + mod.q*(mod.dztop/2)/mod.ktop

def step(mod, V, decades=(-3, 5), spd=90):
    """Step response with the uniform h of the note: implicit Euler, constant dt inside each decade, as
    clamp_heatsink_fd.transient. Returns t, Z_avg, Z_max."""
    Q = V*SEC.Aff
    A, _ = mod.assemble(Q, m.h_teertstra(SEC, Q)*np.ones(mod.Nx), 'inlet')
    C = capacity(mod); Cd = sp.diags(C); fr = mod.frac[0]; Ac = mod.dx*mod.wy[None, :]*fr
    T = np.zeros(mod.N); t = 0.0; ts, Za, Zm = [], [], []
    for dec in range(*decades):
        dt = 10.0**dec/(spd/9); lu = spla.splu((Cd/dt + A).tocsc())
        for _ in range(spd):
            T = lu.solve(C*T/dt + mod.P); t += dt; Ts = surface(mod, T)
            ts.append(t); Za.append((Ts*Ac).sum()/Ac.sum()); Zm.append(Ts[fr > 0].max())
    return np.array(ts), np.array(Za), np.array(Zm)

def spreading_layers(heff, layers, nterms=4000):
    """Circular source (radius a, uniform flux) on a circular plate of radius rp made of layers, film
    coefficient heff on the back: spreading and conduction resistance at the centre and averaged over the
    source [K/W], without the film term 1/(heff Ap) (as lee_spreading of the analytical script, which is a
    closed-form approximation of the single layer). layers, from the source side: (thickness, conductivity)
    or ('contact', conductance). Series on the zeros of J1: each term is the flux of the mode divided by the
    admittance of the layers below it for that mode."""
    a, rp, Ap = an.a, an.rp, an.Ap
    lam = jn_zeros(1, nterms)/rp
    Y = np.full(nterms, float(heff)); r1d = 0.0
    for lay in layers[::-1]:
        if lay[0] == 'contact':
            Y = Y*lay[1]/(Y + lay[1]); r1d += 1/(lay[1]*Ap)
        else:
            t, k = lay; th = np.tanh(lam*t)
            Y = k*lam*(Y + k*lam*th)/(k*lam + Y*th); r1d += t/(k*Ap)
    theta = 2*a*j1(lam*a)/(np.pi*a**2*lam*rp**2*j0(lam*rp)**2)/Y      # modes of the face temperature
    return r1d + theta.sum(), r1d + (theta*2*j1(lam*a)/(lam*a)).sum()

def isothermal_plate(V, hc):
    """Resistance of an isothermal plate on the whole face, from the matrix of the model without the plate:
    the plate is a temperature that feeds every face cell through the contact and half a cell of aluminium."""
    base = build(lx=None); Q = V*SEC.Aff
    A, _ = base.assemble(Q, m.h_teertstra(SEC, Q)*np.ones(base.Nx), 'inlet')
    area = base.dx*base.wy[None, :]*np.ones((base.Nx, 1)); top = base.itp[:, :, 0].ravel()
    g = (1/(1/(hc*area) + (base.dz/2)/(base.kal*area))).ravel()
    rhs = np.zeros(base.N); rhs[top] = g
    T = spla.spsolve((A + sp.coo_matrix((g, (top, top)), shape=A.shape)).tocsc(), rhs)
    return 0.5/(g*(1 - T[top])).sum()             # the half model carries half a watt per watt

if __name__ == "__main__":
    fig = os.path.join(HERE, '..', 'figures')
    tab = np.genfromtxt(os.path.join(fig, 'rth_sweep.dat'), names=True)       # results of the note
    zfd = np.genfromtxt(os.path.join(fig, 'zth_fd.dat'), names=True)          # step responses of the note
    base, ref = build(lx=None), build()
    V0 = 4.0; b0, r0 = steady(base, V0), steady(ref, V0)
    mass = RHO_CU*an.L*width(ref)*T_CU

    print("1. checks")
    dev = max(max(abs(steady(base, V)[0]/tab['Rfdavg'][i] - 1), abs(steady(base, V)[1]/tab['Rfdmax'][i] - 1)) for i, V in enumerate(VS))
    print(f"    no plate: this model against the table of the note (clamp_heatsink_fd.py): within {dev*100:.3f} %; half model, "
          f"{base.N} unknowns, {ref.N} with the plate ({NZC} copper layers)")
    ts, Za, Zm = step(base, V0)
    dev = max(np.max(np.abs(np.interp(np.log(zfd['t']), np.log(ts), Z)/zfd[k] - 1)) for k, Z in (('Zavg4', Za), ('Zmax4', Zm)))
    print(f"    no plate: step response of this model at 139 m3/h against that of the note (zth_fd.dat, five digits): within {dev:.0e}")
    thin = steady(build(tcu=1e-7, hc=1e12), V0)
    print(f"    plate of no thickness with a perfect contact against no plate: {abs(thin[0]/b0[0] - 1):.1e}, {abs(thin[1]/b0[1] - 1):.1e}")
    for hc in (H_C, 5e3):
        iso = steady(build(hc=hc, kcu=1e9), V0); ind = isothermal_plate(V0, hc)
        print(f"    copper of very high conductivity, h_c = {hc/1e3:.0f} kW/m2K: {iso[1]:.6f} K/W; isothermal plate on the model "
              f"without the plate: {ind:.6f} K/W ({abs(iso[1]/ind - 1):.1e})")
    C = capacity(ref)
    print(f"    heat capacity: aluminium {2*capacity(base).sum():.0f} J/K, copper {2*(C.sum() - capacity(base).sum()):.0f} J/K "
          f"(= {RHO_CU*CP_CU*an.L*an.W*T_CU:.0f} J/K), plate {mass:.2f} kg")
    h0 = an.h_channel(V0)[0]; G0 = an.G_total(h0)[0]; lee = an.lee_spreading(G0/an.Ap)
    ser = [spreading_layers(G0/an.Ap, [(an.tb, an.k)], n) for n in (1000, 4000, 16000)]
    print(f"    series solution, single layer, 139 m3/h: centre {ser[1][0]:.5f}, average {ser[1][1]:.5f} K/W (1000 and 16000 terms: "
          f"{abs(ser[0][0]/ser[2][0] - 1):.1e}); closed form of the note {lee[0]:.5f}, {lee[1]:.5f} ({pc(lee[0], ser[1][0])}, {pc(lee[1], ser[1][1])})")

    print("2. steady state against the flow: no plate | plate 250 x 225 x 5 mm, h_c = 20 kW/m2K | h_c = 10 | soldered | analytical with plate")
    lay = lambda hc: [(T_CU, K_CU), ('contact', hc), (an.tb, an.k)]
    m10, msd = build(hc=1e4), build(hc=1e12)
    rows = []
    for V in VS:
        b, r, r10, rs = steady(base, V), steady(ref, V), steady(m10, V), steady(msd, V)
        G = an.G_total(an.h_channel(V)[0])[0]
        a0 = spreading_layers(G/an.Ap, [(an.tb, an.k)]); a1 = spreading_layers(G/an.Ap, lay(H_C))
        rows.append([V*SEC.Aff*3600, V, b[0], b[1], r[0], r[1], r10[1], rs[1], 1/G + a0[1], 1/G + a0[0], 1/G + a1[1], 1/G + a1[0]])
        print(f"    {rows[-1][0]:4.0f} & {V:.1f} & {b[0]:.4f} & {b[1]:.4f} & {r[0]:.4f} & {r[1]:.4f} & {tp(r[0], b[0])} & {tp(r[1], b[1])} "
              f"& {r10[1]:.4f} & {rs[1]:.4f} & {1/G + a1[0]:.4f} \\\\   | h_c 10 {pc(r10[1], b[1])}, soldered {pc(rs[1], b[1])} | analytical {1/G + a0[0]:.4f} -> {1/G + a1[0]:.4f} "
              f"({pc(1/G + a1[0], 1/G + a0[0])}; plate: {pc(1/G + a1[0], r[1])} on the FD value; no plate: {pc(1/G + a0[0], b[1])})")
    np.savetxt(os.path.join(fig, 'rth_plate.dat'), rows, fmt='%.6g',
               header='Q V R0avg R0max Rpavg Rpmax R10max Rsdmax An0avg An0max Anpavg Anpmax', comments='')
    rows = np.array(rows); G0 = an.G_total(an.h_channel(V0)[0])[0]; a1 = spreading_layers(G0/an.Ap, lay(H_C))
    print(f"    series solution with the plate, 139 m3/h: centre {a1[0]:.5f}, average {a1[1]:.5f} K/W, of which one-dimensional "
          f"{(T_CU/K_CU + 1/H_C + an.tb/an.k)/an.Ap*1e3:.2f} mK/W (copper {T_CU/K_CU/an.Ap*1e3:.2f}, contact {1/H_C/an.Ap*1e3:.2f})")
    print(f"    the plate lowers the resistance by {(rows[:, 3] - rows[:, 5]).min()*1e3:.1f} to {(rows[:, 3] - rows[:, 5]).max()*1e3:.1f} mK/W "
          f"(centre) and {(rows[:, 2] - rows[:, 4]).min()*1e3:.1f} to {(rows[:, 2] - rows[:, 4]).max()*1e3:.1f} mK/W (average)")
    for name, col, a, b, c, d in (('centre', 5, 0.057, 2.14, -0.93, 0.0067), ('average', 4, 0.049, 2.17, -0.94, 0.0047)):
        print(f"    {name}: fit of the note, {a} + {b} Q^{c}, minus {d*1e3:.1f} mK/W: within "
              f"{np.max(np.abs((a - d + b*rows[:, 0]**c)/rows[:, col] - 1))*100:.1f} % of the model with the plate")
    print("    design values with the plate (centre + 15 %), power for 60 K, against no plate:")
    for V in (2.0, 3.0, 4.0, 6.0, 8.0):
        b, r = steady(base, V), steady(ref, V)
        print(f"    {V*SEC.Aff*3600:4.0f} & {V:g} & {an.pressure_drop(V):.0f} & {b[1]:.3f} & {1.15*b[1]:.3f} & {r[1]:.3f} & {1.15*r[1]:.3f} \\\\"
              f"   | {60/(1.15*b[1]):.0f} W -> {60/(1.15*r[1]):.0f} W")

    print(f"3. at 139 m3/h (no plate {b0[0]:.4f} {b0[1]:.4f}; reference plate {r0[0]:.4f} {r0[1]:.4f}, {pc(r0[0], b0[0])} {pc(r0[1], b0[1])})")
    def line(name, mod, V=V0, **kw):
        r = steady(mod, V, **kw)
        print(f"    {name:46s} & {r[0]:.4f} & {r[1]:.4f} & {tp(r[1], b0[1])} \\\\   ({pc(r[0], b0[0])} avg, {pc(r[1], b0[1])} centre; "
              f"{pc(r[1], r0[1])} on the reference plate)")
        return r
    print("    size of the plate (h_c = 20 kW/m2K):")
    for lx, mc in ((0.110, 10), (0.150, 13), (0.200, 17), (0.250, 13), (0.150, 20), (0.240, 18), (0.250, 20)):
        mod = build(lx=lx, mcols=mc)
        line(f"{lx*1e3:.0f} x {width(mod)*1e3:.1f} mm, {RHO_CU*lx*width(mod)*T_CU:.2f} kg", mod)
    print("    contact conductance, whole face [kW/m2K]:")
    for hc in (2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 1e12):
        line(f"h_c = {hc/1e3:.0f}" if hc < 1e9 else "soldered", build(hc=hc))
    print("    plate pressed by the clamp only: h_c inside the radius a + t_cu = 55 mm | outside [kW/m2K]:")
    for hin, hout in ((4e4, 1e3), (4e4, 3e2), (4e4, 1e-6), (2e4, 1e3), (4e4, 2e4)):
        line(f"{hin/1e3:.0f} | {hout/1e3:.1f}", build(hc=hout, press=(hin, an.a + T_CU)))
    line("plate 110 x 115 mm, h_c = 40", build(lx=0.110, mcols=10, hc=4e4))
    print("    thickness (h_c = 20 kW/m2K):")
    for t in (0.002, 0.003, 0.005, 0.008, 0.010):
        line(f"{t*1e3:.0f} mm, {RHO_CU*an.L*an.W*t:.1f} kg", build(tcu=t))
    line("10 mm, h_c = 50", build(tcu=0.010, hc=5e4))
    line("Cu-DHP, k = 340 W/(m K)", build(kcu=340.0))
    line("aluminium plate 5 mm, k = 200 W/(m K)", build(kcu=200.0))
    print("    module joints [kW/m2K], centre: & no plate & plate & change")
    for hj in (5e4, 2e4, 1e4, 5e3):
        b = steady(build(lx=None, hj=hj), V0); r = steady(build(hj=hj), V0)
        print(f"    h_j = {hj/1e3:2.0f} & {b[1]:.4f} & {r[1]:.4f} & {tp(r[1], b[1])} \\\\   (centre; average {b[0]:.4f}, {r[0]:.4f}; no plate {pc(b[1], b0[1])} on the "
              f"monolithic value, plate {pc(r[1], r0[1])})")
    print("    convection model (local h, air heating up along the channels), centre: & no plate & plate & change")
    for V in (2.0, 4.0, 8.0):
        for loc in ('lam', 'trans'):
            if loc == 'trans' and SEC.Re(V*SEC.Aff) <= 2300: continue
            b, r, bu, ru = steady(base, V, loc), steady(ref, V, loc), steady(base, V), steady(ref, V)
            print(f"    {V*SEC.Aff*3600:4.0f} m3/h, {loc:5s} & {b[1]:.4f} & {r[1]:.4f} & {tp(r[1], b[1])} \\\\   (no plate {pc(b[1], bu[1])} on the uniform h, "
                  f"plate {pc(r[1], ru[1])})")
    print("    what the margin of 15 % covers with the plate (centre, against the reference plate value):")
    for name, kw, loc in (("local h laminar, joints 10", dict(hj=1e4), 'lam'), ("local h laminar, joints 5", dict(hj=5e3), 'lam'),
                          ("local h laminar, joints 10, h_c 10", dict(hj=1e4, hc=1e4), 'lam'), ("local h laminar, joints 5, h_c 10", dict(hj=5e3, hc=1e4), 'lam'),
                          ("uniform h, joints 5, h_c 10", dict(hj=5e3, hc=1e4), None), ("local h laminar, joints 20, h_c 5", dict(hj=2e4, hc=5e3), 'lam')):
        r = steady(build(**kw), V0, loc); print(f"    {name:38s}: {r[1]:.4f} ({pc(r[1], r0[1])})")
    # ---- profile across the fins through the device centre at 139 m3/h (figure): no plate and reference plate ----
    # face without the plate, its fin-root plane; with the plate: copper face, aluminium face under the contact, fin-root plane
    Tb, Tr = b0[2]['T'], r0[2]['T']; ix0 = base.Nx//2
    qz = (Tr[ref.icu[:, :, -1]] - Tr[ref.itp[:, :, 0]])/((ref.dzc/2)/ref.kcu + 1/ref.hc + (ref.dz/2)/ref.kal)   # flux through the contact
    d = np.column_stack([base.yc*1e3, b0[2]['Ts'][ix0], Tb[base.itp[:, :, -1]][ix0], r0[2]['Ts'][ix0],
                         (Tr[ref.itp[:, :, 0]] + qz*(ref.dz/2)/ref.kal)[ix0], Tr[ref.itp[:, :, -1]][ix0]])
    np.savetxt(os.path.join(fig, 'plate_profile_y.dat'), np.vstack([d[::-1]*np.r_[-1, np.ones(5)], d]), fmt='%.5g',   # half model, mirrored
               header='y T0surf T0root Tcu Tal Troot', comments='')
    print(f"    under the device centre, plate: face {r0[2]['Ts'][ix0, 0]*1e3:.1f}, copper lower layer {Tr[ref.icu[ix0, 0, -1]]*1e3:.1f}, aluminium "
          f"upper layer {Tr[ref.itp[ix0, 0, 0]]*1e3:.1f}, fin root {Tr[ref.itp[ix0, 0, -1]]*1e3:.1f} mK/W; no plate: face {b0[2]['Ts'][ix0, 0]*1e3:.1f}, "
          f"fin root {Tb[base.itp[ix0, 0, -1]]*1e3:.1f} mK/W; fin root at the plate edge y = 108 mm: {Tb[base.itp[ix0, -1, -1]]*1e3:.1f} -> {Tr[ref.itp[ix0, -1, -1]]*1e3:.1f} mK/W")
    qc = qz*ref.dx*ref.wy[None, :]; dc = qz[ix0, 0]/ref.hc; Ta = d[0, 4]; Tf = r0[2]['Ts'][ix0, 0]
    print(f"    from the face to the fin-root plane under the centre: copper {(Tf - Ta - dc)*1e3:.1f}, contact {dc*1e3:.1f}, aluminium "
          f"{(Ta - Tr[ref.itp[ix0, 0, -1]])*1e3:.1f} mK/W; no plate {(b0[2]['Ts'][ix0, 0] - Tb[base.itp[ix0, 0, -1]])*1e3:.1f} mK/W")
    print(f"    heat crossing the contact under the device footprint: {2*(qc*ref.frac[0]).sum()*100:.0f} % (plate), footprint = "
          f"{an.As/an.Ap*100:.0f} % of the face; contact drop at the centre {qc[ix0, 0]/(ref.dx*ref.wy[0])/ref.hc*1e3:.1f} mK/W")

    print("4. step response with the plate (250 x 225 x 5 mm, h_c = 20 kW/m2K)")
    fits, sets, worst = {}, {}, {}
    tq = np.logspace(-2, 4.5, 131); cols, data = ['t'], [tq]
    for V, Q in FLOWS.items():
        ts, Za, Zm = step(ref, float(V))
        for key, Z in (('Zavg', Za), ('Zmax', Zm)):
            R, tau, err = fd.foster_fit(ts, Z)
            mk = ts >= 0.05; Zf = nw.zth_foster(R, tau, ts)
            Rc, Cc = nw.foster_to_cauer(R, tau)
            for name, val in nw.checks(R, tau, Rc, Cc).items():
                worst[name] = (worst.get(name, True) and val) if name == 'positive' else max(worst.get(name, 0.0), val)
            fits[f"{V}_{key}"] = dict(t=ts, Z=Z, R=R, tau=tau)
            sets[f"Q{Q}_{REFS[key]}"] = dict(Q_m3h=Q, V_ch=float(V), reference=REFS[key], Rth_FD=float(Z[-1]),
                                             foster=dict(R=R.tolist(), tau=tau.tolist(), C=(tau/R).tolist()),
                                             cauer=dict(R=Rc.tolist(), C=Cc.tolist()))
            print(f"    {Q} m3/h {REFS[key]:7s}: R_i [mK/W] {np.round(R*1e3, 2)}, tau_i [s] {np.array([float(f'{x:.3g}') for x in tau])}, C_i [J/K] {np.round(tau/R)}; "
                  f"fit within {err*100:.1f} % of the local value, {np.max(np.abs(Zf - Z)[mk])/Z[-1]*100:.1f} % of the final value")
            data.append(np.interp(np.log(tq), np.log(ts), Z)); cols.append(key + V[0])
    e_cu = np.sqrt(K_CU*RHO_CU*CP_CU)                                 # effusivity of the copper
    for k in ('Zavg4', 'Zmax4'):                                     # no plate at 139 m3/h (note), for the comparison
        data.append(np.interp(np.log(tq), np.log(zfd['t']), zfd[k])); cols.append('N' + k[1:])
    np.savetxt(os.path.join(fig, 'zth_plate.dat'), np.column_stack(data), fmt='%.5g', header=' '.join(cols), comments='')
    print("    conversion checks, worst of the six sets:", {k: (v if k == 'positive' else f"{v:.1e}") for k, v in worst.items()})
    json.dump(dict(units=dict(R='K/W', tau='s', C='J/K'),
                   note='As networks.json, with a copper plate between the heatsink and the device; node 1 is the top face of '
                        'the copper under the device. Foster: cells R_i || C_i in series. Cauer: C[0] on that face, then R[0], '
                        'C[1], ..., R[-1] to the inlet air.',
                   plate=dict(length_m=an.L, width_m=an.W, thickness_m=T_CU, k=K_CU, rho=RHO_CU, cp=CP_CU, contact_conductance=H_C),
                   sets=sets), open(os.path.join(HERE, 'networks_plate.json'), 'w'), indent=1)
    print("    Foster table (R in mK/W, tau in s, C in J/K) and Cauer table (R in mK/W, C in J/K):")
    sig = lambda x: f"{x:#.3g}" if x < 100 else f"{x:.0f}"
    rnd_dev = 0.0; tt = np.logspace(np.log10(0.05), 4.5, 300)
    for Q in FLOWS.values():
        a, c = sets[f"Q{Q}_average"], sets[f"Q{Q}_centre"]
        print(f"    Q = {Q} m3/h")
        for k in range(4):
            print(f"      {k+1} & {a['foster']['R'][k]*1e3:.2f} & {sig(a['foster']['tau'][k])} & {a['foster']['C'][k]:.0f} & {c['foster']['R'][k]*1e3:.2f} & "
                  f"{sig(c['foster']['tau'][k])} & {c['foster']['C'][k]:.0f} \\\\      {k+1} & {a['cauer']['R'][k]*1e3:.2f} & {a['cauer']['C'][k]:.{1 if k < 3 else 0}f} & "
                  f"{c['cauer']['R'][k]*1e3:.2f} & {c['cauer']['C'][k]:.{1 if k < 3 else 0}f} \\\\")
        print(f"      sum R & {sum(a['foster']['R'])*1e3:.1f} & {sum(c['foster']['R'])*1e3:.1f};  Cauer sums & {sum(a['cauer']['R'])*1e3:.1f} & {sum(a['cauer']['C']):.0f} & "
              f"{sum(c['cauer']['R'])*1e3:.1f} & {sum(c['cauer']['C']):.0f} \\\\")
        for s in (a['cauer'], c['cauer']):               # table values (rounded) against the exact ladder
            Rr = np.round(np.array(s['R'])*1e3, 2)/1e3; Cr = np.r_[np.round(s['C'][:3], 1), np.round(s['C'][3], 0)]
            rnd_dev = max(rnd_dev, np.max(np.abs(nw.zth_ladder(Rr, Cr, tt)/nw.zth_ladder(np.array(s['R']), np.array(s['C']), tt) - 1)))
    print(f"    step response of the rounded table values against the exact ladders: within {rnd_dev*100:.2f} %")
    for ref_ in REFS.values():
        s = sets[f"Q139_{ref_}"]; Rc, Cc = np.array(s['cauer']['R']), np.array(s['cauer']['C'])
        print(f"    139 m3/h, {ref_}: R1+R2+R3 = {Rc[:3].sum()*1e3:.1f} mK/W, C1+C2+C3 = {Cc[:3].sum():.0f} J/K, sum C = {Cc.sum():.0f} J/K, "
              f"stored heat in steady state {np.sum(Cc*np.cumsum(Rc[::-1])[::-1]):.0f} J/W")
    T0 = r0[2]['T']
    print(f"    heat stored in steady state per watt, model: {2*(C*T0).sum():.0f} J/W (metal {2*C.sum():.0f} J/K)")
    for key, ref_ in REFS.items():                       # another flow: ladder of 139 m3/h with the last resistance changed
        s = sets[f"Q139_{ref_}"]
        for V, Q in FLOWS.items():
            f = fits[f"{V}_{key}"]; mk = f['t'] >= 0.05
            Rc, Cc = nw.ladder_for_flow(s['cauer']['R'], s['cauer']['C'], f['Z'][-1])
            Rf = np.r_[s['foster']['R'][:3], f['Z'][-1] - sum(s['foster']['R'][:3])]; tf = np.r_[s['foster']['tau'][:3], s['foster']['C'][3]*Rf[3]]
            print(f"    {ref_:7s} {Q:3d} m3/h: ladder of 139 m3/h with R4 = {Rc[-1]*1e3:.2f} mK/W: within "
                  f"{np.max(np.abs(nw.zth_ladder(Rc, Cc, f['t'][mk]) - f['Z'][mk]))/f['Z'][-1]*100:.1f} % of the final value; Foster cells 1-3 and C4 = "
                  f"{s['foster']['C'][3]:.0f} J/K of 139 m3/h with R4 = {Rf[3]*1e3:.2f} mK/W: within "
                  f"{np.max(np.abs(nw.zth_foster(Rf, tf, f['t'][mk]) - f['Z'][mk]))/f['Z'][-1]*100:.1f} %")
    print("    impedance at chosen times [mK/W], average and centre at 70, 139, 279 m3/h; change at 139 m3/h against no plate, average and centre:")
    for t in (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000):
        z = [np.interp(t, fits[f"{V}_{key}"]['t'], fits[f"{V}_{key}"]['Z'])*1e3 for V in FLOWS for key in REFS]
        z0 = [np.interp(np.log(t), np.log(zfd['t']), zfd[k])*1e3 for k in ('Zavg4', 'Zmax4')]
        print(f"      {t:g} & " + " & ".join(f"{x:.1f}" for x in z) + f" & {tp(z[2], z0[0])} & {tp(z[3], z0[1])} \\\\   no plate {z0[0]:.1f} {z0[1]:.1f}: "
              f"{pc(z[2], z0[0])} avg, {pc(z[3], z0[1])} centre")
    for key, ref_ in REFS.items():                       # change due to the plate along the time, 139 m3/h
        f = fits[f"4.0_{key}"]; mk = (f['t'] >= 0.1) & (f['t'] <= 3e4)
        ch = (f['Z'][mk]/np.interp(np.log(f['t'][mk]), np.log(zfd['t']), zfd[key + '4']) - 1)*100; tm = f['t'][mk]
        i, j = np.argmax(np.where(tm <= 10, ch, -np.inf)), np.argmin(np.where(tm >= 5, ch, np.inf))
        print(f"    {ref_:7s}: smallest gain {ch[i]:+.1f} % at {tm[i]:.1f} s, largest gain after 5 s {ch[j]:+.1f} % at {tm[j]:.0f} s, steady state {ch[-1]:+.1f} %")
    for t in (0.005, 0.01, 0.02, 0.05):
        zs = 2/(e_cu*an.As)*np.sqrt(t/np.pi); f = fits['4.0_Zmax']; s = sets['Q139_centre']['foster']
        print(f"    t = {t*1e3:2.0f} ms: semi-infinite copper {zs*1e3:.3f} mK/W, model {np.interp(t, f['t'], f['Z'])*1e3:.3f}, Foster network "
              f"{nw.zth_foster(s['R'], s['tau'], [t])[0]*1e3:.3f} mK/W")
    # ---- markers of the plot: both networks at 139 m3/h, centre, on alternate instants ----
    s = sets['Q139_centre']; tm = np.logspace(-1.25, 4.25, 23); even = np.arange(len(tm)) % 2 == 0
    np.savetxt(os.path.join(fig, 'zth_plate_networks.dat'),
               np.c_[tm, np.where(even, nw.zth_foster(s['foster']['R'], s['foster']['tau'], tm), np.nan),
                     np.where(even, np.nan, nw.zth_ladder(np.array(s['cauer']['R']), np.array(s['cauer']['C']), tm))],
               fmt='%.5g', header='t Foster Cauer', comments='')
    # ---- example of the note: device on the heatsink with the plate (139 m3/h, centre), power step ----
    s0 = json.load(open(os.path.join(HERE, 'networks.json')))['sets']['Q139_centre']
    te = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0])
    ex = lambda q, t=te: nw.chain_example(np.array(q['cauer']['R']), np.array(q['cauer']['C']), q['foster']['R'], q['foster']['tau'], t)
    (c0, _, t0_, zjc), (c1, f1, t1_, _) = ex(s0), ex(s)
    print(f"    example, heatsink with the plate behind the device ladder as Foster network against Cauer ladder: {np.max(np.abs(f1/c1 - 1)):.1e}")
    print("    example, junction rise in mK/W:  t [s] & chain without the plate & chain with the plate & change & sum with the plate & sum/chain")
    for i, ti in enumerate(te):
        print(f"      {ti:g} & {c0[i]*1e3:.1f} & {c1[i]*1e3:.1f} & {tp(c1[i], c0[i])} & {t1_[i]*1e3:.1f} & {t1_[i]/c1[i]:.2f} \\\\")
    e0, e1 = ex(s0, np.array([1e6]))[0][0], ex(s, np.array([1e6]))[0][0]
    print(f"    example, steady state: {e0*1e3:.1f} mK/W without the plate, {e1*1e3:.1f} mK/W with the plate ({pc(e1, e0)})")

    if '--slow' in sys.argv:
        print("5. mesh of the model with the plate at 139 m3/h")
        for kw in (dict(Nzc=10), dict(dx=0.0025), dict(Nz=14), dict(Ns=20), dict(Nzb=4), dict(Nzc=10, dx=0.0025, Nz=14, Ns=20, Nzb=4)):
            mod = build(**kw); r = steady(mod, V0)
            print(f"    steady state, {kw}: {mod.N} unknowns, avg {(r[0]/r0[0] - 1)*100:+.2f} %, centre {(r[1]/r0[1] - 1)*100:+.2f} %")
        tc = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
        t1, a1, m1 = step(ref, V0, decades=(-3, 1)); t2, a2, m2 = step(build(Nzc=10, Nz=28), V0, decades=(-3, 1))
        print("    step response with layers of 1 mm (copper) and 2 mm (aluminium) against 0.5 mm in both, t [s]:", tc.tolist())
        for name, z1, z2 in (('avg', a1, a2), ('centre', m1, m2)):
            print(f"    {name:6s}: " + " ".join(pc(x, y) for x, y in zip(np.interp(tc, t1, z1), np.interp(tc, t2, z2))))
        zs = 2/(e_cu*an.As)*np.sqrt(tc/np.pi)
        print("    0.5 mm layers against the semi-infinite copper, centre: " + " ".join(pc(x, y) for x, y in zip(np.interp(tc, t2, m2), zs)))
        t3, a3, m3 = step(build(lx=None, Nz=28), V0, decades=(-3, 1))
        print(f"    plate against no plate, 0.5 mm layers in both, centre: " + " ".join(pc(x, y) for x, y in zip(np.interp(tc, t2, m2), np.interp(tc, t3, m3)))
              + f";  ratio of the effusivities {pc(np.sqrt(an.k*fd.rho*fd.cp), e_cu)}")
        f = fits['4.0_Zmax']; t9, a9, m9 = step(ref, V0, spd=900); mk = f['t'] >= 0.05
        print(f"    step response with 90 against 900 steps per decade, t >= 50 ms, centre: within "
              f"{np.max(np.abs(f['Z'][mk]/np.interp(f['t'][mk], t9, m9) - 1))*100:.2f} %")
