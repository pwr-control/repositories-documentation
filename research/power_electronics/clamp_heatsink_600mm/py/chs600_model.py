"""
Clamp heatsink in PADA profile "G" with the air heating up along the channels -- model library.

Section of profile G as in ../clamp_heatsink_thermal (two 14 mm plates joined by internal fins 1.6 mm
thick at a 5.75 mm pitch, closed channels 4.15 x 63 mm), any number of fins and any length; discs
(press-pack devices, contact face 100 mm) centred across the width on one face, optionally on a copper
plate screwed to the heatsink.

- Local heat transfer coefficient h(x) in the channels, referred to the local bulk temperature of the air:
  laminar, simultaneously developing flow between parallel plates (Stephan, in Shah & London 1978) scaled
  to the fully developed value of the rectangular channel; transition 2300 < Re < 1e4 and turbulent flow
  after Gnielinski (VDI Heat Atlas). Cell values are averages of the correlation over the cell.
- 3-D finite-difference conduction model: heated plate (x, y, z), fins and side walls (x, s), second
  plate (x, y, z), copper plate (x, y, z) with a contact conductance towards the aluminium.
- Air: one node per channel per cell along x; energy balance with the inflow from the upstream cell
  (all channels carry the same flow); the wall-to-air heat flow uses the mean of the cell inlet and outlet
  air temperatures.  mode='inlet' keeps the air at the inlet temperature everywhere instead (h referred to
  the inlet air, as in clamp_heatsink_thermal).
- half=True models the half y >= 0 only (symmetry plane in the middle of the central channel, which
  carries half the flow of a channel); results are the same as for the whole heatsink.
Temperatures are rises above the inlet air per watt dissipated in the whole heatsink [K/W].
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ---- profile G section [m] (from clamp_heatsink_thermal, Tab. 1) ----
tb, tf, b, Hs = 0.014, 0.0016, 0.00415, 0.091   # plate, fin, channel width, height
tw = 0.006925                                   # side wall; end module = tw + b/2 = 9.0 mm
Lf = Hs - 2*tb                                  # fin length plate to plate, 63 mm
p = tf + b                                      # fin pitch 5.75 mm; module G8715 = 2p = 11.5 mm
Ds = 0.100; a = Ds/2; As = np.pi*a**2           # press-pack contact face

# ---- materials ----
k_al = 200.0                                    # EN AW-6060 [W/(m K)]
k_cu = 390.0                                    # Cu-ETP [W/(m K)]
rho_a, cp_a, k_a, nu_a, Pr = 1.127, 1007.0, 0.0271, 1.70e-5, 0.71   # air at 40 degC


class Section:
    """Profile G heatsink with Nf internal fins (Nf + 1 channels), length L along the channels."""
    def __init__(self, Nf=40, L=0.600):
        self.Nf, self.Nch, self.L = Nf, Nf + 1, L
        self.W = Nf*tf + (Nf + 1)*b + 2*tw         # 248 mm for Nf = 40, 225 mm for Nf = 36
        self.Aff = self.Nch*b*Lf                   # free flow area
        self.sigma = self.Aff/(self.W*Hs)
        self.Dh = 2*b*Lf/(b + Lf)                  # rectangular channel, 7.79 mm
        al = b/Lf
        # fully developed Nu, uniform wall temperature: rectangular duct / parallel plates (Shah & London)
        self.NuT_rect = 7.541*(1 - 2.610*al + 4.970*al**2 - 5.119*al**3 + 2.702*al**4 - 0.548*al**5)
        self.F_rect = (self.NuT_rect/self.Dh)/(7.541/(2*b))     # h_rect/h_plates, fully developed
        self.fRe = 24*(1 - 1.3553*al + 1.9467*al**2 - 1.7012*al**3 + 0.9564*al**4 - 0.2537*al**5)
        self.Dle = (2/3 + 11/24*al*(2 - al))*self.Dh            # laminar-equivalent diameter (Jones)

    def V(self, Q):        # channel velocity [m/s], Q in m3/s
        return Q/self.Aff

    def Re(self, Q):       # Reynolds number on the hydraulic diameter of the channel
        return self.V(Q)*self.Dh/nu_a


# ---------------------------------------------------------------- heat transfer coefficient
def _xNu_lam(x, V):
    """x * Nu_m(x) = integral of the local Nu from the inlet: laminar simultaneously developing flow
    between parallel plates (spacing b, D = 2b), uniform wall temperature, Stephan's correlation."""
    D = 2*b; Re = V*D/nu_a
    xs = np.maximum(x, 1e-12)/(D*Re*Pr)
    Num = 7.55 + 0.024*xs**-1.14/(1 + 0.0358*Pr**0.17*xs**-0.64)
    return np.where(x > 0, x*Num, 0.0)

def h_lam(sec, V, xe):
    """Cell-averaged laminar h [W/(m2 K)] on cells with edges xe (distance from the channel inlet)."""
    S = _xNu_lam(xe, V)
    return sec.F_rect*k_a/(2*b)*np.diff(S)/np.diff(xe)

def Nu_gnielinski(Re):
    xi = (1.8*np.log10(Re) - 1.5)**-2
    return xi/8*Re*Pr/(1 + 12.7*np.sqrt(xi/8)*(Pr**(2/3) - 1))

def h_turb(sec, Re, xe):
    """Cell-averaged turbulent h, Gnielinski with the entrance factor 1 + (D/x)^(2/3) of the mean."""
    D = sec.Dh; S = xe + D**(2/3)*np.cbrt(xe)
    return Nu_gnielinski(Re)*k_a/D*np.diff(S)/np.diff(xe)

def h_cells(sec, Q, xe, regime='trans'):
    """Cell-averaged h along the channel at flow Q [m3/s].
    regime 'lam': laminar correlation at any Re (lower bound of h);
    regime 'trans': Gnielinski, laminar below Re = 2300, interpolation up to 1e4, turbulent above."""
    Re = sec.Re(Q)
    if regime == 'lam' or Re <= 2300:
        return h_lam(sec, sec.V(Q), xe)
    if Re >= 1e4:
        return h_turb(sec, Re, xe)
    g = (Re - 2300)/(1e4 - 2300)
    return (1 - g)*h_lam(sec, 2300*nu_a/sec.Dh, xe) + g*h_turb(sec, 1e4, xe)

def h_teertstra(sec, Q):
    """Mean h referred to the inlet air (Teertstra, Yovanovich, Culham 1999), as in clamp_heatsink_thermal."""
    V = sec.V(Q); Res = V*b/nu_a*b/sec.L
    Nu = ((Res*Pr/2)**-3 + (0.664*np.sqrt(Res)*Pr**(1/3)*np.sqrt(1 + 3.65/np.sqrt(Res)))**-3)**(-1/3)
    return Nu*k_a/b


# ---------------------------------------------------------------- pressure drop
def dp_lam(sec, Q):
    """Laminar developing flow in the rectangular channel (Shah & London) + contraction and expansion
    (as in clamp_heatsink_thermal): lower bound when Re > 2300."""
    V = sec.V(Q); Re = V*sec.Dh/nu_a; xp = sec.L/(sec.Dh*Re)
    fapp = (3.44/np.sqrt(xp) + (sec.fRe + 0.674/(4*xp) - 3.44/np.sqrt(xp))/(1 + 2.9e-5/xp**2))/Re
    s2 = 1 - sec.sigma**2
    return 0.5*rho_a*V**2*(4*fapp*sec.L/sec.Dh + 0.42*s2 + s2**2)

def dp_turb(sec, Q):
    """Turbulent flow: Blasius friction factor on the laminar-equivalent Reynolds number of the flat
    rectangular channel (Jones 1976), same contraction and expansion losses: upper bound."""
    V = sec.V(Q); Re = V*sec.Dle/nu_a
    f = 0.0791*Re**-0.25
    s2 = 1 - sec.sigma**2
    return 0.5*rho_a*V**2*(4*f*sec.L/sec.Dh + 0.42*s2 + s2**2)


# ---------------------------------------------------------------- finite-difference model
class Model:
    """Conduction network of one geometry; solve(Q, ...) adds convection and air for one flow.

    discs : list of (x_centre, power share) along the channels, discs centred across the width; the
            shares are normalised to 1 W in total.
    plate : None or dict(x0=, lp=, m=): copper plate from x0 to x0 + lp along the channels, covering
            the 2m fin columns closest to the axis (width 2 m p), thickness tcu.
    hc    : copper-aluminium contact conductance [W/(m2 K)];  hj: module joint conductance (inf: none).
    kal, kcu : conductivity of the aluminium and of the copper [W/(m K)].
    """
    def __init__(self, sec, discs=((0.100, 1.0),), plate=None, tcu=0.005, hc=2e4, hj=np.inf,
                 kal=k_al, kcu=k_cu, dx=0.005, Nz=7, Ns=10, Nzb=2, Nzc=2, half=True, sub=8):
        self.sec, self.plate, self.hc, self.kcu, self.half = sec, plate, hc, kcu, half
        k_al = kal
        L, Nf = sec.L, sec.Nf
        Nx = int(round(L/dx)); dx = L/Nx
        # columns of the whole section: side wall + half channel, Nf fin columns, half channel + side wall
        wy = np.array([tw + b/2] + [p]*Nf + [tw + b/2])
        ts = np.array([tw] + [tf]*Nf + [tw])                     # solid in the column (wall or fin)
        chL = np.r_[-1, np.arange(Nf), Nf]                       # channel in the left part of the column
        chR = np.r_[0, np.arange(1, Nf + 1), -1]                 # channel in the right part
        jcol = np.arange(Nf + 1)                                 # joint after column iy: every two fins
        joint = (jcol >= 2) & (jcol <= Nf - 2) & (jcol % 2 == 0)
        wch = np.ones(Nf + 1)                                    # flow share of each channel
        ye = np.r_[0, np.cumsum(wy)] - sec.W/2
        if half:                                                 # keep y >= 0
            c0 = (Nf + 2)//2; off = c0 - 1
            wy, ts, ye, joint = wy[c0:], ts[c0:], ye[c0:], joint[c0:]
            chL, chR = chL[c0:] - off, np.where(chR[c0:] >= 0, chR[c0:] - off, -1)
            wch = wch[off:]; wch[0] = 0.5
        Ny, Nch = len(wy), len(wch)
        self.wch, self.Nch = wch, Nch
        xe = np.arange(Nx + 1)*dx
        dz, ds, dzb, dzc = tb/Nz, Lf/Ns, tb/Nzb, tcu/Nzc
        self.Nx, self.Ny, self.dx, self.wy, self.xe, self.ye = Nx, Ny, dx, wy, xe, ye
        self.xc, self.yc = 0.5*(xe[:-1] + xe[1:]), 0.5*(ye[:-1] + ye[1:])
        self.dz, self.dzc = dz, dzc
        cov = np.zeros((Nx, Ny), bool)
        if plate is not None:
            i0, i1 = int(round(plate['x0']/dx)), int(round((plate['x0'] + plate['lp'])/dx))
            cov[i0:i1] = np.abs(self.yc) < plate['m']*p        # the 2m fin columns around the axis
        self.cov = cov
        # ---- node numbering ----
        isf = np.nonzero(ts == tf)[0]; isw = np.nonzero(ts == tw)[0]     # fin and wall columns
        n = 0
        itp = n + np.arange(Nx*Ny*Nz).reshape(Nx, Ny, Nz); n += itp.size          # z = 0: contact face
        isl = n + np.arange(Nx*Ny*Ns).reshape(Nx, Ny, Ns); n += isl.size          # fins/walls, s = 0 at the heated plate
        ibp = n + np.arange(Nx*Ny*Nzb).reshape(Nx, Ny, Nzb); n += ibp.size        # z = 0: channel side
        icu = -np.ones((Nx, Ny, Nzc), int)
        icu[cov] = n + np.arange(cov.sum()*Nzc).reshape(-1, Nzc); n += cov.sum()*Nzc   # z = 0: disc side
        iar = n + np.arange(Nx*Nch).reshape(Nx, Nch); n += iar.size
        self.itp, self.isl, self.ibp, self.icu, self.iar, self.N = itp, isl, ibp, icu, iar, n
        I, J, V = [], [], []
        def link(i, j, g):
            I.append(np.ravel(i)); J.append(np.ravel(j)); V.append(np.ravel(np.broadcast_to(g, np.shape(i))))
        WY = wy[None, :, None]
        # ---- aluminium plates (3-D) ----
        for idx, dzz in ((itp, dz), (ibp, dzb)):
            link(idx[:-1], idx[1:], k_al*WY*dzz/dx)                                   # along x
            g = k_al*dx*dzz/(0.5*(wy[:-1] + wy[1:]))                                  # across y
            g = np.broadcast_to(g[None, :, None], (Nx, Ny - 1, idx.shape[2])).copy()
            if np.isfinite(hj):        # module joints (the two joints with the end modules are omitted)
                jy = np.nonzero(joint[:Ny - 1])[0]
                g[:, jy, :] = 1/(1/g[:, jy, :] + 1/(hj*dx*dzz))
            link(idx[:, :-1], idx[:, 1:], g)
            link(idx[:, :, :-1], idx[:, :, 1:], k_al*dx*WY/dzz)                       # across z
        # ---- fins and side walls (2-D: x, s) ----
        T_ = ts[None, :, None]
        link(isl[:-1], isl[1:], k_al*T_*ds/dx)
        link(isl[:, :, :-1], isl[:, :, 1:], k_al*dx*T_/ds)
        link(isl[:, :, 0], itp[:, :, Nz - 1], 1/((dz/2)/(k_al*dx*wy) + (ds/2)/(k_al*dx*ts)))
        link(isl[:, :, Ns - 1], ibp[:, :, 0], 1/((dzb/2)/(k_al*dx*wy) + (ds/2)/(k_al*dx*ts)))
        # ---- copper plate ----
        if cov.any():
            ONE = np.ones((Nx, 1))
            for iz in range(Nzc):
                c = icu[:, :, iz]
                mx = cov[:-1] & cov[1:]; link(c[:-1][mx], c[1:][mx], (kcu*wy[None, :]*dzc/dx*ONE[1:])[mx])
                my = cov[:, :-1] & cov[:, 1:]
                link(c[:, :-1][my], c[:, 1:][my], (kcu*dx*dzc/(0.5*(wy[:-1] + wy[1:]))*ONE)[my])
                if iz + 1 < Nzc:
                    link(c[cov], icu[:, :, iz + 1][cov], (kcu*dx*wy[None, :]*ONE)[cov]/dzc)
            A = (dx*wy[None, :]*ONE)[cov]
            link(icu[:, :, Nzc - 1][cov], itp[:, :, 0][cov], 1/((dzc/2)/(kcu*A) + 1/(hc*A) + (dz/2)/(k_al*A)))
        I, J, V = np.concatenate(I), np.concatenate(J), np.concatenate(V)
        self.K = sp.coo_matrix((np.r_[V, V, -V, -V], (np.r_[I, J, I, J], np.r_[I, J, J, I])), shape=(n, n)).tocsr()
        # ---- wall-to-air pairs: node, channel, x cell, area ----
        cn, cc, cx, ca = [], [], [], []
        X = np.arange(Nx)[:, None]
        def conv(nodes, ch, area):
            nodes = np.asarray(nodes); cn.append(nodes.ravel())
            cc.append(np.broadcast_to(ch, nodes.shape).ravel())
            cx.append(np.broadcast_to(X if nodes.ndim == 2 else X[..., None], nodes.shape).ravel())
            ca.append(np.broadcast_to(area, nodes.shape).ravel())
        for iy in range(Ny):
            for ch in (chL[iy], chR[iy]):
                if ch < 0: continue
                conv(itp[:, iy:iy + 1, Nz - 1], ch, dx*b/2)        # channel wall of the heated plate
                conv(ibp[:, iy:iy + 1, 0], ch, dx*b/2)             # channel wall of the second plate
                conv(isl[:, iy, :], ch, dx*ds)                     # face of the fin or side wall
        self.conv = tuple(np.concatenate(v) for v in (cn, cc, cx, ca))
        # ---- sources: discs centred across the width ----
        top = np.where(cov, icu[:, :, 0], itp[:, :, 0])
        self.top = top
        self.kal = k_al; self.ktop = np.where(cov, kcu, k_al); self.dztop = np.where(cov, dzc, dz)
        shares = np.array([s for _, s in discs], float); shares = shares/shares.sum()
        self.frac = []; P = np.zeros(n)
        for (xd, _), sh in zip(discs, shares):
            fr = np.zeros((Nx, Ny))
            for ix in np.nonzero(np.abs(self.xc - xd) < a + dx)[0]:
                xs = xe[ix] + (np.arange(sub) + 0.5)*dx/sub
                for iy in range(Ny):
                    ys = ye[iy] + (np.arange(sub) + 0.5)*wy[iy]/sub
                    Xs, Ys = np.meshgrid(xs, ys)
                    fr[ix, iy] = np.mean((Xs - xd)**2 + Ys**2 <= a**2)
            if sh > 0 and cov[fr > 0].any() and not cov[fr > 0].all():
                raise ValueError("copper plate covers a dissipating disc only in part")
            Ac = dx*wy[None, :]*fr
            P[top[fr > 0]] += sh*Ac[fr > 0]/Ac.sum()*(0.5 if half else 1.0)
            self.frac.append(fr)
        self.P = P
        self.q = P[top]/(dx*wy[None, :])                     # heat flux per watt into the top cells

    def assemble(self, Q, h, mode='advect'):
        """System matrix for flow Q [m3/s] (whole heatsink) and cell values h [W/(m2 K)] along x."""
        nodes, ch, ix, area = self.conv
        g = h[ix]*area
        N, iar = self.N, self.iar
        mcp = rho_a*Q/self.sec.Nch*cp_a*self.wch             # heat capacity flow of each channel [W/K]
        rows, cols, vals = [nodes], [nodes], [g]
        a_out = iar[ix, ch]
        if mode == 'advect':
            up = ix > 0; a_in = iar[ix[up] - 1, ch[up]]
            rows += [nodes, nodes[up], a_out, a_out, a_out[up]]
            cols += [a_out, a_in, nodes, a_out, a_in]
            vals += [-g/2, -g[up]/2, -g, g/2, g[up]/2]
            M = np.broadcast_to(mcp, iar.shape)
            rows += [iar.ravel(), iar[1:].ravel()]; cols += [iar.ravel(), iar[:-1].ravel()]
            vals += [M.ravel(), -M[1:].ravel()]
        else:                                                # air at the inlet temperature everywhere
            ar = iar.ravel(); rows.append(ar); cols.append(ar); vals.append(np.ones(ar.size))
        A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
        return (self.K + A).tocsc(), mcp

    def solve(self, Q, regime='trans', mode='advect', h=None):
        """Steady state per watt. Returns a dict with the face temperature under the discs and the air."""
        if h is None:
            h = h_teertstra(self.sec, Q)*np.ones(self.Nx) if mode == 'inlet' else h_cells(self.sec, Q, self.xe, regime)
        A, mcp = self.assemble(Q, h, mode)
        lu = spla.splu(A, permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True))
        T = lu.solve(self.P)
        Ts = T[self.top] + self.q*(self.dztop/2)/self.ktop   # face temperature: node + half-cell correction
        res = dict(T=T, Ts=Ts, h=h, mcp=mcp, discs=[])
        for fr in self.frac:
            Ac = self.dx*self.wy[None, :]*fr
            Tm = np.where(fr > 0, Ts, -np.inf)
            res['discs'].append(dict(Rmax=Tm.max(), Ravg=(Ts*Ac).sum()/Ac.sum(),
                                     imax=np.unravel_index(np.argmax(Tm), Ts.shape)))
        Ta = T[self.iar]
        res['Ta'] = Ta
        res['Ta_mix'] = (Ta*self.wch).sum(1)/self.wch.sum()   # mixed-mean air temperature along x
        res['balance'] = (mcp*Ta[-1]).sum()*(2 if self.half else 1) if mode == 'advect' else np.nan   # = 1 W
        return res
