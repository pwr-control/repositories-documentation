#!/usr/bin/env python3
"""Finite element example of the note on synchronous reluctance motors.

One pole of a motor of the 7.5 kW size (4 poles, 36 slots, 3 flux barriers per pole), invented for the note:
two-dimensional magnetostatic field with the saturation of the steel, triangles of the first order, sinusoidal
currents imposed in the slots, the rotor turned step by step on a sliding circle in the middle of the air gap.
Rotor and stator are not skewed. Two versions of the rotor: with empty barriers, and with the barriers filled with
a bonded ferrite (remanence 0.28 T).

    python3 synrm_fem.py [--figures ../figures] [--jobs 4] [--check]

writes voltage.dat, flux_lines_d.pdf, flux_lines_q.pdf and values_fem.tex, in about one minute with four
processes. With --check it repeats the main case on a finer mesh. Needs numpy, scipy, matplotlib and gmsh.
"""
import argparse
import os
import pathlib
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import gmsh
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

MU0 = 4e-7*np.pi

# ---------------------------------------------------------------- the motor (mm, mechanical degrees)
POLES, SLOTS = 4, 36
R_SHAFT, R_ROTOR, GAP, R_OUTER, STACK = 22.0, 63.0, 0.5, 101.0, 150.0
R_BORE = R_ROTOR + GAP
TOOTH, TIP, WEDGE, SLOT_DEPTH, OPENING = 5.6, 0.7, 1.2, 18.0, 2.25
RIB = 0.6                                                   # iron left between a barrier and the air gap
BARRIER_END = np.array([1, 2, 3])*180/14                    # from the q axis: 14 ends per pole pair, equally spaced
BARRIER_WIDTH = np.array([4.0, 6.0, 7.5])
CONDUCTORS = 21                                             # per slot, single layer winding
BELTS = [(0, 1)]*3 + [(2, -1)]*3 + [(1, 1)]*3               # phase and sign of the nine slots of a pole
R_S, FREQ, B_FERRITE = 0.55, 50.0, 0.28                     # ohm, Hz (1500 r/min), T
I_PEAK, ANGLE = 22.0, 60.0                                  # A, electrical degrees from the d axis (maximum torque)

STEPS = 720                                                 # nodes of the air gap circle over one pole
LAYERS = 4                                                  # layers of elements in the air gap
PP = POLES//2

# ---------------------------------------------------------------- steel: smooth fit of the usual curve of M-19 sheet
STEEL = [(0.874, 127.0, 4.0), (0.536, 411.0, 1.78), (0.455, 12730.0, 2.47)]     # T, A/m, -
_h = np.logspace(-1, 6.6, 200001)
_b = MU0*_h + sum(j*(_h/h0)/(1 + (_h/h0)**m)**(1/m) for j, h0, m in STEEL)
_b2 = np.linspace(0, 12, 60001)
_x = np.maximum(np.sqrt(_b2), _b[0])
_nu = np.interp(_x, _b, _h)/_x
_dnu = np.diff(_nu)/np.diff(_b2)


def reluctivity(b2):
    """nu = H/B of the steel and its derivative with respect to B^2"""
    k = np.minimum((b2/_b2[1]).astype(int), len(_dnu) - 1)
    return _nu[k] + _dnu[k]*(b2 - _b2[k]), _dnu[k]


# ---------------------------------------------------------------- meshes
def polar(r, deg):
    return r*np.cos(np.radians(deg)), r*np.sin(np.radians(deg))


def _begin():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("pole")
    return gmsh.model.occ


def _sector(occ, r1, r2):
    a, b, c, d = (occ.addPoint(*polar(*q), 0) for q in ((r1, 0), (r2, 0), (r2, 90), (r1, 90)))
    o = occ.addPoint(0, 0, 0)
    return occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(a, b), occ.addCircleArc(b, o, c), occ.addLine(c, d),
                                                  occ.addCircleArc(d, o, a)])])


def _finish(size, r_gap):
    """same nodes on the two sides of the pole, small elements near the gap; returns nodes, triangles, regions"""
    occ, mesh = gmsh.model.occ, gmsh.model.mesh
    low, high = [], []
    for _, tag in gmsh.model.getEntities(1):
        x, y, _ = occ.getCenterOfMass(1, tag)
        if abs(y) < 1e-6:
            low.append(tag)
        elif abs(x) < 1e-6:
            high.append(tag)
    assert len(low) == len(high) == 1
    mesh.setPeriodic(1, high, low, [0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    mesh.field.add("MathEval", 1)
    mesh.field.setString(1, "F", f"0.16+{0.16*size[0]}*Fabs(Sqrt(x*x+y*y)-{r_gap})")
    mesh.field.add("MathEval", 2)
    mesh.field.setString(2, "F", f"{size[1]}")
    mesh.field.add("Min", 3)
    mesh.field.setNumbers(3, "FieldsList", [1, 2])
    mesh.field.setAsBackgroundMesh(3)
    for name in ("ExtendFromBoundary", "FromPoints", "FromCurvature"):
        gmsh.option.setNumber("Mesh.MeshSize" + name, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    mesh.generate(2)
    tags, xyz, _ = mesh.getNodes()
    index = np.zeros(int(tags.max()) + 1, int)
    index[tags.astype(int)] = np.arange(len(tags))
    tri, region, info = [], [], {}
    for _, tag in gmsh.model.getEntities(2):
        kinds, _, nodes = mesh.getElements(2, tag)
        e = index[nodes[list(kinds).index(2)].reshape(-1, 3).astype(int)]
        tri.append(e)
        region.append(np.full(len(e), tag))
        info[tag] = (*occ.getCenterOfMass(2, tag)[:2], occ.getMass(2, tag))         # centre, area
    gmsh.finalize()
    tri = np.vstack(tri)
    used = np.unique(tri)
    new = np.full(len(tags), -1)
    new[used] = np.arange(len(used))
    return xyz.reshape(-1, 3)[used, :2], new[tri], np.concatenate(region), info


def rotor_mesh(h):
    """barriers = circular arcs around the point R sqrt(2) on the q axis, which is at 45 degrees"""
    occ = _begin()
    body = _sector(occ, R_SHAFT, R_ROTOR)
    c = R_ROTOR*np.sqrt(2)
    barriers = []
    for end, width in zip(BARRIER_END, BARRIER_WIDTH):
        r = np.sqrt(R_ROTOR**2 + c*c - 2*R_ROTOR*c*np.cos(np.radians(end)))
        rings = [(2, occ.addDisk(*polar(c, 45), 0, r + s*width/2, r + s*width/2)) for s in (1, -1)]
        ring, _ = occ.cut(rings[:1], rings[1:])
        part, _ = occ.intersect(ring, [(2, occ.addDisk(0, 0, 0, R_ROTOR - RIB, R_ROTOR - RIB))])
        barriers += part
    occ.fragment([(2, body)], barriers)
    occ.synchronize()
    for _, tag in gmsh.model.getEntities(1):
        if abs(occ.getMass(1, tag) - R_ROTOR*np.pi/2) < 1e-3:
            gmsh.model.mesh.setTransfiniteCurve(tag, STEPS + 1)
    return _finish((h, 1.4*h), R_ROTOR)


def stator_mesh(h):
    occ = _begin()
    body = _sector(occ, R_BORE, R_OUTER)
    parts = []
    r1, r2, r3 = R_BORE + TIP, R_BORE + TIP + WEDGE, R_BORE + SLOT_DEPTH
    r0, w1 = polar(R_BORE, OPENING/2)
    w2, w3 = ((2*np.pi*r/SLOTS - TOOTH)/2 for r in (r2, r3))
    for k in range(SLOTS//POLES):
        t = np.radians((k + 0.5)*360/SLOTS)

        def polygon(corners):
            p = [occ.addPoint(r*np.cos(t) - s*np.sin(t), r*np.sin(t) + s*np.cos(t), 0) for r, s in corners]
            return 2, occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(p[i - 1], p[i]) for i in range(len(p))])])
        parts.append(polygon([(r0, -w1), (r1, -w1), (r2, -w2), (r2, w2), (r1, w1), (r0, w1)]))
        parts.append(polygon([(r2, -w2), (r3, -w3), (r3, w3), (r2, w2)]))
    occ.fragment([(2, body)], parts)
    occ.synchronize()
    slivers = [(2, tag) for _, tag in gmsh.model.getEntities(2)                     # between chord and arc of an opening
               if np.hypot(*occ.getCenterOfMass(2, tag)[:2]) < R_BORE and occ.getMass(2, tag) < 0.2]
    if slivers:
        occ.remove(slivers, recursive=True)
        occ.synchronize()
    for _, tag in gmsh.model.getEntities(1):
        ends = [gmsh.model.getValue(0, q, [])[:2] for _, q in gmsh.model.getBoundary([(1, tag)], oriented=False)]
        if all(abs(np.hypot(*q) - R_BORE) < 1e-6 for q in ends):
            n = occ.getMass(1, tag)/(R_BORE*np.pi/2)*STEPS
            assert abs(n - round(n)) < 1e-3
            gmsh.model.mesh.setTransfiniteCurve(tag, round(n) + 1)
    return _finish((h, 2*h), R_BORE)


# ---------------------------------------------------------------- field
def _factor(matrix):
    return spla.splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


class Machine:
    """rotor and stator meshes, joined on the circle in the middle of the gap; the rotor turns by whole steps"""
    AIR, IRON, COPPER, BARRIER = range(4)

    def __init__(self, h=1.0, ferrite=0.0):
        xr, tr, rr, ir = rotor_mesh(h)
        xs, ts, rs, is_ = stator_mesh(h)
        theta, mid = np.radians(np.linspace(0, 90, STEPS + 1)), LAYERS//2

        def ring(x, r):                                      # nodes on a circle in the order of the angle
            n = np.where(abs(np.hypot(*x.T) - r) < 1e-6)[0]
            n = n[np.argsort(np.arctan2(x[n, 1], x[n, 0]))]
            assert np.allclose(np.arctan2(x[n, 1], x[n, 0]), theta, atol=1e-8)
            return n
        nodes, count = [xr], len(xr)
        rotor_rings, stator_rings = [ring(xr, R_ROTOR)], {}

        def add_ring(layer):
            nonlocal count
            nodes.append(np.array(polar(R_ROTOR + GAP*layer/LAYERS, np.degrees(theta))).T)
            count += STEPS + 1
            return np.arange(count - STEPS - 1, count)
        rotor_rings += [add_ring(layer) for layer in range(1, mid + 1)]
        self.n_rotor = count
        nodes.append(xs)
        stator_rings[LAYERS] = ring(xs, R_BORE) + count
        count += len(xs)
        for layer in range(mid, LAYERS):
            stator_rings[layer] = add_ring(layer)
        self.x, self.n = np.vstack(nodes)*1e-3, count

        def strip(a, b, layer):
            out = []
            for j in range(STEPS):
                out += ([(a[j], b[j], b[j + 1]), (a[j], b[j + 1], a[j + 1])] if (j + layer) % 2 else
                        [(a[j], b[j], a[j + 1]), (b[j], b[j + 1], a[j + 1])])
            return np.array(out)
        gap_r = np.vstack([strip(rotor_rings[q], rotor_rings[q + 1], q) for q in range(mid)])
        gap_s = np.vstack([strip(stator_rings[q], stator_rings[q + 1], q) for q in range(mid, LAYERS)])
        self.tri = np.vstack([tr, gap_r, ts + self.n_rotor, gap_s])

        mat_r = np.where(rr == max(ir, key=lambda q: ir[q][2]), self.IRON, self.BARRIER)
        mat_s, slot = np.zeros(len(rs), int), np.full(len(rs), -1)
        for tag, (cx, cy, area) in is_.items():
            if area > 1000:
                mat_s[rs == tag] = self.IRON
            elif area > 30:
                mat_s[rs == tag] = self.COPPER
                slot[rs == tag] = int(np.degrees(np.arctan2(cy, cx))//(360/SLOTS))
                self.slot_area = area*1e-6
        zero_r, zero_s = np.zeros(len(gap_r), int), np.zeros(len(gap_s), int)
        self.material = np.concatenate([mat_r, zero_r, mat_s, zero_s])
        self.region = np.concatenate([rr, zero_r, 1000 + rs, zero_s])
        self.slot = np.concatenate([np.full(len(rr) + len(gap_r), -1), slot, zero_s - 1])
        self.in_gap = np.concatenate([0*rr, zero_r + 1, 0*rs, zero_s + 1]).astype(bool)

        p = self.x[self.tri]
        flip = ((p[:, 1, 0] - p[:, 0, 0])*(p[:, 2, 1] - p[:, 0, 1])
                < (p[:, 2, 0] - p[:, 0, 0])*(p[:, 1, 1] - p[:, 0, 1]))
        self.tri[flip] = self.tri[flip][:, [0, 2, 1]]
        p = self.x[self.tri]
        self.b = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1], p[:, 0, 1] - p[:, 1, 1]], 1)
        self.c = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 0, 0]], 1)
        twice = self.b[:, 0]*self.c[:, 1] - self.b[:, 1]*self.c[:, 0]
        self.area = twice/2
        self.b /= twice[:, None]
        self.c /= twice[:, None]
        self.centre = p.mean(1)

        self.remanence = np.zeros((len(self.tri), 2))
        if ferrite:                                          # magnetised across the barriers
            e = self.material == self.BARRIER
            d = self.centre[e] - np.array([R_ROTOR, R_ROTOR])*1e-3
            self.remanence[e] = ferrite*d/np.hypot(*d.T)[:, None]

        r, angle = np.hypot(*self.x.T)*1e3, np.degrees(np.arctan2(self.x[:, 1], self.x[:, 0]))
        self.fixed = (abs(r - R_SHAFT) < 1e-6) | (abs(r - R_OUTER) < 1e-6)          # vector potential = 0
        pairs = []
        for side in (np.arange(self.n) < self.n_rotor, np.arange(self.n) >= self.n_rotor):
            low, high = (np.where(side & (abs(angle - a) < 1e-7))[0] for a in (0, 90))
            low, high = low[np.argsort(r[low])], high[np.argsort(r[high])]
            assert np.allclose(r[low], r[high], atol=1e-6)
            pairs.append(np.c_[high, low])
        self.pairs = np.vstack(pairs)
        self.slide_r, self.slide_s = rotor_rings[mid], stator_rings[mid]

    def unknowns(self, k):
        """unknown and sign of every node, rotor advanced by k steps (the field changes sign from pole to pole)"""
        master, sign = np.arange(self.n), np.ones(self.n)
        master[self.pairs[:, 0]] = self.pairs[:, 1]
        sign[self.pairs[:, 0]] = -1
        turns, m = np.divmod(np.arange(STEPS + 1) + k, STEPS)
        master[self.slide_r] = self.slide_s[m]
        sign[self.slide_r] = np.where(turns % 2, -1.0, 1.0)
        number = np.full(self.n, -1)
        keep = np.unique(master[~self.fixed[master]])
        number[keep] = np.arange(len(keep))
        return number[master], sign, len(keep)

    def solve(self, k, i_abc, start=None, tol=1e-7):
        """Newton iterations with line search; returns the unknowns and the vector potential of all the nodes"""
        number, sign, n = self.unknowns(k)
        d, s = number[self.tri], sign[self.tri]
        ok, iron = d >= 0, self.material == self.IRON
        density = np.zeros(len(self.tri))
        for q, (phase, direction) in enumerate(BELTS):
            density[self.slot == q] = direction*CONDUCTORS*i_abc[phase]/self.slot_area
        load = (density*self.area/3)[:, None] + (self.remanence[:, :1]*self.c - self.remanence[:, 1:]*self.b)*(
            self.area/MU0)[:, None]
        f = np.bincount(d[ok], (load*s)[ok], n)
        rows, cols = np.repeat(d[:, :, None], 3, 2), np.repeat(d[:, None, :], 3, 1)
        m = (rows >= 0) & (cols >= 0)
        grad = self.b[:, :, None]*self.b[:, None, :] + self.c[:, :, None]*self.c[:, None, :]
        signs = s[:, :, None]*s[:, None, :]

        def matrix(e):
            return sp.csc_matrix(((e*signs)[m], (rows[m], cols[m])), shape=(n, n))

        def residual(a):
            local = np.where(ok, a[np.maximum(d, 0)], 0)*s
            gx, gy = (self.b*local).sum(1), (self.c*local).sum(1)
            nu, dnu = np.full(len(d), 1/MU0), np.zeros(len(d))
            nu[iron], dnu[iron] = reluctivity((gx*gx + gy*gy)[iron])
            w = self.b*gx[:, None] + self.c*gy[:, None]
            return f - np.bincount(d[ok], ((nu*self.area)[:, None]*w*s)[ok], n), nu, dnu, w

        if start is None:
            linear = np.where(iron, 1/(1500*MU0), 1/MU0)*self.area
            a = _factor(matrix(linear[:, None, None]*grad)).solve(f)
        else:
            a = start.copy()
        r, nu, dnu, w = residual(a)
        for _ in range(60):
            j = matrix((nu*self.area)[:, None, None]*grad + (2*dnu*self.area)[:, None, None]*w[:, :, None]*w[:, None, :])
            step, damping, before = _factor(j).solve(r), 1.0, np.linalg.norm(r)
            while True:
                r, nu, dnu, w = residual(a + damping*step)
                if np.linalg.norm(r) < before*(1 - 0.1*damping) or damping < 0.02:
                    break
                damping /= 2
            a += damping*step
            if np.linalg.norm(r) < tol*np.linalg.norm(f):
                return a, np.where(number >= 0, a[np.maximum(number, 0)], 0)*sign
        raise RuntimeError(f"no convergence at step {k}")

    def results(self, potential):
        """flux linkages of the phases [Vs] and torque [Nm] from the Maxwell stress averaged over the air gap"""
        local = potential[self.tri]
        bx, by = (self.c*local).sum(1), -(self.b*local).sum(1)
        psi = np.zeros(3)
        for q, (phase, direction) in enumerate(BELTS):
            e = self.slot == q
            psi[phase] += direction*CONDUCTORS*STACK*1e-3*POLES*(local[e].mean(1) @ self.area[e])/self.slot_area
        e = self.in_gap
        r = np.hypot(*self.centre[e].T)
        ux, uy = (self.centre[e]/r[:, None]).T
        stress = (bx[e]*ux + by[e]*uy)*(by[e]*ux - bx[e]*uy)
        return psi, POLES*STACK*1e-3/(MU0*GAP*1e-3)*(r*stress) @ self.area[e]


# ---------------------------------------------------------------- dq transformation (peak values)
def d_axis(k):
    """electrical angle of the d axis from the axis of phase a, with the rotor advanced by k steps"""
    return np.radians(k*90/STEPS*PP + 60)


SHIFT = np.array([0, 2*np.pi/3, -2*np.pi/3])


def to_abc(i, theta):
    return i[0]*np.cos(theta - SHIFT) - i[1]*np.sin(theta - SHIFT)


def to_dq(x, theta):
    return 2/3*np.array([x @ np.cos(theta - SHIFT), -x @ np.sin(theta - SHIFT)])


# ---------------------------------------------------------------- cases
def sweep(case):
    """60 electrical degrees at constant i_d, i_q: phase flux linkages and torque at every position"""
    i, h, ferrite, stride = case
    machine, a, psi, torque = Machine(h, ferrite), None, [], []
    for k in range(0, STEPS//3, stride):
        a, potential = machine.solve(k, to_abc(i, d_axis(k)), a)
        p, t = machine.results(potential)
        psi.append(p)
        torque.append(t)
    return np.array(psi), np.array(torque)


def analyse(case, psi, torque):
    """averages, line to line induced voltage over one period, harmonics, power factor"""
    i, stride, omega = case[0], case[3], 2*np.pi*FREQ
    pd, pq = np.mean([to_dq(p, d_axis(k*stride)) for k, p in enumerate(psi)], 0)
    u = np.array([R_S*i[0] - omega*pq, R_S*i[1] + omega*pd])
    a, b, c = psi.T
    period = np.concatenate([a, -b, c, -a, b, -c])           # the six sectors of phase a
    spectrum = np.fft.rfft(period)/len(period)*2
    order = np.arange(len(spectrum))
    phase = 1j*order*omega*spectrum
    line = phase*(1 - np.exp(-2j*np.pi*order/3))             # a - b
    amp = abs(line)
    out = dict(psi_d=pd, psi_q=pq, T=torque.mean(), T_dq=1.5*PP*(pd*i[1] - pq*i[0]), ripple=np.ptp(torque),
               U=np.sqrt(1.5)*np.hypot(*u), E=amp[1]/np.sqrt(2), thd=100*np.sqrt((amp[2:100]**2).sum())/amp[1],
               harmonics={n: 100*amp[n]/amp[1] for n in (5, 7, 11, 13, 17, 19, 23, 25, 35, 37)})
    if np.any(i):
        out["PF"] = u @ i/(np.hypot(*u)*np.hypot(*i))
    degrees = np.arange(0, 361, 1.0)
    keep = np.arange(1, 100)
    turn = np.exp(1j*np.radians(np.outer(degrees, keep)))
    turn1 = np.exp(-1j*np.angle(line[1])*keep - 0.5j*np.pi*keep)                     # fundamental = sine from zero
    out["wave"] = degrees, (turn @ (line[1:100]*turn1)).real, (turn[:, 0]*line[1]*turn1[0]).real
    return out


def average(case):
    i, positions = case
    machine, a, out = Machine(), None, []
    for k in positions:
        a, potential = machine.solve(k, to_abc(i, d_axis(k)), a)
        p, t = machine.results(potential)
        out.append((*to_dq(p, d_axis(k)), t))
    return np.mean(out, 0)


# ---------------------------------------------------------------- flux lines
def loops(machine, region):
    """closed outlines of a region of the mesh"""
    e = machine.tri[machine.region == region]
    edges = np.vstack([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]])
    known = set(map(tuple, edges))
    follow = {a: b for a, b in known if (b, a) not in known}
    out = []
    while follow:
        first, node = follow.popitem()
        chain = [first, node]
        while node != first:
            node = follow.pop(node)
            chain.append(node)
        out.append(machine.x[chain]*1e3)
    return out


def draw_lines(case):
    """flux lines of the whole cross-section: the pole that was computed, turned four times"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    path, i, step = case
    machine = Machine()
    _, potential = machine.solve(0, to_abc(np.array(i), d_axis(0)))
    fig = plt.figure(figsize=(3.0, 3.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-R_OUTER - 1, R_OUTER + 1)
    ax.set_ylim(-R_OUTER - 1, R_OUTER + 1)
    grey, thin = "0.86", 0.35
    ax.add_patch(Circle((0, 0), R_OUTER, fc=grey, ec="k", lw=0.6))
    ax.add_patch(Circle((0, 0), R_BORE, fc="w", ec="k", lw=thin))
    ax.add_patch(Circle((0, 0), R_ROTOR, fc=grey, ec="k", lw=thin))
    ax.add_patch(Circle((0, 0), R_SHAFT, fc="w", ec="k", lw=0.6))
    outlines = [loop for region in np.unique(machine.region[machine.region > 0])
                if machine.material[machine.region == region][0] != machine.IRON for loop in loops(machine, region)]
    levels = (np.arange(-60, 60) + 0.5)*step
    lines = ax.tricontour(*(machine.x.T*1e3), machine.tri, potential, levels=levels, colors="k", linestyles="solid")
    segments = [q for group in lines.allsegs for q in group]
    lines.remove()
    for turn in range(POLES):
        a = turn*np.pi/2
        rotate = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        for loop in outlines:
            ax.add_patch(Polygon(loop @ rotate, closed=True, fc="w", ec="k", lw=thin))
        for q in segments:
            ax.plot(*(q @ rotate).T, "k-", lw=0.75, solid_joinstyle="round", zorder=5)
    fig.savefig(path, metadata=dict(CreationDate=None))
    plt.close(fig)
    return len(segments)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures", default=pathlib.Path(__file__).resolve().parent.parent/"figures", type=pathlib.Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="repeat the main case on a finer mesh")
    args = parser.parse_args()
    out = args.figures
    vector = lambda angle: I_PEAK*np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    rated = vector(ANGLE)
    cases = {"synrm": (rated, 1.0, 0.0, 2), "ferrite, no current": (0*rated, 1.0, B_FERRITE, 2),
             "ferrite": (rated, 1.0, B_FERRITE, 2)}
    if args.check:
        cases["synrm, finer mesh"] = (rated, 0.6, 0.0, 4)
    angles = (45, 50, 55, 60, 65)
    one_axis = {f"{n} {amp:g}": amp*np.array(direction)
                for amp in (0.5, 11.0) for n, direction in (("d", (1.0, 0.0)), ("q", (0.0, 1.0)))}
    flux_step = 0.0284/12                                    # Wb/m between two lines, the same in the two pictures
    with Pool(args.jobs) as pool:
        waves = pool.map_async(sweep, cases.values(), chunksize=1)
        scan = pool.map_async(average, [(vector(g), range(0, 240, 12)) for g in angles], chunksize=1)
        axis = pool.map_async(average, [(i, range(0, 80, 8)) for i in one_axis.values()], chunksize=1)
        pictures = pool.map_async(draw_lines, [(out/"flux_lines_d.pdf", (11.0, 0.0), flux_step),
                                               (out/"flux_lines_q.pdf", (0.0, 11.0), flux_step)], chunksize=1)
        res = {name: analyse(case, *w) for (name, case), w in zip(cases.items(), waves.get())}
        scan, axis = scan.get(), dict(zip(one_axis, axis.get()))
        pictures.get()

    for name, r in res.items():
        print(f"{name}: psi_d {r['psi_d']:.4f} psi_q {r['psi_q']:.4f} Vs, T {r['T']:.2f} Nm (from the flux linkages "
              f"{r['T_dq']:.2f}), ripple {r['ripple']:.1f} Nm, E1 {r['E']:.1f} V, THD {r['thd']:.2f} %, "
              f"U {r['U']:.0f} V, PF {r.get('PF', np.nan):.3f}\n   harmonics, line to line: "
              + " ".join(f"{n}:{v:.1f}" for n, v in r["harmonics"].items()))
    print("torque against the current angle:", " ".join(f"{g}: {s[2]:.2f}" for g, s in zip(angles, scan)))
    for name, s in axis.items():
        print(f"current on one axis, {name} A: psi_d {s[0]:.4f} psi_q {s[1]:.4f} Vs")

    syn, open_circuit, ferrite = res["synrm"], res["ferrite, no current"], res["ferrite"]
    degrees, wave, fundamental = syn["wave"]
    np.savetxt(out/"voltage.dat", np.c_[degrees, wave, fundamental, open_circuit["wave"][1]], fmt="%.2f",
               header="deg syn syn1 ferrite", comments="")
    values = {
        "fei": f"{I_PEAK/np.sqrt(2):.1f}", "fet": f"{syn['T']:.1f}", "fepf": f"{syn['PF']:.2f}",
        "fee": f"{syn['E']:.0f}", "fethd": f"{syn['thd']:.0f}", "feseven": f"{syn['harmonics'][17]:.0f}",
        "feripple": f"{100*syn['ripple']/syn['T']:.0f}",
        "feopen": f"{open_circuit['E']:.0f}", "feopenpct": f"{100*open_circuit['E']/syn['U']:.0f}",
        "fethdfer": f"{open_circuit['thd']:.0f}", "fetfer": f"{ferrite['T']:.1f}", "fepffer": f"{ferrite['PF']:.2f}",
        "feratio": f"{axis['d 11'][0]/axis['q 11'][1]:.1f}", "feratiolow": f"{axis['d 0.5'][0]/axis['q 0.5'][1]:.1f}",
    }
    (out/"values_fem.tex").write_text("% written by py/synrm_fem.py\n" + "".join(
        f"\\setval{{{k}}}{{{v}}}\n" for k, v in values.items()))


if __name__ == "__main__":
    main()
