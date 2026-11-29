"""Figure data of b6c_sizing_theory.tex and b6c_sizing_formulas.tex (and of their _it editions).
Writes whitespace-separated tables into figures/, read by pgfplots with \\addplot table:
  bridge_waves.dat  ideal B6C with overlap (alpha = 30 deg, mu = 15 deg): phase EMFs, rail voltages, output
                    voltage with and without overlap, phase current, voltage across T1 (theory, Sec. 2-3)
  snap_off.dat      normalised snap-off transient of the RC snubber, chi = 0.85 (theory, Sec. 5)
  step_wave.dat     forward voltage step through 2Lk on a blocking device with RC snubber (theory, C4)
  snub_F.dat        F(zeta_s, chi) = V_RM/V_com versus damping, several chi (formula sheet, Fig. snubF)
  snub_Fopt.dat     optimum damping zeta_opt(chi) and F_min(chi) (formula sheet, Fig. snubF)
Voltages of the bridge are normalised to the line-to-line peak V2hat = sqrt(2) V2, currents to Id.
Run:  python b6c_theory_figs.py            (writes all files, prints the numbers quoted in the captions)"""
import os
import numpy as np

pi = np.pi
d2r = np.deg2rad
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures')


# ---------------------------------------------------------------- ideal bridge with overlap
UPPER = [(30.0, 'c', 'a'), (150.0, 'a', 'b'), (270.0, 'b', 'c')]   # natural commutation angle, outgoing, incoming
LOWER = [(90.0, 'b', 'c'), (210.0, 'c', 'a'), (330.0, 'a', 'b')]


def emf(th_deg):
    """Phase EMFs normalised to the line-to-line peak (phase peak 1/sqrt 3)."""
    t = d2r(th_deg)
    k = 1/np.sqrt(3)
    return {'a': k*np.sin(t), 'b': k*np.sin(t - 2*pi/3), 'c': k*np.sin(t + 2*pi/3)}


def bridge_point(th, alpha, mu):
    """All quantities at one angle th (deg) for equal commutation inductances, constant Id, Rk = 0."""
    e = emf(th)
    a, m = d2r(alpha), d2r(mu)
    kmu = np.cos(a) - np.cos(a + m)

    def group(events, mu_deg):
        best = min(((th - (nat + alpha)) % 360.0, out, inc) for nat, out, inc in events)
        dth, out, inc = best
        cur = {'a': 0.0, 'b': 0.0, 'c': 0.0}
        term = dict(e)
        if dth < mu_deg:                                   # overlap: both conduct, terminals at the mean
            x = (np.cos(a) - np.cos(d2r(dth) + a))/kmu if kmu > 0 else 1.0
            vm = 0.5*(e[out] + e[inc])
            cur[inc], cur[out] = x, 1.0 - x
            term[out] = term[inc] = vm
            return vm, cur, term
        cur[inc] = 1.0
        return e[inc], cur, term

    vp, cu, tu = group(UPPER, mu)
    vn, cl, tl = group(LOWER, mu)
    vp0, _, _ = group(UPPER, 0.0)
    vn0, _, _ = group(LOWER, 0.0)
    va = tu['a'] if tu['a'] != e['a'] else tl['a']
    return dict(ea=e['a'], eb=e['b'], ec=e['c'], vp=vp, vn=vn, vd=vp - vn, vd0=vp0 - vn0,
                ia=cu['a'] - cl['a'], vT1=va - vp)


def bridge_table(alpha=30.0, mu=15.0, nseg=24, eps=1e-7):
    """Samples every interval between switching events, with both one-sided limits at each event,
    so that pgfplots draws the steps as vertical edges."""
    ev = {0.0, 360.0}
    for nat, _, _ in UPPER + LOWER:
        ev.add((nat + alpha) % 360.0)
        ev.add((nat + alpha + mu) % 360.0)
    ev = sorted(ev)
    rows = []
    for lo, hi in zip(ev[:-1], ev[1:]):
        for th in np.linspace(lo + eps, hi - eps, nseg):
            p = bridge_point(th, alpha, mu)
            rows.append([th] + [p[k] for k in COLS[1:]])
    return np.array(rows)


COLS = ['th', 'ea', 'eb', 'ec', 'vp', 'vn', 'vd', 'vd0', 'ia', 'vT1']


# ---------------------------------------------------------------- snap-off transient (sheet, Sec. 5)
def snap_off_wave(zeta, chi, tau):
    """x = i Z0/Vcom, tau = w0 t: x'' + 2 zeta x' + x = 0, x(0) = chi, x'(0) = 1 - 2 zeta chi.
    Returns x, v_T/Vcom = 1 - x', v_C/Vcom = v_T/Vcom - 2 zeta x."""
    if abs(zeta - 1.0) < 1e-6:
        zeta += 1e-6
    s = np.roots([1.0, 2*zeta, 1.0]).astype(complex)
    x0, dx0 = chi, 1.0 - 2*zeta*chi
    c2 = (dx0 - s[0]*x0)/(s[1] - s[0])
    c1 = x0 - c2
    e1, e2 = np.exp(s[0]*tau), np.exp(s[1]*tau)
    x = (c1*e1 + c2*e2).real
    dx = (c1*s[0]*e1 + c2*s[1]*e2).real
    vT = 1.0 - dx
    return x, vT, vT - 2*zeta*x


def F_peak(zeta, chi):
    tau = np.linspace(0.0, 20.0, 4001)
    return snap_off_wave(zeta, chi, tau)[1].max()


def zeta_opt(chi):
    zc = np.arange(0.20, 2.0 + 1e-9, 0.05)
    k = int(np.argmin([F_peak(z, chi) for z in zc]))
    zf = np.arange(max(0.20, zc[k] - 0.05), min(2.0, zc[k] + 0.05) + 1e-9, 0.002)
    F = [F_peak(z, chi) for z in zf]
    k = int(np.argmin(F))
    return zf[k], F[k]


def write(name, header, data, fmt='%.5f'):
    path = os.path.join(OUT, name)
    np.savetxt(path, data, fmt=fmt, header=header, comments='')
    print(f"wrote {os.path.relpath(path, HERE)}: {data.shape[0]} rows")


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    al, mu = 30.0, 15.0
    tb = bridge_table(al, mu)
    write('bridge_waves.dat', ' '.join(COLS), tb, fmt='%.4f')
    vd_mean = np.trapezoid(tb[:, 6], tb[:, 0])/360.0
    print(f"  alpha={al} mu={mu}: mean vd/V2hat = {vd_mean:.4f}  (3/pi (cos a + cos(a+mu))/2 = "
          f"{3/pi*0.5*(np.cos(d2r(al)) + np.cos(d2r(al + mu))):.4f})  vT1 at firing = sin a = {np.sin(d2r(al)):.3f},"
          f" at turn-off = -sin(a+mu) = {-np.sin(d2r(al + mu)):.3f}")

    chi = 0.85
    tau = np.linspace(0.0, 10.0, 401)
    cols, names = [tau], ['tau']
    for z, nm in ((0.0, 'vT0'), (0.3, 'vT03'), (0.66, 'vT066'), (1.2, 'vT12')):
        x, vT, vC = snap_off_wave(z, chi, tau)
        cols.append(vT); names.append(nm)
        print(f"  snap-off chi={chi} zeta={z}: F = {F_peak(z, chi):.3f}, v_T(0+) = {vT[0]:.3f}")
    x, vT, vC = snap_off_wave(0.66, chi, tau)
    cols += [vC, x]; names += ['vC066', 'x066']
    write('snap_off.dat', ' '.join(names), np.column_stack(cols))

    tau = np.linspace(0.0, 8.0, 321)
    cols, names = [tau], ['tau']
    for z in (0.3, 0.5, 0.7, 1.0):
        _, vT, _ = snap_off_wave(z, 0.0, tau)
        cols.append(vT); names.append(f"z{int(round(10*z)):02d}")
        g = np.gradient(vT, tau).max()
        print(f"  step zeta={z}: max slope {g:.2f} w0 dV at tau = {tau[np.gradient(vT, tau).argmax()]:.2f}, peak {vT.max():.3f}")
    write('step_wave.dat', ' '.join(names), np.column_stack(cols))

    zeta = np.round(np.arange(0.20, 1.5 + 1e-9, 0.01), 2)
    chis = (0.0, 0.5, 0.85, 1.0, 1.5, 2.0)
    data = np.column_stack([zeta] + [[F_peak(z, c) for z in zeta] for c in chis])
    write('snub_F.dat', 'zeta ' + ' '.join(f"F{int(round(100*c)):03d}" for c in chis), data)

    chis = np.round(np.arange(0.5, 2.5 + 1e-9, 0.05), 2)
    data = np.array([(c,) + zeta_opt(c) for c in chis])
    write('snub_Fopt.dat', 'chi zopt Fmin', data)
    print(f"  example design point: zeta = 0.66, chi = 0.85 -> F = {F_peak(0.66, 0.85):.3f}")
