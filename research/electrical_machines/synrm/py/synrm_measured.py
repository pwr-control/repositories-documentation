#!/usr/bin/env python3
"""Torque, current angle, inductances and power factor of a measured synchronous reluctance motor.

Motor: 6.7 kW, 370 V, 15.5 A rms, 105.8 Hz, 4 poles, measured at Aalto University (Qu, Tuovinen, Hinkkanen, ICEM 2012,
doi 10.1109/ICElMach.2012.6349997: i_d up to 0.7 and i_q up to 1.4 times the rated peak current). The coefficients of
the saturation model used here are published with the open source simulator motulator (Aalto University, MIT licence);
the form of the model is that of Hinkkanen et al., IEEE Trans. Ind. Appl., 2017, doi 10.1109/TIA.2016.2644624:

    i_d = (a_d0 + a_dd |psi_d|^S + a_dq/(V+2) |psi_d|^U |psi_q|^(V+2)) psi_d
    i_q = (a_q0 + a_qq |psi_q|^T + a_dq/(U+2) |psi_d|^(U+2) |psi_q|^V) psi_q

Axes: d = axis of the iron (largest inductance), q = across the flux barriers. Peak values, amplitude invariant
transformation, iron losses neglected.

    python3 synrm_measured.py [--figures ../figures]

writes torque_angle.dat, mtpa.dat, flux.dat and values_measured.tex. Needs numpy and scipy.
"""
import argparse
import pathlib

import numpy as np
from scipy.optimize import fsolve, minimize_scalar

POLE_PAIRS, R_S = 2, 0.54                 # -, ohm
U_N, I_N, F_N = 370.0, 15.5, 105.8        # V rms line to line, A rms, Hz: name plate
A_D0, A_DD, S = 17.4, 373.0, 5            # d axis
A_Q0, A_QQ, T = 52.1, 658.0, 1            # q axis
A_DQ, U, V = 1120.0, 1, 0                 # cross saturation

I_PEAK = np.sqrt(2)*I_N
OMEGA = 2*np.pi*F_N


def current(psi_d, psi_q):
    """currents [A] from the flux linkages [Vs]"""
    g_d = A_D0 + A_DD*abs(psi_d)**S + A_DQ/(V + 2)*abs(psi_d)**U*abs(psi_q)**(V + 2)
    g_q = A_Q0 + A_QQ*abs(psi_q)**T + A_DQ/(U + 2)*abs(psi_d)**(U + 2)*abs(psi_q)**V
    return np.array([g_d*psi_d, g_q*psi_q])


def flux(i):
    """flux linkages [Vs] from the currents [A]: numerical inversion, checked"""
    psi = fsolve(lambda x: current(*x) - i, (0.03*i[0], 0.007*i[1]), xtol=1e-11)
    assert np.max(np.abs(current(*psi) - i)) < 1e-8, i
    return psi


def vector(amplitude, angle):
    return amplitude*np.array([np.cos(angle), np.sin(angle)])


def torque(i):
    psi = flux(i)
    return 1.5*POLE_PAIRS*(psi[0]*i[1] - psi[1]*i[0])


def mtpa(amplitude):
    """angle [rad] from the d axis with the maximum torque at this current, and that torque"""
    r = minimize_scalar(lambda g: -torque(vector(amplitude, g)), bounds=(0.6, 1.4), method="bounded",
                        options=dict(xatol=1e-9))
    return r.x, -r.fun


def incremental(i):
    """2 x 2 matrix of the incremental inductances [H]"""
    p, e = flux(i), 1e-6
    column = lambda dd, dq: (current(p[0] + dd, p[1] + dq) - current(p[0] - dd, p[1] - dq))/(2*e)
    return np.linalg.inv(np.array([column(e, 0), column(0, e)]).T)


def field_energy(i):
    """energy [J] in the magnetic field: integral of 3/2 i d(psi) from zero to the operating point"""
    psi, x = flux(i), np.linspace(0, 1, 1001)
    return np.trapezoid([1.5*current(*(s*psi)) @ psi for s in x], x)


def operating_point(ratio):
    """quantities at `ratio` times the rated current, at the angle of maximum torque and at rated frequency"""
    amplitude = ratio*I_PEAK
    angle, t = mtpa(amplitude)
    i = vector(amplitude, angle)
    psi = flux(i)
    u = np.array([R_S*i[0] - OMEGA*psi[1], R_S*i[1] + OMEGA*psi[0]])
    ld, lq = psi/i
    (ldd, ldq), (lqd, lqq) = incremental(i)
    axis = np.degrees(0.5*np.arctan2(ldq + lqd, ldd - lqq))         # axis found by an injected signal, from the d axis
    return dict(angle=np.degrees(angle), T=t, kT=t/amplitude, Ld=1e3*ld, Lq=1e3*lq, xi=ld/lq, Ldd=1e3*ldd,
                Lqq=1e3*lqq, axis=axis, U=np.sqrt(1.5)*np.hypot(*u), PF=u @ i/(np.hypot(*u)*amplitude),
                P=t*OMEGA/POLE_PAIRS, loss45=100*(1 - torque(vector(amplitude, np.pi/4))/t), W=field_energy(i))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures", default=pathlib.Path(__file__).resolve().parent.parent/"figures", type=pathlib.Path)
    out = parser.parse_args().figures

    points = {k: operating_point(k) for k in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5)}
    print(" I/In  angle      T    T/I     Ld     Lq    xi    Ldd    Lqq   axis     U    PF  T lost at 45 deg")
    for k, p in points.items():
        print(f"{k:5.2f} {p['angle']:6.1f} {p['T']:6.2f} {p['kT']:6.3f} {p['Ld']:6.1f} {p['Lq']:6.2f} {p['xi']:5.2f} "
              f"{p['Ldd']:6.1f} {p['Lqq']:6.2f} {p['axis']:6.1f} {p['U']:5.0f} {p['PF']:5.2f} {p['loss45']:5.1f} %")
    r = points[1.0]
    print(f"rated: {r['T']:.2f} Nm, {r['P']/1e3:.2f} kW, {r['U']:.0f} V; name plate 20.1 Nm, 6.7 kW, {U_N:.0f} V")

    degrees = np.arange(0, 90.1, 2.5)
    levels = (0.5, 1.0, 1.5)
    table = [degrees] + [[torque(vector(k*I_PEAK, np.radians(g))) for g in degrees] for k in levels]
    np.savetxt(out/"torque_angle.dat", np.array(table).T, fmt="%.4f", header="g t050 t100 t150", comments="")
    ratios = np.arange(0.1, 1.51, 0.1)
    np.savetxt(out/"mtpa.dat", [(np.degrees(mtpa(k*I_PEAK)[0]), mtpa(k*I_PEAK)[1], k) for k in ratios], fmt="%.4f",
               header="g t k", comments="")
    amps = np.arange(0, 22.1, 1.0)
    zero, rated = 0.0, I_PEAK
    np.savetxt(out/"flux.dat", [(i, flux(np.array([i, zero]))[0], flux(np.array([i, rated]))[0],
                                 flux(np.array([zero, i]))[1], flux(np.array([rated, i]))[1]) for i in amps],
               fmt="%.4f", header="i d0 dn q0 qn", comments="")

    low, quarter, half = points[0.1], points[0.25], points[0.5]
    values = {
        "gammalow": f"{low['angle']:.0f}", "gammahalf": f"{half['angle']:.0f}", "gammarated": f"{r['angle']:.0f}",
        "lossrated": f"{r['loss45']:.0f}", "thalf": f"{100*half['T']/r['T']:.0f}",
        "tquarter": f"{100*quarter['T']/r['T']:.0f}", "xirated": f"{r['xi']:.1f}", "pfrated": f"{r['PF']:.2f}",
        "pfmax": f"{(r['xi'] - 1)/(r['xi'] + 1):.2f}", "pfmtpa": f"{(r['xi'] - 1)/np.sqrt(2*(r['xi']**2 + 1)):.2f}",
        "lddlow": f"{low['Ldd']:.0f}", "lddrated": f"{r['Ldd']:.0f}", "lqqlow": f"{low['Lqq']:.0f}",
        "lqqrated": f"{r['Lqq']:.1f}", "axiserr": f"{abs(r['axis']):.0f}", "trated": f"{r['T']:.1f}",
        "urated": f"{r['U']:.0f}", "ipeak": f"{I_PEAK:.1f}", "energy": f"{r['W']:.0f}",
    }
    (out/"values_measured.tex").write_text("% written by py/synrm_measured.py\n" + "".join(
        f"\\setval{{{k}}}{{{v}}}\n" for k, v in values.items()))


if __name__ == "__main__":
    main()
