#!/usr/bin/env python3
"""Runs of im_fan_drive.py that give the figures and the tables of the note.

    python3 im_fan_cases.py [parts] [--figures ../figures] [--runs 200]

parts: data nominal catch dip errors single gain window random torque; without a list all of them (about ten minutes on four cores).
Every part writes its own .dat or values_*.tex file.
"""
import argparse
import multiprocessing
import pathlib

import numpy as np
from scipy.optimize import brentq

import im_fan_drive as D

WIDE = dict(e_rr=(0.7, 1.3), e_lm=(0.85, 1.15), e_lsig=(0.8, 1.2), e_rs=(0.7, 1.3), k_comp=(0.6, 1.2))


def save(path, rows, header):
    np.savetxt(path, rows, fmt='%.5g', header=header, comments='')


def write_values(path, values):
    path.write_text('% written by py/im_fan_cases.py\n' + ''.join('\\setval{%s}{%s}\n' % (k, v) for k, v in values.items()))


def comma(text):
    return text.replace('.', ',')


def signed(x, digits=1):
    """Number with sign for a table, 0 without."""
    text = '%.*f' % (digits, x)
    zero = float(text) == 0
    return '$%s$' % (text.lstrip('-') if zero else '%+.*f' % (digits, x)).replace('.', '{,}')


def thin(r, dt, names, t0=0.0, t1=1e9):
    """Rows of a run every dt seconds."""
    step = max(1, int(round(dt/(r['t'][1] - r['t'][0]))))
    sel = np.flatnonzero((r['t'] >= t0) & (r['t'] <= t1))[::step]
    return np.column_stack([r[n][sel] for n in names])


# ------------------------------------------------------------------------------------------------ data of the drive
def data(figures, pool):
    m, c = D.motor(), D.control()
    k = D.known(m)
    v_err = (540.0*2e-6*4000 + 1.2)
    tau = m.wb/m.pp*(D.J_FAN + D.J_MOTOR)/140.0                                 # J w_n/T_n
    v = dict(dUb='%.1f' % m.ub, dIb='%.2f' % m.ib, dTb='%.1f' % m.tb, dPb='%.1f' % (1.5*m.ub*m.ib/1e3), dRs='%.4f' % m.rs,
             dRk='%.4f' % k.rs, dRr='%.4f' % m.rr, dLm='%.3f' % m.lm, dLs='%.4f' % k.lsig, dKr='%.3f' % k.kr, dAlpha='%.5f' % k.alpha,
             dTaur='%.2f' % (1/(k.alpha*m.wb)), dVerr='%.1f' % v_err, dVpu='%.4f' % (v_err/m.ub), dVi='%.4f' % (v_err/m.ub/c.i_c),
             dKrRr='%.4f' % (k.kr**2*m.rr), dUmax='%.3f' % (540/np.sqrt(3)/m.ub), dIc='%.0f' % (c.i_c*m.ib), dIif='%.0f' % (c.i_if*m.ib),
             dImax='%.0f' % (c.i_max*m.ib), dKp='%.3f' % (c.wc_i*k.lsig/m.wb), dKi='%.1f' % (c.wc_i**2*k.lsig/m.wb/6),
             dKo='%.4f' % (c.wn_pll**2*c.ts), dKt='%.4f' % (2*c.d_pll*c.wn_pll*c.ts), dPc='%.4f' % (D.N_DELAY*m.wb*c.ts),
             dHalf='%.1f' % tau, dRamp='%.0f' % ((D.J_FAN + D.J_MOTOR)*c.ramp*m.wb/m.pp), dPmin='%.0f' % (c.p_min*1.5*m.ub*m.ib))
    write_values(figures/'values_data.tex', v)
    print(v)


# ------------------------------------------------------------------------------------------------ single runs
def nominal(figures, pool):
    r = D.run(16.0, nout=8)
    names = 't w w_h w_ref id iq i psi psi_h dang u te tl mode'.split()
    save(figures/'nominal.dat', thin(r, 0.04, names), ' '.join(names))
    t, closed = r['t'], r['mode'] == D.CLOSED
    end, ramp = t > 15.0, closed & (t > t[np.argmax(closed)] + 1.0)
    v = dict(nomClosed='%.1f' % t[np.argmax(closed)], nomFull='%.0f' % t[np.argmax(r['w'] > 0.97)],
             nomAngLow='%.1f' % r['dang'][ramp].min(), nomAngHigh='%.1f' % r['dang'][ramp].max(),
             nomErr='%.2f' % abs(100*(r['w_h'][end] - r['w'][end]).mean()), nomPsi='%.2f' % r['psi'][end].mean(),
             nomI='%.2f' % r['i'][end].mean(), nomIa='%.0f' % (r['i'][end].mean()*D.I_N), nomImax='%.2f' % r['i'].max(),
             nomTe='%.0f' % r['te'][end].mean(), nomU='%.3f' % r['u'][end].mean(), nomSpeed='%.0f' % (1500*r['w'][end].mean()))
    write_values(figures/'values_nominal.tex', v)
    print(v)


def catch(figures, pool):
    cols, names = [], ['t']
    for tag, w0, load in (('a', 0.9, {}), ('b', 0.4, {}), ('c', 0.0, {}), ('d', -0.2, dict(n_wind=-300))):
        r = D.run(0.42, w0=w0, nout=4, load=load)
        if not cols:
            cols.append(r['t'])
        end = np.argmax(r['mode'] != D.CATCH)
        hide = np.where(np.arange(len(r['t'])) <= end, r['w_h'], np.nan)        # the estimate until the end of the catch
        cols += [r['w'], hide, r['psi_h']]
        names += ['w' + tag, 'e' + tag, 'p' + tag]
        print('  catch from %.1f: %.3f s, speed %.3f, estimate %.3f' % (w0, r['t'][end], r['w'][end], r['w_h'][end]))
    save(figures/'catch.dat', np.column_stack(cols)[::2], ' '.join(names))


def dip(figures, pool):
    t0 = 16.0
    r = D.run(t0 + 14.0, nout=8, t_off=t0, t_on=t0 + 2.0)
    names = 't w w_h i psi psi_h te p mode'.split()
    o = thin(r, 0.02, names, t0 - 1.0, t0 + 13.0)
    o[:, 0] -= t0
    save(figures/'dip.dat', o, ' '.join(names))
    on = r['t'] > t0 + 2.0
    j = np.argmax(on & (r['mode'] == D.CLOSED))
    v = dict(dipLow='%.2f' % r['w'][j], dipEst='%.2f' % r['w_h'][j], dipCatch='%.2f' % (r['t'][j] - t0 - 2.0),
             dipBack='%.0f' % (r['t'][np.flatnonzero(on & (r['w'] > 0.97))[0]] - t0), dipImax='%.2f' % r['i'][on].max())
    write_values(figures/'values_dip.tex', v)
    print(v)


# ------------------------------------------------------------------------------------------------ steady errors
ERRORS = (('Rm', dict(err=dict(e_rs=0.7))), ('Rp', dict(err=dict(e_rs=1.3))), ('Mm', dict(err=dict(e_lm=0.8))),
          ('Mp', dict(err=dict(e_lm=1.2))), ('Sm', dict(err=dict(e_lsig=0.8))), ('Sp', dict(err=dict(e_lsig=1.2))),
          ('Dm', dict(k_comp=0.5)), ('Dp', dict(k_comp=1.2)), ('N', {}))
SPEEDS = (0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.98)


def steady_error(a):
    kw, w, ctrl = a
    t2 = 5.0
    t_end = t2 + (abs(w - 0.15)/0.1 if w > 0.15 else 4.0) + 4.0
    r = D.run(t_end, first=D.DC, ctrl=dict(w_target=max(w, 0.15), t_target2=t2, w_target2=w, t_lost=1e9, **ctrl), **kw)
    end = r['t'] > t_end - 1.0
    if abs(r['w'][end].mean() - w) > 0.01:                                      # it does not hold that speed
        return np.nan, np.nan, np.nan
    d = r['dang'][end]
    return d.mean(), abs(d - d.mean()).max(), 100*(r['w_h'][end] - r['w'][end]).mean()


def errors(figures, pool):
    o = np.array(pool.map(steady_error, [(kw, w, {}) for w in SPEEDS for _, kw in ERRORS])).reshape(len(SPEEDS), len(ERRORS), 3)
    save(figures/'errors.dat', np.column_stack([SPEEDS, o[:, :, 0]]), 'w ' + ' '.join(n for n, _ in ERRORS))
    at = {(w, n): o[a, b, 0] for a, w in enumerate(SPEEDS) for b, (n, _) in enumerate(ERRORS)}
    write_values(figures/'values_errors.tex', dict(
        [('err' + n, '%.1f' % at[0.10, n]) for n in ('Rm', 'Rp', 'Mm', 'Mp', 'Dm', 'Dp')],
        errLow='%.1f' % max(abs(at[0.05, n]) for n, _ in ERRORS), errMid='%.1f' % max(abs(at[0.15, n]) for n, _ in ERRORS),
        errTop='%.1f' % max(abs(at[0.98, n]) for n, _ in ERRORS)))
    print('angle error [deg]: speed, ' + ' '.join(n for n, _ in ERRORS))
    for w, row in zip(SPEEDS, o[:, :, 0]):
        print('  %.2f ' % w + ' '.join('%6.1f' % x for x in row))


# ------------------------------------------------------------------------------------------------ one error at a time
CASES = (('nominale', {}), ('$\\hat R_s$ $-30$\\,\\%', dict(err=dict(e_rs=0.7))), ('$\\hat R_s$ $+30$\\,\\%', dict(err=dict(e_rs=1.3))),
         ('$\\hat R_r$ $-30$\\,\\%', dict(err=dict(e_rr=0.7))), ('$\\hat R_r$ $+30$\\,\\%', dict(err=dict(e_rr=1.3))),
         ('$\\hat L_m$ $-20$\\,\\%', dict(err=dict(e_lm=0.8))), ('$\\hat L_m$ $+20$\\,\\%', dict(err=dict(e_lm=1.2))),
         ('$\\hat L_\\sigma$ $-20$\\,\\%', dict(err=dict(e_lsig=0.8))), ('$\\hat L_\\sigma$ $+20$\\,\\%', dict(err=dict(e_lsig=1.2))),
         ('tempo morto non compensato', dict(k_comp=0.0)), ('tempo morto compensato al 120\\,\\%', dict(k_comp=1.2)),
         ('offset 1\\,A e $-0{,}5$\\,A', dict(off=(1.0, -0.5))), ('spunto 56\\,Nm', dict(load=dict(t_brk=56.0))),
         ('$J$ 0,8\\,kg\\,m$^2$', dict(load=dict(j=0.8))), ('$J$ 4,9\\,kg\\,m$^2$', dict(load=dict(j=4.9))),
         ('vento a favore, 300\\,giri/min', dict(load=dict(n_wind=300.0), w0=0.2)),
         ('vento contrario, 300\\,giri/min', dict(load=dict(n_wind=-300.0), w0=-0.2)),
         ('aria fredda, $\\rho$ $+18$\\,\\%', dict(load=dict(rho=1.18))))


def one_case(a):
    kw, observer = a
    t_end = 21.0
    r = D.run(t_end, ctrl=dict(observer=observer), **kw)
    t, closed = r['t'], r['mode'] == D.CLOSED
    k0 = len(t) - 1 - np.argmax(~closed[::-1])                                  # last sample before the final closed loop
    late, end = t > t[k0] + 1.0, t > t_end - 1.0
    good = t[-1] > t_end - 0.1 and closed[end].all() and abs(r['w'][end] - r['w_ref'][end]).max() < 0.03
    d = r['dang']
    return (good, abs(d[k0 + 1:][~late[k0 + 1:]]).max(), abs(d[late]).max(), 100*(r['w_h'][end] - r['w'][end]).mean(), r['i'].max(),
            r['tries'][-1], r['w'][end].mean())


def single(figures, pool):
    o = pool.map(one_case, [(kw, obs) for obs in (0, 1) for _, kw in CASES])
    lines, n, shown = [], len(CASES), 12                                        # the last cases do not change the errors
    v = dict(sinWorstO='%.1f' % max(x[2] for x in o[:n]), sinWorstK='%.1f' % max(x[2] for x in o[n:]),
             sinSpeed='%.1f' % max(abs(x[3]) for x in o), sinRestO='%.1f' % max(x[2] for x in o[shown:n]),
             sinRestK='%.1f' % max(x[2] for x in o[n + shown:]), sinFirst=sum(bool(x[0] and not x[5]) for x in o), sinN=n)
    write_values(figures/'values_single.tex', v)
    print(v)
    for j, (name, _) in enumerate(CASES):
        a, b = o[j], o[j + len(CASES)]
        print('%-40s' % name, *('%s first s %5.1f, then %4.1f deg, speed %+.2f %%, i max %.2f, restarts %d, w %.3f |' %
                                ('ok  ' if x[0] else 'FAIL', *x[1:]) for x in (a, b)))

        lines.append('%s & %s & %s \\\\' % (name, *('%s & %s' % (comma('%.1f' % x[2]), signed(x[3])) if x[0] and not x[5]
                                                 else 'non al primo tentativo & --' for x in (a, b))))
    (figures/'table_single.tex').write_text('% written by py/im_fan_cases.py\n' + '\n'.join(lines[:shown]) + '\n')


# ------------------------------------------------------------------------------------------------ random drives
def draw(seed, start, span):
    """One drive: motor parameters known with errors, fan, sensors, wind, speed at the start."""
    u = np.random.default_rng(1000 + seed).uniform
    err = {k: u(*span[k]) for k in ('e_rr', 'e_lm', 'e_lsig', 'e_rs')}
    comp, wind, coast = u(*span['k_comp']), u(-300, 300), u(0.1, 1.0)
    kw = dict(err=err, k_comp=comp, off=(u(-1, 1), u(-1, 1)), gain=u(0.99, 1.01), sat=u(0.0, 0.4), seed=seed,
              load=dict(j=u(0.8, 4.9), t_brk=u(7, 56), n_wind=wind if start == 'wind' else 0.0))
    return dict(kw, w0={'rest': 0.0, 'wind': wind/1500, 'coast': coast}[start])


def one_drive(a):
    seed, start, span, ctrl = a
    t_end = 16.0
    r = D.run(t_end, nout=16, ctrl=dict(w_target=0.4, **ctrl), **draw(seed, start, span))
    end = r['t'] > t_end - 0.5
    good = (r['t'][-1] > t_end - 0.1 and (r['mode'][end] == D.CLOSED).all() and abs(r['dang'][end]).max() < 20
            and abs(r['w'][end] - r['w_ref'][end]).max() < 0.05)
    return good, good and r['tries'][-1] == 0, r['i'].max()


def count(pool, n, start, span, ctrl):
    o = np.array(pool.map(one_drive, [(s, start, span, ctrl) for s in range(n)], chunksize=4))
    return int(o[:, 0].sum()), int(o[:, 1].sum()), o[:, 2].max()


def random(figures, pool, runs=200):
    v = dict(rndN=runs)
    low = dict(WIDE, e_rs=(0.7, 1.0), k_comp=(0.6, 1.0))
    high = dict(WIDE, e_rs=(1.0, 1.3), k_comp=(1.0, 1.2))
    near = dict(WIDE, e_rs=(0.85, 1.15), k_comp=(0.8, 1.2))
    for tag, span, observer, starts in (('W', WIDE, 0, 'rest wind coast'), ('K', WIDE, 1, 'rest wind coast'), ('L', low, 0, 'coast'),
                                        ('H', high, 0, 'coast'), ('N', near, 0, 'coast')):
        for start in starts.split():
            good, first, i_max = count(pool, runs, start, span, dict(observer=observer))
            v['rnd%s%s' % (tag, start.capitalize())] = good
            v['rnd%s%sFirst' % (tag, start.capitalize())] = first
            print('  %s %-5s observer %d: %d of %d, %d at the first attempt, largest current %.2f' % (tag, start, observer, good, runs, first, i_max),
                  flush=True)
    write_values(figures/'values_random.tex', v)


def gain(figures, pool, runs=48):
    lines = []
    for g in (0.02, 0.05, 0.1, 0.2, 0.3):
        o = pool.map(steady_error, [(kw, 0.15, dict(g=g)) for kw in (dict(err=dict(e_lm=0.8)), dict(err=dict(e_lm=1.2)), dict(k_comp=0.5),
                                                                     dict(off=(1.0, -0.5)))])
        good, first, _ = count(pool, runs, 'wind', WIDE, dict(g=g))
        print('  g %.2f: Lm -20 %% %.1f, Lm +20 %% %.1f, half compensation %.1f, offset ripple %.1f deg; starts %d, first attempt %d of %d' %
              (g, o[0][0], o[1][0], o[2][0], o[3][1], good, first, runs))
        cells = [signed(x[0]) if np.isfinite(x[0]) else '--' for x in o[:3]]
        ripple = comma('%.1f' % o[3][1]) if np.isfinite(o[3][1]) else '--'
        lines.append('%s & %s & %s & %d su %d \\\\' % (comma('%.2f' % g), ' & '.join(cells), ripple, first, runs))
    (figures/'table_gain.tex').write_text('% written by py/im_fan_cases.py\n' + '\n'.join(lines) + '\n')


# ------------------------------------------------------------------------------------------------ what the catch needs
RS_ERRORS, CATCH_SPEEDS, COMPS = (0.7, 0.85, 1.0, 1.15, 1.3), (-0.4, 0.2, 0.4, 0.6, 0.8, 1.0), np.arange(0.0, 1.21, 0.1)


def one_catch(a):
    """True if the catch ends with the right speed (5 %) and the flux present; energy in J that has returned to the DC
    link after 0.8 s without the supervision that stops the drive."""
    e_rs, w0, comp = a
    r = D.run(0.8, w0=w0, k_comp=comp, err=dict(e_rs=e_rs), ctrl=dict(t_lost=1e9))
    j = np.argmax(r['mode'] != D.CATCH)
    good = r['mode'][j] != D.CATCH and abs(r['w_h'][j] - r['w'][j]) < 0.05 and r['psi'][j] > 0.5*0.93
    return good, -np.minimum(r['p'], 0).sum()*(r['t'][1] - r['t'][0])*1e3


def window(figures, pool):
    """Smallest share of the voltage error of the inverter that must be compensated, for each error of R_s and each speed:
    from that value up to 1.2 all the catches succeed."""
    grid = [(e, w, c) for e in RS_ERRORS for w in CATCH_SPEEDS for c in COMPS]
    o = np.array(pool.map(one_catch, grid, chunksize=4)).reshape(len(RS_ERRORS), len(CATCH_SPEEDS), len(COMPS), 2)
    ok, energy = o[..., 0] > 0, o[..., 1]
    v = dict(winBack='%.1f' % (energy[~ok].max()/1e3), winGood='%.0f' % energy[ok].max())
    write_values(figures/'values_window.tex', v)
    print(v)
    lines = []
    for j, w in enumerate(CATCH_SPEEDS):
        cells = []
        for e in range(len(RS_ERRORS)):
            bad = np.flatnonzero(~ok[e, j])
            first = 0 if not len(bad) else bad[-1] + 1
            cells.append(comma('%.1f' % COMPS[first]) if first < len(COMPS) else '--')
        lines.append('%s & %s \\\\' % (signed(w), ' & '.join(cells)))
        print('  speed %5.1f: ' % w + '  '.join('Rs %.2f from %s' % x for x in zip(RS_ERRORS, cells)))
    (figures/'table_window.tex').write_text('% written by py/im_fan_cases.py\n' + '\n'.join(lines) + '\n')


# ------------------------------------------------------------------------------------------------ torque against speed
def torque_at_current(m, i, slip):
    """Torque in Nm at steady state with the stator current i and the slip frequency slip (both pu), with saturation."""
    def flux_error(psi):                                                        # psi: rotor flux; its current is all along q
        pm = psi*abs(1 + 1j*m.llr*slip/m.rr)
        g = ((1 - m.ksat) + m.ksat*(pm/m.psi0)**m.nsat)/m.lm
        return psi*abs(g + 1j*slip/m.rr*(1 + m.llr*g)) - i
    return slip*brentq(flux_error, 0.0, 5.0)**2/m.rr*m.tb


def torque(figures, pool):
    """Fan, wind and the torque that the motor can give or oppose in each phase."""
    m, f, c = D.motor(), D.fan(), D.control()
    k = D.known(m)
    w = np.arange(0.0, 1.0001, 0.02)
    air = np.array([D.fan_torque(f, x*m.wb/m.pp) for x in w])
    brake = np.array([torque_at_current(m, c.i_dc, x) for x in np.maximum(w, 1e-4)])     # direct current in the stator
    imposed = max(torque_at_current(m, c.i_if, x) for x in np.arange(0.001, 0.05, 0.0002))
    u = 540/np.sqrt(3)/m.ub*c.u_margin
    limit = []
    for ws in w:                                                                # closed loop: current and voltage limit
        best = 0.0
        for psi in np.arange(0.3, c.psi_ref + 1e-9, 0.005):
            i_d = psi/k.lm
            for i_q in np.sqrt(np.maximum(np.linspace(0.0, c.i_max, 60)**2, 0)):
                i = complex(i_d, i_q)
                if abs(i) <= c.i_max and abs(k.rs*i + 1j*ws*(k.lsig*i + k.kr*psi)) <= u:
                    best = max(best, k.kr*psi*i_q)
        limit.append(best*m.tb)
    save(figures/'torque.dat', np.column_stack([w, air, brake, limit]), 'w fan brake limit')
    wind = max(n for n in range(0, 1500, 10) if (brake[1:] - D.fan(n_wind=n).t_wind + air[1:])[w[1:] <= n/1500 + 0.02].min(initial=1.0) > 0)
    v = dict(tImposed='%.0f' % imposed, tFanLow='%.1f' % D.fan_torque(f, 0.1*m.wb/m.pp),
             tFanFull='%.0f' % air[-1], tLimitLow='%.0f' % limit[5], tLimitFull='%.0f' % limit[-1], tWind=wind)
    write_values(figures/'values_torque.tex', v)
    print(v)


PARTS = dict(data=data, nominal=nominal, catch=catch, dip=dip, errors=errors, single=single, gain=gain, window=window,
             random=random, torque=torque)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('parts', nargs='*', help=' '.join(PARTS))
    ap.add_argument('--figures', type=pathlib.Path, default=pathlib.Path(__file__).parent/'../figures')
    ap.add_argument('--runs', type=int, default=200, help='random drives of each kind')
    arg = ap.parse_args()
    D.run(0.01)                                                                 # compile once, before the processes start
    with multiprocessing.Pool() as workers:
        for part in arg.parts or PARTS:
            print(part, flush=True)
            extra = dict(runs=arg.runs) if part == 'random' else {}
            PARTS[part](arg.figures, workers, **extra)
