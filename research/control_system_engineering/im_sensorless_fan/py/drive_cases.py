#!/usr/bin/env python3
"""Figures and tables of the note that come from the model inv_im_sensorless of the repository modelization-and-control.

    python3 drive_cases.py [parts] [--model FOLDER] [--figures ../figures]

parts: data motors torque errors listen kalman
                                          computed here: C code of the control (ccode) and simulated motor (check) of the model
       checks                             numbers of check/check_drive_output.txt and check_arm_output.txt
       simulink                           results/*.csv, written by the Simulink model
Without a list all of them, less than a minute on four cores. FOLDER is inv_im_sensorless; by default the one of a clone of
modelization-and-control next to repositories-documentation. It needs numpy, scipy, numba, gcc and the repository library (next
to the other two, or PWR_LIBRARY=folder).
"""
import argparse
import csv
import multiprocessing
import pathlib
import re
import sys

import numpy as np
from scipy.optimize import brentq

import ekf

HERE = pathlib.Path(__file__).resolve().parent
EXAMPLE = 'ABB M3BP IE3'                                    # motor of the figures
SHORT = {'ABB M3BP IE2': 'ABB M3BP IE2', 'ABB M3BP IE3': 'ABB M3BP IE3', 'WEG W22 IE2': 'WEG W22 IE2',
         'WEG W22 IE3': 'WEG W22 IE3 (415\\,V)', 'WEG W22 IE4': 'WEG W22 IE4', 'Cantoni 3SIE IE3': 'Cantoni 3SIE IE3'}
N_SYNC = 1500.0


def save(path, rows, header):
    np.savetxt(path, rows, fmt='%.5g', header=header, comments='')


def write(path, text):
    path.write_text('% written by py/drive_cases.py\n' + text)


def write_values(path, values):
    write(path, ''.join('\\setval{%s}{%s}\n' % kv for kv in values.items()))


def up(x, digits=0):
    """Rounded up: for the largest values."""
    return '%.*f' % (digits, np.ceil(np.round(x*10**digits, 6))/10**digits)


def comma(x, digits):
    return ('%.*f' % (digits, x)).replace('.', '{,}')


def table(path, rows):
    write(path, ''.join(' & '.join(r) + ' \\\\\n' for r in rows))


# ----------------------------------------------------------------------------------------------------------------- data
def data(fig, pool):
    """Example motor, base values, constants of the control."""
    q, s = motors.parameters(EXAMPLE), settings()
    t, typ = drive.true_values(EXAMPLE, bars=False), after(0.001)
    started = after(1.0)                                    # leakage measured
    w, ts = 2*np.pi*50, 125e-6
    wc, wn = 2*np.pi*s['f_current'], 2*np.pi*s['f_pll']
    kp = wc*started['lsigma']/w
    tb = 1.5*2*q['ub']/w*q['ib']
    write_values(fig/'values_data.tex', dict(
        dUb='%.1f' % q['ub'], dIb='%.1f' % q['ib'], dTb='%.1f' % tb, dRs='%.4f' % t['rs'], dRr='%.4f' % t['rr'], dLm='%.2f' % t['lm'],
        dLs='%.3f' % t['lsigma'], dTaur='%.2f' % (t['lm']/t['rr']/w), dVpu='%.4f' % (6.0/q['ub']), dUmax='%.3f' % (540/np.sqrt(3)/q['ub']),
        tyRs='%.4f' % typ['rs'], tyRr='%.4f' % typ['rr'], tyLm='%.2f' % typ['lm'], tyLs='%.2f' % typ['lsigma'], stLs='%.2f' % started['lsigma'],
        dKp='%.3f' % kp, dKi='%.1f' % (wc*kp/6), dKo='%.4f' % (wn**2*ts), dKt='%.4f' % (2*s['d_pll']*wn*ts), dPc='%.4f' % (3*w*ts),
        dImax='%.0f' % (s['i_max']*q['ib']), dIlisten='%.0f' % (s['i_listen']*q['ib']), dIbrake='%.0f' % (s['i_brake']*q['ib']),
        dIstart='%.0f' % (s['i_start']*q['ib']), dPmin='%.0f' % (s['p_brake']*1.5*q['ub']*q['ib']),
        dHalf='%.1f' % ((2.0 + q['j'])*N_SYNC*np.pi/30/140), dN='%d' % len(s)))


def settings():
    c = (drive.CODE/'im_drive.c').read_text()
    body = c[c.index('void im_settings_default'):]
    return {k: float(v) for k, v in re.findall(r's->(\w+) = ([\d.]+)f?;', body[:body.index('\n}')])}


def after(t, name=EXAMPLE, **a):
    """Parameters of the control t seconds after it was switched on, rotor at rest; at the beginning those of the nameplate."""
    return drive.run(name, t_end=t, **a)[2]['par']


# --------------------------------------------------------------------------------------------------------------- motors
def motors_table(fig, pool):
    rows, pu, i0 = [], [], []
    for name in motors.CATALOGUE:
        c, q = motors.CATALOGUE[name], motors.parameters(name)
        x = q['i0'] if c[5] is None else c[5]/c[2]
        rows.append([SHORT[name], '%d' % c[1], comma(c[2], 1), comma(c[4][0], 2), ('$%s$' if c[5] else '$\\approx %s$') % comma(x, 2),
                     '$%s$' % comma(c[6], 1), *('$%s$' % comma(q['pu'][k], d) for k, d in (('rs', 3), ('lsigma', 2), ('rr', 3), ('lm', 1))),
                     '$%s$' % comma(q['tr'], 2)])
        pu.append(q['pu'])
        i0.append(x)
    table(fig/'table_motors.tex', rows)
    c = list(motors.CATALOGUE.values())
    v = dict(moIoLow='%.2f' % min(i0), moIoHigh='%.2f' % max(i0), moIsLow='%.1f' % min(x[6] for x in c), moIsHigh='%.1f' % max(x[6] for x in c),
             moSlipLow='%.1f' % min(100*(1 - x[1]/1500) for x in c), moSlipHigh='%.1f' % max(100*(1 - x[1]/1500) for x in c),
             moRrRatio='%.2g' % (max(p['rr'] for p in pu)/min(p['rr'] for p in pu)))
    write_values(fig/'values_motors.tex', v)
    print(v)


# --------------------------------------------------------------------------------------------------------------- torque
def torque_at(q, i, slip):
    """Steady torque [pu] with the current i and the frequency slip [pu] in the rotor, inverse-gamma circuit, saturation as
    in the control: magnetizing current im(psi)."""
    p = q['pu']

    def excess(psi):
        im = psi/p['lm'] if psi < 0.9 else 0.9/p['lm'] + (psi - 0.9)/0.35
        return np.hypot(im, slip*psi/p['rr']) - i
    psi = brentq(excess, 0.0, 5.0)
    return psi*slip*psi/p['rr']


def torque(fig, pool):
    q, s = motors.parameters(EXAMPLE), settings()
    p, tb = q['pu'], 1.5*2*q['ub']/(2*np.pi*50)*q['ib']
    w = np.arange(0.0, 1.0001, 0.02)
    f = drive.load(q['j'])
    air = np.array([f.t_nom*x*x*(1500*np.pi/30/f.w_nom)**2 + f.t_c*np.tanh(x*1e3) for x in w])
    brake = tb*np.array([torque_at(q, s['i_brake'], x) for x in np.maximum(w, 1e-4)])
    imposed = tb*max(torque_at(q, s['i_start'], x) for x in np.arange(0.001, 0.06, 0.0002))
    u, limit = 540/np.sqrt(3)/q['ub']*s['u_margin'], []
    for ws in w:
        best = 0.0
        for psi in np.arange(0.3, s['psi_ref'] + 1e-9, 0.005):
            iq = np.linspace(0, np.sqrt(s['i_max']**2 - (psi/p['lm'])**2), 80)
            v = np.abs(p['rs']*(psi/p['lm'] + 1j*iq) + 1j*ws*(p['lsigma']*(psi/p['lm'] + 1j*iq) + psi))
            best = max(best, np.max(np.where(v <= u, psi*iq, 0.0)))
        limit.append(best*tb)
    save(fig/'torque.dat', np.column_stack([w, air, brake, limit]), 'w fan brake limit')
    t = lambda n: f.t_nom*(n/1500)**2 + f.t_c                                   # torque of a wind that turns the fan at n
    wind = max(n for n in range(0, 1500, 10) if np.all(brake[1:][w[1:] <= n/1500] + air[1:][w[1:] <= n/1500] > t(n)))
    v = dict(tImposed='%.0f' % imposed, tFanLow='%.1f' % air[5], tFanFull='%.0f' % air[-1], tLimitFull='%.0f' % limit[-1], tWind=wind)
    write_values(fig/'values_torque.tex', v)
    print(v)


# --------------------------------------------------------------------------------------------------------------- errors
ERRORS = ('H', dict(warm=1.39)), ('Mm', dict(lm=0.8)), ('Mp', dict(lm=1.2)), ('Sm', dict(lsigma=0.8)), ('Sp', dict(lsigma=1.2)), \
    ('Dm', dict(u_err=0.5)), ('Dp', dict(u_err=1.2)), ('N', {})
SPEEDS = (0.10, 0.12, 0.15, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90, 0.98)


def steady(a):
    """Mean angle error at a speed, with one wrong parameter: start, 15 % of the speed, then the speed asked."""
    e, w, seed = a
    e = dict(e)
    warm = e.pop('warm', None)
    par = drive.true_values(EXAMPLE, bars=False)
    par = dict(par, lm=par['lm']/0.95, lsat=0.35, psi_k=0.9, u_err=6.0/motors.parameters(EXAMPLE)['ub'])
    par = {k: v*e.get(k, 1.0) for k, v in par.items()}
    t1 = 6.0
    t_end = t1 + max(abs(w - 0.15)/0.1, 1.0)*(1.0 if w > 0.15 else 1.6) + 3.5
    s, _, r = drive.run(EXAMPLE, t_end=t_end, n_ref=225.0, change=(t1, 1500*w), par=par, bars=False, ksat=0.05, seed=seed, off=(0.0, 0.0),
                        gain=1.0, warm=(t1 - 0.5, warm) if warm else None)
    end = s['t'] > t_end - 1.0
    ok = r['fault'] == 0 and np.all(s['state'][end] == drive.CLOSED) and abs(s['n'][end].mean()/1500 - w) < 0.012
    return (s['dang'][end].mean(), s['n_hat'][end].mean() - s['n'][end].mean()) if ok else (np.nan, np.nan)


def errors(fig, pool):
    o = np.array(pool.map(steady, [(e, w, 1) for w in SPEEDS for _, e in ERRORS], chunksize=2)).reshape(len(SPEEDS), len(ERRORS), 2)
    names = [n for n, _ in ERRORS]
    save(fig/'errors.dat', np.column_stack([SPEEDS, o[..., 0]]), 'w ' + ' '.join(names))
    print('angle error [deg]: speed, ' + ' '.join(names))
    for w, row in zip(SPEEDS, o[..., 0]):
        print('  %.2f ' % w + ' '.join('%6.1f' % x for x in row))
    at = lambda w: up(np.nanmax(np.abs(o[SPEEDS.index(w), :, 0])), 1)
    write_values(fig/'values_errors.tex', dict(errLow=at(0.10), errMid=at(0.20), errTop=at(0.98)))


# --------------------------------------------------------------------------------------------------------------- listen
def listen(fig, pool):
    """Voltage of the regulators during LISTEN, with the fan at 900 r/min forwards and at 300 r/min backwards."""
    v, t0 = {}, 0.015
    for tag, n0 in (('a', 900.0), ('b', -300.0)):
        s, _, r = drive.run(EXAMPLE, t_end=0.32, n0=n0, n_out=1, fan=dict(j=2.0, t_brk=7.0, t_c=2.0, n_wind=min(n0, 0.0)))
        k = np.flatnonzero((s['state'] == drive.LISTEN) & (s['t'] <= 0.3))
        block = 20                                          # 2.5 ms, as in the control
        k = k[:len(k)//block*block].reshape(-1, block)
        t, x, y = (s[c][k].mean(1) for c in ('t', 'ux', 'uy'))
        keep = t > t0
        save(fig/('listen_%s.dat' % tag), np.column_stack([t, x, y])[keep], 't x y')
        v['li%sN' % tag.upper()], v['li%sE' % tag.upper()] = '%.0f' % abs(s['n'][k[-1, -1]]), '%.0f' % abs(1500*r['listen'][0])
    write_values(fig/'values_listen.tex', v)
    print(v)


# --------------------------------------------------------------------------------------------------------------- kalman
def observers(name):
    """Start with the nameplate only. bemf_obsv is in the loop; the Kalman filter of the library gets the same samples of voltage
    and current and the same parameters, and the true inertia, half and twice of it."""
    s, steps, r = drive.run(name, t_end=17.0, n_out=1)
    q, p = motors.parameters(name), r['par']
    wb, ts = 2*np.pi*50, 125e-6
    tb = 1.5*2*q['ub']/wb*q['ib']
    a = int(round([t for t, c in steps if c == drive.BRAKE][0]/ts))
    late = s['t'][a:] > [t for t, c in steps if c == drive.CLOSED][0] + 1.0
    u, i = np.c_[s['ux'], s['uy']][a:].copy(), np.c_[s['ix'], s['iy']][a:].copy()
    out = [np.abs(s['dang'][a:][late]).max(), (s['n_hat'] - s['n'])[-800:].mean()]
    for j in (1.0, 0.5, 2.0):
        k = ekf.Known(p['rs'], p['lsigma'], 1.0, p['lm'], p['rr']/p['lm'], j*(2.0 + q['j'])*(wb/2)/tb, wb, ts, 1.2)
        o = ekf.observe(u, i, *ekf.noise(k, q['ib']), k)
        d = np.degrees(np.angle(np.exp(1j*(o[:, 0] - s['th'][a:]))))
        out += [np.abs(d[late]).max(), (1500*o[:, 1] - s['n'][a:])[-800:].mean()]
    return out


def kalman(fig, pool):
    r = pool.map(observers, list(motors.CATALOGUE), chunksize=1)
    sign = lambda x: '$%s$' % ('%+.1f' % x).replace('.', '{,}')
    print('largest angle error after the first second [deg] and speed error at the end [r/min]')
    print('  %-18s %14s %20s %20s %20s' % ('', 'bemf_obsv', 'Kalman, true J', 'J/2', '2 J'))
    for name, x in zip(motors.CATALOGUE, r):
        print('  %-18s ' % name + '  '.join('%8.1f %9.1f' % tuple(x[k:k + 2]) for k in range(0, 8, 2)))
    table(fig/'table_kalman.tex', [[SHORT[n], '$%s$' % comma(x[0], 1), sign(x[1]), '$%s$' % comma(x[2], 1), sign(x[3])]
                                   for n, x in zip(motors.CATALOGUE, r)])
    r = np.array(r)
    write_values(fig/'values_kalman_cmp.tex', dict(ekAngle=up(r[:, 2].max()), ekSpeed=up(np.abs(r[:, 3]).max()),
                                                   ekAngleJ=up(r[:, [4, 6]].max()), ekSpeedJ=up(np.abs(r[:, [5, 7]]).max())))


# --------------------------------------------------------------------------------------------------------------- checks
def checks(fig, pool):
    """Tables of check/check_drive_output.txt."""
    text = (MODEL/'check/check_drive_output.txt').read_text()
    row = r'^  (%s) +(one cage|bars) +([\d.]+) +([\d.]+) +(-?[\d.]+) +([\d.]+) +([\d.]+) +([\d.]+) \| +([\d.]+) +([\d.]+) +([\d.]+) +([\d.]+) +([\d.]+)$'
    r = re.findall(row % '|'.join(motors.CATALOGUE), text, re.M)
    assert len(r) == 24, len(r)                             # nameplate only, then measured
    rows, sign = [], lambda x: '$%s$' % ('%+.1f' % x).replace('.', '{,}')
    for name in motors.CATALOGUE:
        a, b = ([x for x in part if x[0] == name and x[1] == 'bars'][0] for part in (r[:12], r[12:]))
        rows.append([SHORT[name], comma(float(a[2]), 0), sign(float(a[3]) - float(a[2])), sign(float(a[4])),
                     *('$%s$' % comma(float(x), 2) for x in b[8:12]), sign(float(b[3]) - float(b[2])), sign(float(b[4]))])
    table(fig/'table_start.tex', rows)
    v = dict(chSpeed=up(max(abs(float(x[3]) - float(x[2])) for x in r[:12]), 1), chAngle=up(max(abs(float(x[4])) for x in r[:12]), 1),
             chSpeedM=up(max(abs(float(x[3]) - float(x[2])) for x in r[12:]), 1), chAngleM=up(max(abs(float(x[4])) for x in r[12:]), 1))
    for k, n in ((10, 'Rr'), (11, 'Lm')):                       # share of the true value, nameplate only
        share = [round(100*float(x[k]) - 100) for x in r[:12]]
        v['ch%sLow' % n], v['ch%sHigh' % n] = '%d' % -min(share), '%d' % max(share)
    lo, hi, lo_brake, hi_brake = (100*float(x) - 100 for x in re.search(
        r'measured over the true one: ([\d.]+) to ([\d.]+) at rest, ([\d.]+) to ([\d.]+) after', text).groups())
    v.update(chLsErr=up(max(-lo, hi)), chLsErrB=up(max(-lo_brake, hi_brake)))
    share = [100*after(0.001, n)['lsigma']/drive.true_values(n, bars=b)['lsigma'] - 100 for n in motors.CATALOGUE for b in (False, True)]
    v.update(tyLsLow='%.0f' % -min(share), tyLsHigh='%.0f' % max(share))
    v['cnFound'], v['cnWrong'] = re.search(r'always if it is not +(\d+) of (\d+)  OK', text).groups()
    v['cnRight'] = re.search(r'never if the motor is connected .*? (\d+) of \1  OK', text).group(1)
    sizes = re.search(r'^sizes.*?all arrive +(\d+) of (\d+)  OK\n.*?angle \[deg\] +([\d.]+), ([\d.]+)  OK', text, re.M | re.S)
    v.update(szGood=sizes.group(1), szAll=sizes.group(2), szSpeed=up(float(sizes.group(3)), 1), szAngle=up(float(sizes.group(4))))
    sixty = re.search(r'60 Hz, from rest .*?r/min +(\d+) to (\d+), angle error up to ([\d.]+) deg', text)
    warm = re.findall(r'^  (?:nameplate|measured) +(\d+) \| +12/ 12 +(-?[\d.]+) to +(-?[\d.]+) +(-?[\d.]+) to +(-?[\d.]+) +([\d.]+)$', text, re.M)
    assert sixty and len(warm) == 4, warm
    v.update(chSixtyLow=sixty.group(1), chSixtyHigh=sixty.group(2), waAngle=up(max(float(x[5]) for x in warm)),
             waSpeed=up(max(abs(float(y)) for x in warm for y in x[1:3])))

    r = re.findall(r'^ +(-?\d+) \| +(-?\d+) to +(-?\d+) \| +(-?[\d.]+) +(-?[\d.]+) +(-?[\d.]+) \| +([\d.]+) +([\d.]+) \| +(\d+)$', text, re.M)
    r = np.array(r, float)
    save(fig/'listen_error.dat', r[np.abs(r[:, 0]) >= 150][:, [0, 3, 4, 5]], 'n median low high')
    runs = int(re.search(r'before the start, (\d+) runs for each speed', text).group(1))
    v.update(liRuns=runs, liFalse='%d' % r[r[:, 0] == 0][0, 8])

    r = re.findall(r'^  (nameplate|measured) +(\S.*?) +\| +(\d+)/ *(\d+) +(\d+)/ *(\d+) +(\d+) +([\d.]+) +([\d.]+)', text, re.M)
    kinds = [('start from rest', 'da fermo'), ('fan turned backwards', 'vento contrario, da 50 a \\SI{400}{giri/min}'),
             ('fan that turns forwards', 'in corsa, da 60 a \\SI{1475}{giri/min}'), ('mains missing', 'rete assente per 10\\,ms--3\\,s, a regime'),
             ('stop and new start', 'marcia tolta per 10\\,ms--4\\,s, a regime')]
    rows = []
    for start, label in kinds:
        a, b = ([x for x in r if x[0] == p and x[1].startswith(start)][0] for p in ('nameplate', 'measured'))
        rows.append([label, a[4], comma(float(a[7]), 0), comma(float(a[8]), 0), b[4], comma(float(b[7]), 0), comma(float(b[8]), 0)])
    table(fig/'table_random.tex', rows)
    v.update(rndN=r[0][3], rndAll=sum(int(x[3]) for x in r), rndGood=sum(int(x[2]) for x in r), rndFirst=sum(int(x[4]) for x in r),
             rndCurrent=max(int(x[6]) for x in r), rndAngle=up(max(float(x[7]) for x in r)), rndSpeed=up(max(float(x[8]) for x in r)))
    text = (MODEL/'check/check_arm_output.txt').read_text()         # emulated Cortex-M33
    code, ram = re.search(r'bemf_obsv ([\d.]+) kB, IM_DRIVE (\d+) bytes', text).groups()
    v.update(armCode=code, armRam=ram, armMost=max(int(x) for x in re.findall(r'(\d+) at most', text)),
             armTime=re.search(r'(\d+) us, +\d+ %', text).group(1))
    write_values(fig/'values_checks.tex', v)
    print(v)


# ------------------------------------------------------------------------------------------------------------- simulink
def read(name):
    with open(MODEL/'results'/(name + '.csv'), newline='') as f:
        rows = list(csv.reader(f))
    return dict(zip(rows[0], np.array(rows[1:], float).T))


def simulink(fig, pool):
    """Figures of the runs of the Simulink model: one row every 60 ms, less for the short ones. Peak current and DC link come from
    the text of run_cases.m, which has seen every sample."""
    ib = motors.parameters(EXAMPLE)['ib']
    text = (MODEL/'results/run_cases_output.txt').read_text()
    peaks = {n: [float(x) for x in v] for n, *v in
             re.findall(r'^(\w+), ABB(?:.*\n){2}.*peak current ([\d.]+) A; DC link (\d+) to (\d+) V', text, re.M)}
    label = dict(rest='da fermo', identify='da fermo, con riconoscimento del motore', wind='vento contrario, \\SI{300}{giri/min}',
                 coast='in corsa a \\SI{900}{giri/min}', dip='rete assente per \\SI{1}{s}', slow_down='da 1475 a \\SI{750}{giri/min}')
    rows, v = [], {}
    for name in (n for n in label if n in peaks):
        x = read(name)
        step = 3 if x['t'][-1] > 9 else 2
        closed = x['state'] == drive.CLOSED
        dang = np.where(closed | (x['state'] == drive.IMPOSED) | (x['state'] == drive.FLUX), x['angle_error'], np.nan)
        est = np.where(closed, x['n_hat'], np.nan)
        if name in ('rest', 'wind', 'dip'):  # the cases with a figure
            save(fig/('sim_%s.dat' % name), np.column_stack([x['t'], x['n'], est, x['n_ref'], x['i']/ib, x['psi'], dang, x['tau_m'],
                                                             x['u_dc'], x['state']])[::step], 't n n_hat n_ref i psi dang tau udc state')
        k = np.r_[0, np.flatnonzero(np.diff(x['state'])) + 1]
        v.update({'sim%s%s%d' % (name.replace('_', '').capitalize(), drive.STATES[int(x['state'][j])].capitalize(),
                                 1 + sum(x['state'][i] == x['state'][j] for i in k if i < j)): '%.2f' % x['t'][j] for j in k})
        first = np.argmax(closed)
        late = closed & (x['t'] > x['t'][first] + 1.0)
        angle, (peak, low, high) = np.abs(x['angle_error'][late]).max(), peaks[name]
        v['sim%sError' % name.replace('_', '').capitalize()] = '%.1f' % abs(x['n_hat'][-1] - x['n'][-1])
        v['sim%sPeak' % name.replace('_', '').capitalize()] = '%.0f' % peak
        rows.append([label[name], '$%s$' % comma(x['t'][k[-1]], 1), '$%s$' % comma(x['n'][-1], 0),
                     '$%s$' % ('%+.1f' % (x['n_hat'][-1] - x['n'][-1])).replace('.', '{,}'), '$%s$' % comma(angle, 1),
                     '$%s$' % comma(peak/ib, 2), '%.0f--%.0f' % (low, high)])
    table(fig/'table_simulink.tex', rows)
    write_values(fig/'values_simulink.tex', v)
    print(v)


PARTS = dict(data=data, motors=motors_table, torque=torque, errors=errors, listen=listen, kalman=kalman, checks=checks, simulink=simulink)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('parts', nargs='*', help=' '.join(PARTS))
    p.add_argument('--model', type=pathlib.Path,
                   default=HERE/'../../../../../modelization-and-control/foundations_of_power_electronics/inv_im_sensorless')
    p.add_argument('--figures', type=pathlib.Path, default=HERE/'../figures')
    a = p.parse_args()
    MODEL = a.model.resolve()
    sys.path.insert(0, str(MODEL/'check'))
    import drive
    import motors
    drive.library()
    with multiprocessing.Pool() as workers:
        for part in a.parts or PARTS:
            print(part, flush=True)
            PARTS[part](a.figures, workers)
