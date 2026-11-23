#!/usr/bin/env python3
"""Numbers and figure data of the note lit_18_pulse.tex (block lit_18_pulse of pwr-control/library).

The block is not retyped here: the script loads check_lit_18_pulse.py, the reference of the block in the library,
which reads lit_18_pulse.ssc, turns its equations into linear forms and solves them together with sources, loads and
diodes (phasors, or backward Euler with the diodes as switched conductances). Give the root of a clone of
pwr-control/library with --library (default: a folder 'library' next to this repository).

Writes ../values.tex (macros \\lit...), ../figures/*.dat and results.txt next to this file. Numpy only; about 2 min.
Usage:  python lit_18_pulse_note.py [--library <root of the library clone>]
"""
import argparse
import cmath
import importlib.util
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NOTE = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--library', default=os.path.join(NOTE, '..', '..', '..', 'library'))
args = ap.parse_args()
CHK = os.path.join(args.library, 'library', 'foundation', 'electrical_machines', '+lit_18_pulse',
                   'check_lit_18_pulse.py')
spec = importlib.util.spec_from_file_location('chk', CHK)
chk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chk)

model = chk.SscModel(chk.SSC)
P = dict(model.defaults())
PH = chk.PH
SPP = 16000                                    # steps per period, as part D of the reference and the MATLAB test
V = {}                                         # macros of values.tex
OUT = []


def say(s=''):
    print(s)
    OUT.append(s)


def mac(name, value, fmt):
    V[name] = fmt % value


def dat(name, header, cols):
    with open(os.path.join(NOTE, 'figures', name), 'w') as f:
        f.write(' '.join(header) + '\n')
        for row in zip(*cols):
            f.write(' '.join('%.6g' % v for v in row) + '\n')


fr, V1, Sr = P['fr'], P['V1'], P['Sr']
w = 2*math.pi*fr
h = 1/(fr*SPP)
Zb = V1**2/Sr
Lb = Zb/w
Ir = Sr/(math.sqrt(3)*V1)                      # rated line current, rms
C20 = math.cos(math.radians(20))
nx, ny12, ny23 = 2*C20, 2*C20, 1 + 2*C20
cv = ny23/3                                    # bridge voltage / line voltage, ideal

# ------------------------------------------------------------------ closed forms and bases
say('=== closed forms (ideal cores and turns) and bases at the defaults ===')
mac('litCtw', C20, '%.4f')
mac('litNx', nx, '%.4f')
mac('litNyy', ny23, '%.4f')
mac('litCv', cv, '%.4f')
mac('litFa', nx/ny23, '%.3f')
mac('litFb', 1/ny23, '%.3f')
mac('litCuA', (nx/ny23)**2, '%.3f')
mac('litCuB', (1/ny23)**2, '%.3f')
umx = (1 - cv)/nx                                                     # X1-X2 voltage / line phase voltage
u = (1 - cv*cmath.exp(1j*math.radians(20)) + umx)/(1 - ny12*cmath.exp(1j*math.radians(120)))
mac('litUmx', umx, '%.4f')
mac('litUmy', abs(u), '%.3f')
Vph = V1/math.sqrt(3)
i12, i3 = nx/ny23*Ir, Ir/ny23
sx = 0.5*(umx*Vph*i12 + umx*nx*Vph*i3)
sy = 0.5*(abs(u)*Vph*i12 + abs(u)*(ny12 + ny23)*Vph*i3)
mac('litRating', 100*3*(sx + sy)/Sr, '%.1f')
mac('litRatingX', 100*3*sx/Sr, '%.1f')
mac('litRatingY', 100*3*sy/Sr, '%.1f')
coil_v = [umx*Vph, umx*nx*Vph, abs(u)*Vph, abs(u)*ny12*Vph, abs(u)*ny23*Vph]
for nm, v in zip(('XA', 'XB', 'YC', 'YA', 'YB'), coil_v):
    mac('litCoilV' + nm, v, '%.0f')
mac('litIr', Ir, '%.1f')
mac('litIcoilA', i12, '%.1f')
mac('litIcoilB', i3, '%.1f')
mac('litZb', Zb, '%.2f')
mac('litLb', Lb*1e3, '%.1f')
mac('litLs', P['ls']*Lb*1e3, '%.2f')
mac('litLm', P['lm_x']*Lb, '%.1f')
mac('litRfe', P['rfe_x']*Zb/1e3, '%.1f')
loopV, loopI = 1.5*ny23**2, 2*(ny23**2 - ny23 + 1)
mac('litLoopV', loopV, '%.2f')
mac('litLoopI', loopI, '%.2f')
mac('litLoopVmH', loopV*P['ls']*Lb*1e3, '%.1f')
mac('litLoopImH', loopI*P['ls']*Lb*1e3, '%.1f')
mac('litDiHalf', ny23/2, '%.3f')
mac('litDiNyOne', ny23 - 1, '%.3f')
say('  c = %.6f, n_x23 = %.6f, n_y23 = %.6f, coil currents %.4f / %.4f of the line, Cu %.4f / %.4f'
    % (cv, nx, ny23, nx/ny23, 1/ny23, (nx/ny23)**2, (1/ny23)**2))
say('  core voltages / phase voltage: X %.4f, Y %.4f; coil voltages %s V; rating X %.2f %%, Y %.2f %%, LIT %.2f %%'
    % (umx, abs(u), ', '.join('%.0f' % v for v in coil_v), 100*3*sx/Sr, 100*3*sy/Sr, 100*3*(sx + sy)/Sr))
say('  Zb %.3f Ohm, Lb %.2f mH, Ls %.3f mH, Lm %.2f H, Rfe %.1f kOhm, rated line current %.2f A'
    % (Zb, Lb*1e3, P['ls']*Lb*1e3, P['lm_x']*Lb, P['rfe_x']*Zb/1e3, Ir))
say('  loop factors 1.5 n^2 = %.4f, 2 (n^2 - n + 1) = %.4f; at the defaults %.2f / %.2f mH'
    % (loopV, loopI, loopV*P['ls']*Lb*1e3, loopI*P['ls']*Lb*1e3))

# ------------------------------------------------------------------ phasors: sharing and the one-port test
say('\n=== phasors, rated star loads R* = 3 c^2 Zb on the bridge terminals ===')
Rstar = 3*cv**2*Zb
mac('litRstar', Rstar, '%.1f')


def stars(p, ports, R, scale=1.0):
    net = chk.Net()
    chk.add_sources(net, p, scale)
    model.stamp(net, p)
    for j in ports:
        for k in PH:
            net.res('R%d%s' % (j, k), '%s%d' % (k, j), 'n%d' % j, R)
    x = net.phasor(w)
    res = {}
    for j in (1, 2, 3):
        Ij = [x['R%d%s' % (j, k)] if j in ports else 0j for k in PH]
        Vj = [x['v:%s%d' % (k, j)] - (x['v:n%d' % j] if j in ports else 0) for k in PH]
        res[j] = (Ij, Vj)
    IL = [x['src:' + k] for k in PH]
    psi = [abs(x['L:psi(%d)' % m]) for m in range(1, 7)]
    return res, IL, psi


res, IL, _ = stars(P, (1, 2, 3), Rstar)
I = np.array([[abs(c) for c in res[j][0]] for j in (1, 2, 3)])/math.sqrt(2)
Vb = np.array([[abs(c) for c in res[j][1]] for j in (1, 2, 3)])*math.sqrt(3/2)
ph1 = math.degrees(cmath.phase(res[1][0][0]/res[3][0][0]))
ph2 = math.degrees(cmath.phase(res[2][0][0]/res[3][0][0]))
mac('litStarI', I.mean(), '%.1f')
mac('litStarSpread', 100*(I.max() - I.min())/I.mean(), '%.2f')
mac('litStarV', Vb.mean()/1e3, '%.2f')
mac('litStarVr', Vb.mean()/V1, '%.4f')
mac('litStarPhOne', ph1, '%+.2f')
mac('litStarPhTwo', ph2, '%+.2f')
mac('litStarIL', abs(IL[0])/math.sqrt(2), '%.1f')
say('  R* %.2f Ohm: bridge currents %.2f A rms (spread %.3f %%), %.3f kV (%.4f of V1), phases %+.3f / %+.3f deg, line %.2f A'
    % (Rstar, I.mean(), 100*(I.max() - I.min())/I.mean(), Vb.mean()/1e3, Vb.mean()/V1, ph1, ph2, abs(IL[0])/math.sqrt(2)))
one = {}
for ports, tag in (((1,), 'One'), ((2,), 'Two'), ((3,), 'Three'), ((1, 2), 'OneTwo'), ((1, 3), 'OneThree'),
                   ((1, 2, 3), 'All')):
    res, IL, psi = stars(P, ports, Rstar)
    Iport = np.mean([abs(c) for c in res[ports[0]][0]])/math.sqrt(2)
    Vport = np.mean([abs(c) for c in res[ports[0]][1]])*math.sqrt(3/2)
    one[tag] = (Iport, Vport, abs(IL[0])/math.sqrt(2))
    mac('litPort%sI' % tag, Iport, '%.2f' if Iport < 10 else '%.1f')
    mac('litPort%sV' % tag, Vport/1e3, '%.3f' if Vport < 1e3 else '%.2f')
    say('  loaded ports %s: current of port %d %.3f A rms, its line-to-line voltage %.3f kV, line current %.3f A'
        % (ports, ports[0], Iport, Vport/1e3, abs(IL[0])/math.sqrt(2)))

# ------------------------------------------------------------------ time domain, rated, smoothed DC current
Rdc = 95.0                                     # DC side of part D of the reference and of the MATLAB test
say('\n=== time domain: rated power, one smoothed DC current (L 0.5 H + R %.1f Ohm), 12 periods ===' % Rdc)
t0 = time.time()
net, T, X, S, itmax, hh = chk.run_case(model, P, ('rl', Rdc, 0.5), 12, SPP, nrec_per=1)
Ib, ILw, vdc, idd, vd = chk.waveforms(net, X, S)
Id = float(np.mean(X[:, net.idx['ldc']]))
idc = [sum(idd[:, chk.DIODES.index('D%d%s+' % (j, k))] for k in PH).mean() for j in (1, 2, 3)]
H = chk.fourier(ILw[0], range(1, 50))
I1 = abs(H[1])
F = [chk.fourier(Ib[j, 0], [1])[1] for j in range(3)]
iD = idd[:, chk.DIODES.index('D3a+')]
cond = 360*np.mean(iD > 1e-3*iD.max())
Pdc = float(np.mean(vdc*X[:, net.idx['ldc']]))
vL = np.array([chk.fourier(X[:, net.idx['v:' + chk.LINE[k]]], [1])[1] for k in PH])
pf = Pdc/(3*abs(vL[0])/math.sqrt(2)*I1/math.sqrt(2))
thd = math.sqrt(sum(abs(H[k])**2 for k in range(2, 50)))/I1
mac('litRdc', Rdc, '%.0f')
mac('litVdc', np.mean(vdc)/1e3, '%.2f')
mac('litVdcRip', (vdc.max() - vdc.min())/np.mean(vdc)*100, '%.2f')
mac('litId', Id, '%.1f')
mac('litIdOne', idc[0], '%.2f')
mac('litIdTwo', idc[1], '%.2f')
mac('litIdThree', idc[2], '%.2f')
mac('litPdc', Pdc/1e6, '%.3f')
mac('litILone', I1/math.sqrt(2), '%.1f')
mac('litCond', cond, '%.2f')
mac('litTHD', 100*thd, '%.2f')
mac('litPF', pf, '%.4f')
for k in (5, 7, 11, 13, 17, 19, 35, 37):
    mac('litH' + ['', '', '', '', '', 'five', '', 'seven', '', '', '', 'eleven', '', 'thirteen', '', '', '',
                  'seventeen', '', 'nineteen'][k] if k < 20 else 'litH' + {35: 'thirtyfive', 37: 'thirtyseven'}[k],
        100*abs(H[k])/I1, '%.3f' if abs(H[k])/I1 < 0.01 else '%.2f')
sh1 = math.degrees(cmath.phase(F[0]/F[2]))
sh2 = math.degrees(cmath.phase(F[1]/F[2]))
mac('litShOne', sh1, '%+.2f')
mac('litShTwo', sh2, '%+.2f')
say('  run %.1f s: Vdc %.1f V (ripple %.2f %% p-p), Id %.2f A, bridges %.2f / %.2f / %.2f A, Pdc %.4f MW'
    % (time.time() - t0, np.mean(vdc), (vdc.max() - vdc.min())/np.mean(vdc)*100, Id, *idc, Pdc/1e6))
say('  line I1 %.2f A rms, PF %.4f, THD(<50) %.2f %%, D3a+ conduction %.1f deg, shifts %+.3f / %+.3f deg'
    % (I1/math.sqrt(2), pf, 100*thd, cond, sh1, sh2))
say('  line harmonics, % of I1: ' + ', '.join('%d: %.3f' % (k, 100*abs(H[k])/I1) for k in range(2, 50)
                                               if abs(H[k])/I1 > 2e-4))
n = len(T)
dec = n//720
th = (np.arange(n)/n*360)[::dec]
dat('rated_waveforms.dat', ['theta', 'iLa', 'i1a', 'i2a', 'i3a', 'vdc'],
    [th, ILw[0][::dec], Ib[0, 0][::dec], Ib[1, 0][::dec], Ib[2, 0][::dec], vdc[::dec]/1e3])
ref_id = idc

# ------------------------------------------------------------------ start of the sources: cosine against sine
say('\n=== same case with the sources started as sines (line a at zero at t = 0) ===')


def run_custom(p, nper, shift_deg=0.0, dc=None, per_bridge=None, dc_start=False, nrec=None, x0=None):
    """Sources E cos(w t + phi_k - shift); DC side either one RL branch ('rl', R, L) between P and N, or
    per_bridge = (Lb, Rload): each bridge with Lb/2 on DC+ and DC-, the common Rload."""
    net = chk.Net()
    E = math.sqrt(2/3)*p['V1']
    for j, k in enumerate(PH):
        phi = -2*math.pi/3*j - math.radians(shift_deg)
        net.vsrc('src:' + k, chk.LINE[k], 'gnd', (lambda phi: (lambda t: E*math.cos(w*t + phi)))(phi), E)
    model.stamp(net, p)
    if per_bridge is None:
        chk.add_bridges(net)
        net.rl('ldc', 'P', 'N', dc[1], dc[2])
    else:
        Lbr, Rl = per_bridge
        for j in (1, 2, 3):
            for k in PH:
                net.diode('D%d%s+' % (j, k), '%s%d' % (k, j), 'P%d' % j)
                net.diode('D%d%s-' % (j, k), 'N%d' % j, '%s%d' % (k, j))
            net.rl('lp%d' % j, 'P%d' % j, 'P', 1e-4, Lbr/2)
            net.rl('ln%d' % j, 'N', 'N%d' % j, 1e-4, Lbr/2)
        net.res('rload', 'P', 'N', Rl)
    nnet = net.build()
    if dc_start:
        rhs0 = np.zeros(nnet)
        for r, f in net.src:
            rhs0[r] += f(0.0)
        st = np.zeros(len(net.diodes), bool)
        for _ in range(100):
            g = np.where(st, 1e3, 1e-9)
            x0 = np.linalg.solve(net.A + (net.R*g) @ net.E, rhs0)
            v = net.E @ x0
            i = np.where(st, v*1e3, 1e-9*v)
            new = st.copy()
            new[st & (i < 0)] = False
            new[(~st) & (v > 0)] = True
            if (new == st).all():
                break
            st = new
    T, X, S, itmax = chk.transient(net, h, int(round(nper*SPP)), x0=x0, nrec=nrec or SPP)
    return net, T, X, S, x0


net, T, X, S, _ = run_custom(P, 12, shift_deg=90.0, dc=('rl', Rdc, 0.5))
idd, vd = chk.diode_currents(net, X, S)
names = [d[0] for d in net.diodes]
idc_sin = [sum(idd[:, names.index('D%d%s+' % (j, k))] for k in PH).mean() for j in (1, 2, 3)]
dev = [100*(a/b - 1) for a, b in zip(idc_sin, ref_id)]
mac('litSinDevOne', dev[0], '%+.2f')
mac('litSinDevMax', max(abs(d) for d in dev), '%.2f')
say('  bridge DC currents %.3f / %.3f / %.3f A, against the cosine start %+.3f / %+.3f / %+.3f %%' % (*idc_sin, *dev))

# ------------------------------------------------------------------ start from the DC operating point
say('\n=== resistive DC side, %s per bridge, start from zero and from the DC operating point ===' % '5 mH')
Lbr, Rl = 5e-3, 100.0
mac('litPbL', Lbr*1e3, '%.0f')
mac('litPbR', Rl, '%.0f')
cases = {}
for tag, dcs in (('zero', False), ('dc', True)):
    t0 = time.time()
    net, T, X, S, x0 = run_custom(P, 7.2, per_bridge=(Lbr, Rl), dc_start=dcs, nrec=2*SPP)
    idd, vd = chk.diode_currents(net, X, S)
    names = [d[0] for d in net.diodes]
    vout = X[:, net.idx['v:P']] - X[:, net.idx['v:N']]
    ip = {(j, k): idd[:, names.index('D%d%s+' % (j, k))] - idd[:, names.index('D%d%s-' % (j, k))]
          for j in (1, 2, 3) for k in PH}
    cases[tag] = (T, vout, ip)
    means = {key: float(np.mean(v)) for key, v in ip.items()}
    say('  %s start (%.1f s): vout %.1f V mean, %.1f .. %.1f V, iout %.2f A; port means (A): %s'
        % (tag, time.time() - t0, vout.mean(), vout.min(), vout.max(), vout.mean()/Rl,
           ', '.join('%d%s %+.2f' % (j, k, means[(j, k)]) for j in (1, 2, 3) for k in PH)))
    if dcs:
        idd0 = np.zeros(len(net.diodes))
        v0 = net.E @ x0
        st0 = v0 > 0
        i0 = {(j, k): (v0[names.index('D%d%s+' % (j, k))]*1e3 if st0[names.index('D%d%s+' % (j, k))] else 0)
              - (v0[names.index('D%d%s-' % (j, k))]*1e3 if st0[names.index('D%d%s-' % (j, k))] else 0)
              for j in (1, 2, 3) for k in PH}
        say('  DC operating point at t = 0: vout %.1f V; port currents (A): %s'
            % (x0[net.idx['v:P']] - x0[net.idx['v:N']], ', '.join('%d%s %+.1f' % (j, k, i0[(j, k)])
                                                                  for j in (1, 2, 3) for k in PH)))
        mac('litDcZeroVout', (x0[net.idx['v:P']] - x0[net.idx['v:N']])/1e3, '%.2f')
        mac('litDcZeroIthree', i0[(3, 'a')], '%.1f')
        mac('litDcZeroIone', i0[(1, 'a')], '%.1f')
        mac('litDcVout', vout.mean()/1e3, '%.2f')
        mac('litDcVoutMin', vout.min()/1e3, '%.2f')
        mac('litDcVoutMax', vout.max()/1e3, '%.2f')
        mac('litDcIthree', means[(3, 'a')], '%.1f')
        mac('litDcIone', means[(1, 'a')], '%.1f')
    else:
        mac('litZeroVout', vout.mean()/1e3, '%.2f')
        mac('litZeroVoutMin', vout.min()/1e3, '%.2f')
        mac('litZeroVoutMax', vout.max()/1e3, '%.2f')
        mac('litZeroIout', vout.mean()/Rl, '%.1f')
        mac('litZeroMeanMax', max(abs(m) for m in means.values()), '%.2f')
d = 40
Tz, vz, iz = cases['zero']
Td, vdd, idx_ = cases['dc']
dat('start_waveforms.dat', ['t', 'vzero', 'vdc', 'i3zero', 'i3dc', 'i1zero', 'i1dc'],
    [Tz[::d]*1e3, vz[::d]/1e3, vdd[::d]/1e3, iz[(3, 'a')][::d], idx_[(3, 'a')][::d], iz[(1, 'a')][::d],
     idx_[(1, 'a')][::d]])

say('\n=== decay of the DC components after the start from the DC operating point, 300 periods ===')
t0 = time.time()
net, T, X, S, x0 = run_custom(P, 1, per_bridge=(Lbr, Rl), dc_start=True, nrec=SPP)
names = [d[0] for d in net.diodes]
rows = []
x = X[-1]
for m in range(1, 301):
    if m > 1:
        T, X, S, _ = chk.transient(net, h, SPP, x0=x, nrec=SPP)
        x = X[-1]
    if m in (1, 2, 3, 5) or m % 3 == 0:
        idd, vd = chk.diode_currents(net, X, S)
        vout = X[:, net.idx['v:P']] - X[:, net.idx['v:N']]
        i3 = idd[:, names.index('D3a+')] - idd[:, names.index('D3a-')]
        i1 = idd[:, names.index('D1a+')] - idd[:, names.index('D1a-')]
        rows.append((m/fr, i3.mean(), i1.mean(), vout.mean()/1e3, (vout.max() - vout.min())/1e3))
rows = np.array(rows)
dat('start_decay.dat', ['t', 'i3a', 'i1a', 'vout', 'vpp'], rows.T)
for tt in (0.1, 0.5, 1.0, 2.0, 5.0):
    r = rows[np.argmin(abs(rows[:, 0] - tt))]
    say('  t %.3f s: port 3 a mean %+.2f A, port 1 a mean %+.2f A, vout %.3f kV mean, %.3f kV p-p'
        % (r[0], r[1], r[2], r[3], r[4]))
r1, r5 = rows[np.argmin(abs(rows[:, 0] - 1.0))], rows[np.argmin(abs(rows[:, 0] - 5.0))]
r2 = rows[np.argmin(abs(rows[:, 0] - 2.0))]
tau = (r5[0] - r2[0])/math.log(r2[1]/r5[1])
mac('litDecayOne', r1[1], '%.1f')
mac('litDecayFive', r5[1], '%.1f')
mac('litDecayTau', tau, '%.1f')
mac('litDecayVoutFive', r5[3], '%.2f')
say('  time constant of the port 3 mean between 2 s and 5 s: %.2f s (run %.0f s)' % (tau, time.time() - t0))

# ------------------------------------------------------------------ write
with open(os.path.join(NOTE, 'values.tex'), 'w') as f:
    f.write('%% generated by py/lit_18_pulse_note.py: do not edit\n')
    for k in sorted(V):
        f.write('\\newcommand{\\%s}{%s}\n' % (k, V[k]))
with open(os.path.join(HERE, 'results.txt'), 'w') as f:
    f.write('\n'.join(OUT) + '\n')
print('\nwrote values.tex (%d macros), figures/*.dat, py/results.txt' % len(V))
