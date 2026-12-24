#!/usr/bin/env python3
"""Numbers and figures of the section "Simscape implementation" of permfc_simscape_model.tex.

    python3 pemfc_model.py [--library <root of a clone of pwr-control/library>]

The script holds the equations of the Simscape component pemfc_stack.pemfc_stack of pwr-control/library
(library/foundation/electrochemical/+pemfc_stack/pemfc_stack.ssc) and the parameters of the example of its masked
block (library/masked_models/pem_fuel_cell/pem_fuel_cell_param_example.m): a generic stack, not a product. It
computes the steady-state curve, integrates a load step with and without the recovery of the pressures, and
linearizes the model around a working point. With --library the parameters and the constants typed here are
compared with those of the two MATLAB files of the clone.

Written files: ../values.tex (the numbers of the text), ../figures/pem_fuel_cell/fig_*.pdf, results.txt (the
results and the checks). It needs numpy and matplotlib; a few seconds.
"""
import argparse
import math
import os
import re
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, 'figures', 'pem_fuel_cell')

# ================================================================================ 1. constants and parameters
F = 96485.33212             # Faraday constant [C/mol]
R = 8.314462618             # gas constant [J/(mol K)]
P0 = 1e5                    # standard pressure [Pa]: the pressures of the model are in bar
DH = 285.83e3               # enthalpy of H2 + 1/2 O2 -> H2O (liquid) [J/mol]
DS = 163.30                 # entropy lost by the same reaction [J/(mol K)]
DH_LHV = 241.83e3           # the same enthalpy with the water as vapour [J/mol]
MH2 = 2.01588e-3            # molar mass of hydrogen [kg/mol]
C1 = 0.02                   # oxygen at the catalyst below which the concentration loss is a straight line
P_EPS = 1e-3                # width of the smooth lower limit of the pressures in the logarithm

# pem_fuel_cell_param_example.m: 400 cells of about 300 cm2, hydrogen and air, 70 degC
P = dict(Ncells=400, T=343.15, pH2=1.5, pO2=0.3, A=0.03, i_0=2.2e-4, i_n=0.24, Rohm0=0.08, B=0.03, i_lim=600.0,
         Cdlc=6/400, Va=5e-6, Vc=8e-6, tau_a=0.05, tau_c=0.1, tau_pa=0.1, tau_pc=0.1)
I_RATED = 400.0
STEP = (100.0, 300.0, 20e-6)        # load step of the figure: from [A], to [A], edge [s]


# ============================================================================================ 2. the model
def positive(p):
    """max(p, 0), smooth: the pressures inside the logarithms."""
    return (p + np.sqrt(p*p + P_EPS**2))/2


def e_rev(p, pH2, pO2):
    """Reversible (Nernst) voltage of one cell [V]."""
    return (DH - p['T']*DS)/(2*F) + R*p['T']/(2*F)*np.log(positive(pH2)*np.sqrt(positive(pO2)))


def losses(p, i_f, pO2):
    """Activation and concentration loss of one cell [V] and the slope of their sum on i_f [Ohm]."""
    xa = (i_f + p['i_n'])/(2*p['i_0'])
    act = p['A']*np.arcsinh(xa)
    d_act = p['A']/(2*p['i_0']*np.sqrt(xa*xa + 1))
    c = positive(pO2)/p['pO2'] - i_f/p['i_lim']
    lo = c >= C1
    conc = np.where(lo, -p['B']*np.log(np.where(lo, c, 1.0)), p['B']*(-math.log(C1) + (C1 - c)/C1))
    d_conc = np.where(lo, p['B']/np.where(lo, c, 1.0), p['B']/C1)/p['i_lim']
    return act, conc, d_act + d_conc


def static(p, i):
    """Steady state at the stack current i [A]: dictionary of the terms (pressures at their set values)."""
    i = np.asarray(i, dtype=float)
    e = e_rev(p, p['pH2'], p['pO2']) + 0*i
    act, conc, slope = losses(p, i, p['pO2'])
    u = p['Ncells']*(e - act - conc) - p['Rohm0']*i
    burnt = p['Ncells']*(i + p['i_n'])/(2*F)                         # hydrogen consumed [mol/s]
    with np.errstate(divide='ignore', invalid='ignore'):
        eff = np.where(burnt > 0, u*i/(burnt*DH_LHV), 0.0)
    return dict(i=i, u=u, e=e, act=act, conc=conc, ohm=p['Rohm0']*i/p['Ncells'], p_el=u*i, m_h2=burnt*MH2*1e3,
                q=burnt*DH - u*i, eff=eff, r_ct=p['Ncells']*slope, r_diff=p['Ncells']*slope + p['Rohm0'])


def gas_gain(p, side):
    """K = R*T/(p0*V*z*F) [bar/(A*s)], lag of the supply and recovery time of the anode ('a') or cathode ('c')."""
    if side == 'a':
        return R*p['T']/(P0*p['Va']*2*F), p['tau_a'], p['tau_pa']
    return R*p['T']/(P0*p['Vc']*4*F), p['tau_c'], p['tau_pc']


def dip(k_di, tau, tau_p):
    """Largest fall of a pressure after a current step and its time; k_di = K*step [bar/s]."""
    if abs(tau - tau_p) < 1e-9*tau:
        return k_di*tau/math.e, tau
    ts = tau*tau_p/(tau_p - tau)*math.log(tau_p/tau)
    return k_di*tau*tau_p/(tau_p - tau)*(math.exp(-ts/tau_p) - math.exp(-ts/tau)), ts


def simulate(p, t, i):
    """The component driven by the current i(t) on the time grid t, from steady state: trapezoidal rule.
    Returns u, i_f, uc, pH2*, pO2* on the grid."""
    n = p['Ncells']
    ka, tau_a, tau_pa = gas_gain(p, 'a')
    kc, tau_c, tau_pc = gas_gain(p, 'c')
    ma, mc = i[0], i[0]                                             # net flows as currents: m*z*F [A]
    pa, pc = p['pH2'], p['pO2']
    i_f = i[0]
    act, conc, _ = losses(p, i_f, pc)
    uc = n*float(act + conc)
    out = np.zeros((len(t), 5))
    out[0] = (n*float(e_rev(p, pa, pc)) - uc - p['Rohm0']*i[0], i_f, uc, pa, pc)
    for k in range(1, len(t)):
        h = t[k] - t[k - 1]
        i0, i1 = i[k - 1], i[k]
        ma1 = (ma*(1 - h/(2*tau_a)) + h/(2*tau_a)*(i0 + i1))/(1 + h/(2*tau_a))
        mc1 = (mc*(1 - h/(2*tau_c)) + h/(2*tau_c)*(i0 + i1))/(1 + h/(2*tau_c))
        fa0 = ka*(ma - i0) + (p['pH2'] - pa)/tau_pa
        fc0 = kc*(mc - i0) + (p['pO2'] - pc)/tau_pc
        pa1 = (pa + h/2*(fa0 + ka*(ma1 - i1) + p['pH2']/tau_pa))/(1 + h/(2*tau_pa))
        pc1 = (pc + h/2*(fc0 + kc*(mc1 - i1) + p['pO2']/tau_pc))/(1 + h/(2*tau_pc))
        x = i_f
        for _ in range(60):                                         # Newton on the current of the reaction
            act, conc, slope = losses(p, x, pc1)
            g = n*float(act + conc) - uc - h/(2*p['Cdlc'])*((i1 - x) + (i0 - i_f))
            dx = g/(n*float(slope) + h/(2*p['Cdlc']))
            x -= dx
            if abs(dx) < 1e-12*max(1.0, abs(x)):
                break
        act, conc, _ = losses(p, x, pc1)
        uc, i_f, ma, mc, pa, pc = n*float(act + conc), x, ma1, mc1, pa1, pc1
        out[k] = (n*float(e_rev(p, pa, pc)) - uc - p['Rohm0']*i1, i_f, uc, pa, pc)
    return out


def impedance(p, i, f):
    """Small-signal impedance -du/di [Ohm] at the stack current i [A] and at the frequencies f [Hz]."""
    s = 2j*math.pi*np.asarray(f, dtype=float)
    n = p['Ncells']
    r_ct = float(static(p, i)['r_ct'])
    c = 1 - i/p['i_lim']
    beta = n*p['B']/(max(c, C1)*p['pO2']*r_ct)                      # effect of the oxygen pressure on the loss
    ka, tau_a, tau_pa = gas_gain(p, 'a')
    kc, tau_c, tau_pc = gas_gain(p, 'c')
    ga = ka*tau_a*tau_pa*s/((tau_a*s + 1)*(tau_pa*s + 1))           # -d(pH2*)/di
    gc = kc*tau_c*tau_pc*s/((tau_c*s + 1)*(tau_pc*s + 1))           # -d(pO2*)/di
    nernst = n*R*p['T']/(2*F)*(ga/p['pH2'] + gc/(2*p['pO2']))
    return p['Rohm0'] + r_ct*(1 + beta*gc)/(1 + s*r_ct*p['Cdlc']) + nernst


# ============================================================================================== 3. figures
INK, GREY, LIGHT = '#000000', '#6e6e6e', '#a8a8a8'
TEXT, TEXT2 = '#1a1a1a', '#555555'
plt.rcParams.update({
    'font.size': 8.5, 'font.family': 'sans-serif', 'axes.titlesize': 8.5, 'axes.labelsize': 8.5, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.grid': True, 'grid.color': '#e0e0e0', 'grid.linewidth': 0.6,
    'axes.edgecolor': '#8c8c8c', 'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.labelcolor': TEXT, 'text.color': TEXT, 'lines.linewidth': 1.3,
    'legend.frameon': False, 'pdf.fonttype': 42})
WIDTH = 6.3
DASH, DOT = (0, (4, 1.6)), (0, (1, 1.6))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), metadata={'CreationDate': None})
    plt.close(fig)


def fig_polarization(p):
    """Steady-state curve of the example with its three losses, power and heat."""
    i = np.linspace(0, 640, 1281)
    s = static(p, i)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(WIDTH, 4.9), sharex=True, gridspec_kw={'height_ratios': [1.55, 1]})
    v1 = s['e'] - s['act']
    v2 = v1 - s['ohm']
    cell = s['u']/p['Ncells']
    a1.plot(i, s['e'], color=GREY, lw=1.0, ls=DASH)
    a1.fill_between(i, v1, s['e'], color='#d9d9d9', lw=0)
    a1.fill_between(i, v2, v1, color='#b3b3b3', lw=0)
    a1.fill_between(i, cell, v2, color='#8c8c8c', lw=0)
    a1.plot(i, cell, color=INK)
    a1.text(630, float(s['e'][0]) + 0.02, 'reversible voltage', ha='right', va='bottom', color=TEXT2)
    a1.text(320, 0.97, 'activation', ha='center', va='center')
    a1.text(455, 0.715, 'ohmic', ha='center', va='center')
    a1.annotate('concentration', xy=(563, 0.585), xytext=(478, 0.42), ha='center', va='center',
                arrowprops=dict(arrowstyle='-', color=TEXT2, lw=0.7))
    a1.text(150, 0.66, 'cell voltage', ha='center', va='center')
    a1.axvline(p['i_lim'], color=GREY, lw=0.8, ls=DOT)
    a1.text(p['i_lim'] - 6, 0.08, 'limiting current', ha='right', va='bottom', color=TEXT2)
    a1.set_ylim(0, 1.3)
    a1.set_ylabel('voltage of one cell [V]')
    top = a1.secondary_yaxis('right', functions=(lambda v: v*p['Ncells'], lambda v: v/p['Ncells']))
    top.set_ylabel('voltage of the stack [V]')
    a2.plot(i, s['p_el']/1e3, color=INK, label='electrical power')
    a2.plot(i, s['q']/1e3, color=GREY, ls=DASH, label='heat')
    a2.axvline(p['i_lim'], color=GREY, lw=0.8, ls=DOT)
    a2.set_ylim(0, 300)
    a2.set_xlim(0, 640)
    a2.set_xlabel('current of the stack [A]')
    a2.set_ylabel('power [kW]')
    a2.legend(loc='upper left')
    fig.tight_layout()
    save(fig, 'fig_polarization.pdf')


def step_grid(t_end):
    """Time grid of the load step: fine around the edge at t = 0, coarser afterwards."""
    edge = STEP[2]
    return np.unique(np.concatenate((np.linspace(-0.2, 0, 3), np.linspace(0, edge, 21),
                                     np.arange(edge, 1e-3, 2e-6), np.arange(1e-3, 20e-3, 20e-6),
                                     np.arange(20e-3, t_end + 1e-9, 0.5e-3))))


def fig_step(p, t, i, with_rec, no_rec):
    """Load step: voltage on two time scales and the two pressures, with and without the recovery."""
    fig = plt.figure(figsize=(WIDTH, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    a1, a2, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    a1.plot(t*1e3, with_rec[:, 0], color=INK)
    a1.set_xlim(-1, 8)
    a1.set_xlabel('time [ms]')
    a1.set_ylabel('voltage of the stack [V]')
    a1.set_title('the edge and the double layer', loc='left')
    a2.plot(t, with_rec[:, 0], color=INK)
    a2.set_xlim(-0.1, 1.2)
    a2.set_xlabel('time [s]')
    a2.set_title('the dip of the pressures', loc='left')
    for a in (a1, a2):
        a.set_ylim(255, 315)
    a3.plot(t, no_rec[:, 3]/p['pH2'], color=GREY, ls=DASH)
    a3.plot(t, no_rec[:, 4]/p['pO2'], color=GREY, ls=DASH)
    a3.plot(t, with_rec[:, 3]/p['pH2'], color=INK)
    a3.plot(t, with_rec[:, 4]/p['pO2'], color=INK)
    a3.text(1.19, with_rec[-1, 3]/p['pH2'] + 0.012, 'component', ha='right', va='bottom')
    k_h, k_o = int(np.argmin(with_rec[:, 3])), int(np.argmin(with_rec[:, 4]))
    for k, name in ((k_h, 'hydrogen'), (k_o, 'oxygen')):            # labels left of the step, at the level of the dip
        y = with_rec[k, 3 if name == 'hydrogen' else 4]/(p['pH2'] if name == 'hydrogen' else p['pO2'])
        a3.annotate(name, xy=(t[k], y), xytext=(-0.03, y), ha='right', va='center',
                    arrowprops=dict(arrowstyle='-', color=TEXT2, lw=0.6, shrinkA=1, shrinkB=0))
    a3.text(1.19, no_rec[-1, 3]/p['pH2'] + 0.012, 'hydrogen, without recovery', ha='right', va='bottom', color=TEXT2)
    a3.text(1.19, no_rec[-1, 4]/p['pO2'] + 0.012, 'oxygen, without recovery', ha='right', va='bottom', color=TEXT2)
    a3.set_xlim(-0.2, 1.2)
    a3.set_ylim(0.3, 1.08)
    a3.set_xlabel('time [s]')
    a3.set_ylabel('pressure over its set value')
    fig.tight_layout()
    save(fig, 'fig_step.pdf')


def fig_impedance(p, currents):
    """Small-signal impedance of the stack on the frequency."""
    f = np.logspace(-2, 4.5, 400)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    styles = [(INK, '-'), (GREY, DASH), (LIGHT, '-')]
    for (col, ls), i in zip(styles, currents):
        ax.plot(f, np.abs(impedance(p, i, f)), color=col, ls=ls, label='%g A' % i)
    ax.axhline(p['Rohm0'], color=GREY, lw=0.8, ls=DOT)
    ax.text(0.012, p['Rohm0']*0.93, 'ohmic resistance', ha='left', va='top', color=TEXT2)
    ax.set_xscale('log')
    ax.set_xlim(f[0], f[-1])
    ax.set_ylim(0, 0.4)
    ax.set_xlabel('frequency [Hz]')
    ax.set_ylabel(r'impedance of the stack [$\Omega$]')
    ax.legend(loc='upper right', title='stack current')
    fig.tight_layout()
    save(fig, 'fig_impedance.pdf')


# ================================================================================================= 4. main
class Say:
    """Lines of results.txt, printed as they come; the checks count the failures."""

    def __init__(self):
        self.lines, self.failed = [], 0

    def __call__(self, text):
        self.lines.append(text)
        print(text)

    def check(self, text, ok):
        self.failed += 0 if ok else 1
        self('[%s] %s' % ('ok' if ok else 'FAIL', text))


def library_values(root):
    """Parameters of the example and constants as written in the two MATLAB files of a clone of the library."""
    folder = os.path.join(root, 'library', 'masked_models', 'pem_fuel_cell')
    num = r'([-+0-9.eE/*]+)'
    par, con = {}, {}
    with open(os.path.join(folder, 'pem_fuel_cell_param_example.m'), encoding='utf-8') as f:
        for name, value in re.findall(r'^\s*p\.(\w+)\s*=\s*' + num + r'\s*;', f.read(), re.M):
            par[name] = float(eval(value, {'__builtins__': {}}))    # plain numbers and quotients such as 6/400
    with open(os.path.join(folder, 'private', 'pem_fuel_cell_constants.m'), encoding='utf-8') as f:
        for name, value in re.findall(r'^\s*c\.(\w+)\s*=\s*' + num + r'\s*;', f.read(), re.M):
            con[name] = float(eval(value, {'__builtins__': {}}))
    return par, con


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--library', help='root of a clone of pwr-control/library, to compare the parameters')
    args = ap.parse_args()
    say = Say()
    p = P
    n = p['Ncells']
    V = {}                                                          # macros of values.tex

    def put(name, value, fmt='%g'):
        V[name] = fmt % value

    # ---- the library, when it is there
    if args.library:
        par, con = library_values(args.library)
        mine = dict(p, i_rated=I_RATED)
        say.check('the parameters typed here are those of pem_fuel_cell_param_example.m',
                  set(par) == set(mine) and all(abs(par[k] - mine[k]) <= 1e-12*abs(mine[k]) for k in mine))
        here = dict(F=F, R=R, p0=P0, DH=DH, DS=DS, DH_lhv=DH_LHV, MH2=MH2, x1=1 - C1)
        say.check('the constants typed here are those of pem_fuel_cell_constants.m',
                  set(con) == set(here) and all(abs(con[k] - here[k]) <= 1e-12*abs(here[k]) for k in here))

    # ---- thermodynamics
    e25 = (DH - 298.15*DS)/(2*F)
    e_t = (DH - p['T']*DS)/(2*F)
    e_w = float(e_rev(p, p['pH2'], p['pO2']))
    say('reversible voltage: %.4f V at 25 degC and 1 bar, %.4f V at %.2f degC and 1 bar, %.4f V at %.1f bar of '
        'hydrogen and %.1f bar of oxygen; slope %.3f mV/K; enthalpy over 2F %.3f V'
        % (e25, e_t, p['T'] - 273.15, e_w, p['pH2'], p['pO2'], DS/(2*F)*1e3, DH/(2*F)))
    put('vDH', DH/1e3, '%.2f'); put('vDS', DS, '%.2f'); put('vDG', (DH - 298.15*DS)/1e3, '%.2f')
    put('vEstd', e25, '%.3f'); put('vEhot', e_t, '%.3f'); put('vEwork', e_w, '%.3f')
    put('vKE', DS/(2*F)*1e3, '%.3f'); put('vEth', DH/(2*F), '%.3f')
    put('vTC', p['T'] - 273.15, '%.0f'); put('vT', p['T'], '%.2f')

    # ---- parameters of the example
    for name, macro in (('Ncells', 'vNcells'), ('pH2', 'vpHtwo'), ('pO2', 'vpOtwo'), ('A', 'vA'), ('i_n', 'vin'),
                        ('Rohm0', 'vRohmzero'), ('B', 'vB'), ('i_lim', 'vilim'), ('tau_a', 'vtaua'),
                        ('tau_c', 'vtauc'), ('tau_pa', 'vtaupa'), ('tau_pc', 'vtaupc')):
        put(macro, p[name])                                         # no digits in the name of a macro
    put('vizero', p['i_0']*1e3, '%.2f')                             # [mA]
    put('vCdlc', p['Cdlc']*1e3, '%g')                               # [mF]
    put('vCcell', p['Cdlc']*n, '%g')                                # [F]
    put('vVa', p['Va']*1e6, '%g'); put('vVc', p['Vc']*1e6, '%g')    # [cm^3]
    put('vRcell', p['Rohm0']/n*1e3, '%.2f')                         # [mOhm]
    put('vTafel', p['A']*math.log(10)*1e3, '%.0f')                  # [mV/decade]
    put('vAtheory', R*p['T']/F*1e3, '%.1f')                         # RT/(alpha z F), alpha = 1/2, z = 2 [mV]
    put('vBtheory', R*p['T']/(4*F)*1e3, '%.1f')                     # RT/(4F) [mV]
    put('vIrated', I_RATED, '%.0f')

    # ---- steady state
    pts = static(p, [0.0, 100.0, 300.0, 400.0, p['i_lim'], 640.0])
    say('steady state, i [A]: u [V], P [kW], heat [kW], hydrogen [g/s], efficiency (LHV), r_diff [Ohm]')
    for k in range(len(pts['i'])):
        say('  %5.0f: %7.2f %7.2f %7.2f %6.3f %5.3f %7.4f' % (pts['i'][k], pts['u'][k], pts['p_el'][k]/1e3,
                                                             pts['q'][k]/1e3, pts['m_h2'][k], pts['eff'][k],
                                                             pts['r_diff'][k]))
    for tag, k in (('Zero', 0), ('Low', 1), ('Mid', 2), ('Rated', 3)):
        put('vU' + tag, pts['u'][k], '%.1f'); put('vP' + tag, pts['p_el'][k]/1e3, '%.0f')
        put('vRd' + tag, pts['r_diff'][k]*1e3, '%.0f'); put('vRct' + tag, pts['r_ct'][k]*1e3, '%.0f')
        put('vTau' + tag, pts['r_ct'][k]*p['Cdlc']*1e3, '%.2g')     # [ms]
    put('vTauZero', pts['r_ct'][0]*p['Cdlc'], '%.2f')               # [s]
    put('vTauZeroMs', pts['r_ct'][0]*p['Cdlc']*1e3, '%.0f')
    put('vRctZeroOhm', pts['r_ct'][0], '%.0f')
    put('vUcellZero', pts['u'][0]/n, '%.3f')
    for tag, key, scale, fmt in (('E', 'e', 1, '%.3f'), ('Act', 'act', 1, '%.3f'), ('Ohm', 'ohm', 1, '%.3f'),
                                 ('Conc', 'conc', 1, '%.3f')):
        put('vMid' + tag, pts[key][2]*scale, fmt)
    put('vMidCell', pts['u'][2]/n, '%.3f'); put('vMidHeat', pts['q'][2]/1e3, '%.0f')
    put('vMidHtwo', pts['m_h2'][2], '%.2f'); put('vMidEff', pts['eff'][2]*100, '%.0f')
    put('vRatedEff', pts['eff'][3]*100, '%.0f'); put('vRatedHeat', pts['q'][3]/1e3, '%.0f')
    put('vHeatZero', pts['q'][0], '%.0f')
    put('vSlopeEnd', pts['r_diff'][5], '%.1f')
    i_fine = np.linspace(0, 640, 6401)
    s_fine = static(p, i_fine)
    k_max = int(np.argmax(s_fine['p_el']))
    put('vPmax', s_fine['p_el'][k_max]/1e3, '%.0f'); put('vIPmax', i_fine[k_max], '%.0f')
    say('largest power %.1f kW at %.0f A' % (s_fine['p_el'][k_max]/1e3, i_fine[k_max]))
    slope_num = -np.gradient(s_fine['u'], i_fine)
    inner = (i_fine > 5) & (i_fine < 0.97*p['i_lim'])
    say.check('the slope r_diff of the curve is the numerical one within 0.1 %',
              np.max(np.abs(slope_num[inner]/s_fine['r_diff'][inner] - 1)) < 1e-3)
    rev = static(p, [-5.0])
    put('vUrev', rev['u'][0], '%.0f'); put('vUrevCell', rev['u'][0]/n, '%.2f')
    say('reverse current -5 A: %.1f V (%.3f V per cell)' % (rev['u'][0], rev['u'][0]/n))

    # ---- load step
    i1, i2, edge = STEP
    di = i2 - i1
    t = step_grid(1.5)
    i = np.where(t <= 0, i1, np.where(t >= edge, i2, i1 + di*t/edge))
    rec = simulate(p, t, i)
    none = simulate(dict(p, tau_pa=1e12, tau_pc=1e12), t, i)
    s1, s2 = static(p, [i1]), static(p, [i2])
    at = lambda tx, col, y=rec: float(np.interp(tx, t, y[:, col]))
    ka, tau_a, tau_pa = gas_gain(p, 'a')
    kc, tau_c, tau_pc = gas_gain(p, 'c')
    dip_a, ts_a = dip(ka*di, tau_a, tau_pa)
    dip_c, ts_c = dip(kc*di, tau_c, tau_pc)
    k_min = int(np.argmin(rec[:, 0]))
    say('step %g -> %g A: %.2f V before, %.2f V after the edge, %.2f V after 5 ms, lowest %.2f V at %.3f s, %.2f V '
        'at the end (steady state %.2f V)' % (i1, i2, at(-0.01, 0), at(1.5*edge, 0), at(5e-3, 0), rec[k_min, 0],
                                              t[k_min], rec[-1, 0], s2['u'][0]))
    say('dips: hydrogen %.4f bar at %.4f s (closed form %.4f at %.4f), oxygen %.4f bar at %.4f s (closed form '
        '%.4f at %.4f)' % (p['pH2'] - rec[:, 3].min(), t[int(np.argmin(rec[:, 3]))], dip_a, ts_a,
                           p['pO2'] - rec[:, 4].min(), t[int(np.argmin(rec[:, 4]))], dip_c, ts_c))
    say('without recovery: hydrogen %.4f bar, oxygen %.4f bar below, for good (K*tau*step %.4f, %.4f)'
        % (p['pH2'] - none[-1, 3], p['pO2'] - none[-1, 4], ka*tau_a*di, kc*tau_c*di))
    say.check('the step starts and ends at steady state within 0.01 V',
              abs(at(-0.01, 0) - s1['u'][0]) < 0.01 and abs(rec[-1, 0] - s2['u'][0]) < 0.01)
    say.check('the dips of the integration are those of the closed form within 0.5 %',
              abs((p['pH2'] - rec[:, 3].min())/dip_a - 1) < 5e-3 and abs((p['pO2'] - rec[:, 4].min())/dip_c - 1) < 5e-3)
    say.check('without recovery the pressures stay K*tau*step below their set values within 0.1 %',
              abs((p['pH2'] - none[-1, 3])/(ka*tau_a*di) - 1) < 1e-3 and abs((p['pO2'] - none[-1, 4])/(kc*tau_c*di) - 1) < 1e-3)
    put('vStepFrom', i1, '%.0f'); put('vStepTo', i2, '%.0f'); put('vStepEdge', edge*1e6, '%.0f')
    put('vStepUa', at(-0.01, 0), '%.1f'); put('vStepUb', at(1.5*edge, 0), '%.1f'); put('vStepUc', at(5e-3, 0), '%.1f')
    put('vStepUmin', rec[k_min, 0], '%.1f'); put('vStepTmin', t[k_min], '%.2f'); put('vStepUend', s2['u'][0], '%.1f')
    put('vStepOhm', p['Rohm0']*di, '%.0f'); put('vStepUnder', s2['u'][0] - rec[k_min, 0], '%.1f')
    put('vStepUnderPct', (s2['u'][0] - rec[k_min, 0])/s2['u'][0]*100, '%.1f')
    put('vDipA', dip_a, '%.3f'); put('vDipC', dip_c, '%.3f'); put('vTsA', ts_a*1e3, '%.0f'); put('vTsC', ts_c*1e3, '%.0f')
    put('vDipApct', dip_a/p['pH2']*100, '%.0f'); put('vDipCpct', dip_c/p['pO2']*100, '%.0f')
    put('vKa', ka*1e3, '%.2f'); put('vKc', kc*1e3, '%.2f')          # [mbar/(A*s)]
    put('vOffA', ka*tau_a*di, '%.3f'); put('vOffC', kc*tau_c*di, '%.3f')
    put('vOffApct', ka*tau_a*di/p['pH2']*100, '%.0f'); put('vOffCpct', kc*tau_c*di/p['pO2']*100, '%.0f')
    put('vOffIzero', p['pO2']/(kc*tau_c), '%.0f')                   # current at which the oxygen would be used up
    lam_a = n*R*p['T']/(2*F)*ka*tau_a/p['pH2']
    lam_c = n*R*p['T']/(2*F)*kc*tau_c/(2*p['pO2'])
    put('vLamA', lam_a*1e3, '%.1f'); put('vLamC', lam_c*1e3, '%.1f')    # [mOhm]

    # ---- the cases of the test bench of the block, with the digits of the comparison with Simscape
    ramp_to, ramp_time = 650.0, 325.0
    t_r = np.arange(0, ramp_time + 1e-9, 5e-3)
    i_r = ramp_to/ramp_time*t_r
    err = np.abs(simulate(p, t_r, i_r)[:, 0] - static(p, i_r)['u'])
    err_a, err_b = err[(i_r >= 20) & (i_r <= 500)].max(), err[i_r >= 20].max()
    say('ramp 0 -> %g A in %g s: voltage within %.4f V of the curve from 20 to 500 A, %.4f V up to %g A'
        % (ramp_to, ramp_time, err_a, err_b, ramp_to))
    say.check('on the ramp the voltage is on the steady-state curve within 0.1 V up to 500 A and 1 V beyond',
              err_a < 0.1 and err_b < 1.0)
    put('vTstRampA', err_a, '%.3f'); put('vTstRampB', err_b, '%.2f')
    put('vTstUa', at(-0.01, 0), '%.2f'); put('vTstUb', at(1.5*edge, 0), '%.2f'); put('vTstUc', at(5e-3, 0), '%.2f')
    put('vTstUmin', rec[k_min, 0], '%.2f'); put('vTstTmin', t[k_min], '%.3f'); put('vTstUend', s2['u'][0], '%.2f')
    put('vTstDipA', dip_a, '%.4f'); put('vTstDipC', dip_c, '%.4f')
    put('vTstUzero', static(p, [0.0])['u'][0], '%.2f'); put('vTstUrev', rev['u'][0], '%.2f')

    # ---- small-signal impedance
    f_chk, amp, i_chk = 2.0, 5.0, 300.0
    tt = np.arange(0, 6/f_chk + 1e-12, 1/(f_chk*4000))
    ii = i_chk + amp*np.sin(2*math.pi*f_chk*tt)
    yy = simulate(p, tt, ii)[:, 0]
    last = tt >= 5/f_chk - 1e-12
    w = 2*math.pi*f_chk*tt[last]
    span = tt[last][-1] - tt[last][0]
    trapezoid = getattr(np, 'trapezoid', None) or np.trapz
    z_time = -(2/span)*trapezoid((yy[last] - np.mean(yy[last][:-1]))*(np.sin(w) + 1j*np.cos(w)), tt[last])/amp
    z_lin = complex(impedance(p, i_chk, [f_chk])[0])
    say('impedance at %g A and %g Hz: %.4f Ohm at %.1f deg linearized, %.4f Ohm at %.1f deg from a sine of %g A '
        'integrated in time' % (i_chk, f_chk, abs(z_lin), math.degrees(math.atan2(z_lin.imag, z_lin.real)),
                                abs(z_time), math.degrees(math.atan2(z_time.imag, z_time.real)), amp))
    say.check('the linearized impedance is the one of the model integrated in time within 1 %',
              abs(z_time/z_lin - 1) < 0.01)
    z_lo, z_hi = impedance(p, i_chk, [1e-4, 1e6])
    say.check('the impedance goes from the slope of the curve at low frequency to the ohmic resistance',
              abs(z_lo/float(s2['r_diff'][0]) - 1) < 1e-3 and abs(z_hi/p['Rohm0'] - 1) < 1e-3)
    f_all = np.logspace(-2, 4.5, 2000)
    z_all = np.abs(impedance(p, i_chk, f_all))
    k_top = int(np.argmax(z_all))
    put('vZtop', z_all[k_top]*1e3, '%.0f'); put('vFtop', f_all[k_top], '%.1f')
    put('vZripple', abs(impedance(p, i_chk, [5e3])[0])*1e3, '%.0f')
    put('vFdl', 1/(2*math.pi*float(s2['r_ct'][0])*p['Cdlc']), '%.0f')
    say('at %g A: largest impedance %.4f Ohm at %.2f Hz, %.4f Ohm at 5 kHz, corner of the double layer %.0f Hz'
        % (i_chk, z_all[k_top], f_all[k_top], abs(impedance(p, i_chk, [5e3])[0]),
           1/(2*math.pi*float(s2['r_ct'][0])*p['Cdlc'])))

    # ---- figures
    os.makedirs(FIG, exist_ok=True)
    fig_polarization(p)
    fig_step(p, t, i, rec, none)
    fig_impedance(p, (100.0, 300.0, 500.0))

    say('\n%s' % ('ALL CHECKS PASSED' if not say.failed else '%d CHECKS FAILED' % say.failed))
    with open(os.path.join(ROOT, 'values.tex'), 'w', encoding='utf-8') as f:
        f.write('% written by py/pemfc_model.py: do not change it by hand\n')
        for name, v in V.items():
            f.write('\\newcommand{\\%s}{%s}\n' % (name, v))
    with open(os.path.join(HERE, 'results.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(say.lines) + '\n')
    return 1 if say.failed else 0


if __name__ == '__main__':
    sys.exit(main())
