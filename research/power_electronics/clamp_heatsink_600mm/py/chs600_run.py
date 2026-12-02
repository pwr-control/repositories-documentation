"""
Clamp heatsink in profile G, 248 x 91 mm section, 600 mm long, three press-pack discs (100 mm contact face)
on one face, only the first one (air inlet side) dissipating 1200 W: airflow needed for a 50 K rise between
the inlet air and the face under the disc, with and without a 5 mm copper plate under the disc.
Writes the plotted data (../figures/*.dat), the numbers quoted in the note (../chs600_values.tex) and
results.json next to this script.   Run: python chs600_run.py   (NumPy, SciPy; about 13 min)
"""
import json, os, time
import numpy as np
from scipy.optimize import brentq
from chs600_model import Section, Model, h_cells, h_teertstra, dp_lam, dp_turb, rho_a, cp_a, p, a

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'figures')
P_W, DT = 1200.0, 50.0
RT = DT/P_W                                       # target: 0.0417 K/W at the centre of the face
MARGIN = 1.15                                     # design margin on R (as in clamp_heatsink_thermal)
m3h = 1/3600
sec = Section(Nf=40, L=0.600)
D1 = ((0.100, 1.0), (0.300, 0.0), (0.500, 0.0))  # discs 100, 300, 500 mm from the inlet; the first dissipates
D2 = ((0.100, 0.0), (0.300, 1.0), (0.500, 0.0))
D3 = ((0.100, 0.0), (0.300, 0.0), (0.500, 1.0))
PL = dict(x0=0.005, lp=0.240, m=20)               # copper plate 230 x 240 mm, x = 5...245 mm
CASES = {                                         # name: Model keyword arguments
    'A':  dict(discs=D1),                                         # disc on the aluminium
    'B':  dict(discs=D1, plate=PL),                               # Cu 5 mm, grease, h_c = 20 kW/(m2 K)
    'C':  dict(discs=D1, plate=PL, hc=1e4),
    'D':  dict(discs=D1, plate=PL, hc=5e4),
    'E':  dict(discs=D1, plate=PL, hc=1e9),                       # soldered (no contact resistance)
    'F':  dict(discs=D1, plate=dict(x0=0.005, lp=0.590, m=20)),   # plate under all three discs
    'G':  dict(discs=D1, plate=PL, tcu=0.010),                    # Cu 10 mm
    'H':  dict(discs=D1, plate=PL, tcu=0.010, hc=5e4),
    'Aj': dict(discs=D1, hj=2e4),                                 # module joints 20 kW/(m2 K)
    'Bj': dict(discs=D1, plate=PL, hj=2e4),
    'Ak': dict(discs=D1, kal=170.0),                              # aluminium 170 W/(m K)
    'Bk': dict(discs=D1, plate=PL, kal=170.0),
    'Bc': dict(discs=D1, plate=PL, kcu=340.0),                    # Cu-DHP
    'Am': dict(discs=D2),                                         # dissipating disc in the middle
    'Bm': dict(discs=D2, plate=dict(x0=0.180, lp=0.240, m=20)),
    'Ao': dict(discs=D3),                                         # dissipating disc at the outlet
    'Bo': dict(discs=D3, plate=dict(x0=0.355, lp=0.240, m=20)),
}
_models = {}
def model(name):
    if name not in _models:
        _models[name] = Model(sec, **CASES[name])
    return _models[name]

def hot(res):
    return max(res['discs'], key=lambda d: d['Rmax'])

def R(name, Qh, regime='trans'):
    return hot(model(name).solve(Qh*m3h, regime=regime))

def q_required(name, Rt=RT, regime='trans', lo=150.0, hi=3000.0):
    """Flow [m3/h] at which the centre of the dissipating disc is Rt above the inlet air."""
    f = lambda lq: np.log(R(name, np.exp(lq), regime)['Rmax']/Rt)
    if f(np.log(hi)) > 0:
        return np.inf
    return float(np.exp(brentq(f, np.log(lo), np.log(hi), xtol=2e-4)))

def operating_point(Qh):
    Q = Qh*m3h
    return dict(Q=Qh, V=sec.V(Q), Re=sec.Re(Q), dp_lam=dp_lam(sec, Q), dp_turb=dp_turb(sec, Q),
                dTair=P_W/(rho_a*Q*cp_a))

t0 = time.time()
out = dict(geometry=dict(W=sec.W, L=sec.L, Aff=sec.Aff, sigma=sec.sigma, Dh=sec.Dh, F_rect=sec.F_rect,
                         NuT_rect=sec.NuT_rect, Nf=sec.Nf, Nch=sec.Nch,
                         Q2300=2300*1.7e-5/sec.Dh*sec.Aff*3600, Q1e4=1e4*1.7e-5/sec.Dh*sec.Aff*3600))

# ---- 1. check against clamp_heatsink_thermal (225 x 91 x 250 mm, disc in the middle) ----
s250 = Section(Nf=36, L=0.250); val = []
m250 = Model(s250, discs=((0.125, 1.0),))
for V in (1.0, 4.0, 10.0):
    Q = V*s250.Aff; r_in = m250.solve(Q, mode='inlet')['discs'][0]
    F = s250.F_rect; s250.F_rect = 1.0; r_pp = m250.solve(Q, regime='lam')['discs'][0]; s250.F_rect = F
    r_lam = m250.solve(Q, regime='lam')['discs'][0]; r_tr = m250.solve(Q, regime='trans')['discs'][0]
    val.append(dict(V=V, Q=Q*3600, Re=s250.Re(Q), inlet=[r_in['Ravg'], r_in['Rmax']], pp=[r_pp['Ravg'], r_pp['Rmax']],
                    lam=[r_lam['Ravg'], r_lam['Rmax']], trans=[r_tr['Ravg'], r_tr['Rmax']]))
out['validation'] = val
# Teertstra (h on the inlet air, uniform) applied to the 600 mm heatsink, for comparison
out['teertstra600'] = [dict(Q=Qh, h=h_teertstra(sec, Qh*m3h), Rmax=hot(model('A').solve(Qh*m3h, mode='inlet'))['Rmax'],
                            Rmax_model=R('A', Qh)['Rmax']) for Qh in (300, 600)]
print(f"validation done ({time.time() - t0:.0f} s)")

# ---- 2. airflow for 50 K ----
req = {}
for name in CASES:
    Qr = q_required(name)
    req[name] = operating_point(Qr) if np.isfinite(Qr) else dict(Q=Qr)
    if np.isfinite(Qr):
        rt, rl = R(name, Qr), R(name, Qr, 'lam')
        req[name].update(Ravg=rt['Ravg'], Rmax=rt['Rmax'], Rmax_lam=rl['Rmax'])
    print(f"{name:3s} Q for 50 K: {Qr:7.0f} m3/h ({time.time() - t0:.0f} s)")
for name in ('B', 'E', 'F', 'G', 'H'):
    req[name]['Q_margin'] = q_required(name, RT/MARGIN)
    print(f"{name:3s} Q for 50 K with margin: {req[name]['Q_margin']:7.0f} m3/h")
out['required'] = req
QB = req['B']['Q']
# sensitivity at the airflow of case B
out['sens'] = {}
for name in CASES:
    r = R(name, QB); out['sens'][name] = dict(Rmax=r['Rmax'], Ravg=r['Ravg'])
# laminar correlation at high flow: still above the target
out['lam_high'] = {name: R(name, 1500.0, 'lam')['Rmax'] for name in ('A', 'B', 'G')}
# sensitivity to the convection coefficient: h of eq. (trans) times a factor, at the flow required by A and B
def R_hf(name, Qh, f):
    mdl = model(name); Q = Qh*m3h
    return hot(mdl.solve(Q, h=f*h_cells(sec, Q, mdl.xe)))['Rmax']
hs = {}
for name in ('A', 'B'):
    Qr = req[name]['Q']
    hs[name] = {f'f{f:g}': R_hf(name, Qr, f)/req[name]['Rmax'] - 1 for f in (0.8, 0.9, 1.1, 1.2)}
    hs[name]['inf'] = R_hf(name, Qr, 1e3)*P_W     # channel walls at the local air temperature [K]
for f in (0.8, 1.2):                               # case B: flow for 50 K with h 20 % lower / higher
    fq = lambda lq: np.log(R_hf('B', np.exp(lq), f)/RT)
    hs['B'][f'Q{f:g}'] = float(np.exp(brentq(fq, np.log(150.0), np.log(3000.0), xtol=2e-4)))
out['hsens'] = hs
print(f"h sensitivity done ({time.time() - t0:.0f} s)")

# ---- 3. resistance and pressure drop against flow ----
Qs = [100, 150, 200, 250, 300, 400, 500, 600, 700, 800, 1000, 1200, 1400]
rows = []
for Qh in Qs:
    row = [Qh, sec.V(Qh*m3h), sec.Re(Qh*m3h)]
    for name, reg in (('A', 'lam'), ('A', 'trans'), ('B', 'lam'), ('B', 'trans'), ('G', 'trans')):
        row.append(R(name, Qh, reg)['Rmax'])
    row += [R('B', Qh)['Ravg'], dp_lam(sec, Qh*m3h), dp_turb(sec, Qh*m3h) if sec.Re(Qh*m3h) > 2300 else np.nan]
    rows.append(row)
os.makedirs(FIG, exist_ok=True)
np.savetxt(os.path.join(FIG, 'rq.dat'), rows, fmt='%.6g', comments='',
           header='Q V Re RAlam RAtr RBlam RBtr RGtr RBavg dplam dpturb')
out['curves'] = rows
print(f"curves done ({time.time() - t0:.0f} s)")

# ---- 4. copper plate size at the airflow of case B ----
widths = (9, 13, 17, 20)                            # 2m fin columns: 103.5, 149.5, 195.5, 230 mm
lengths = (110, 130, 150, 170, 190, 215, 240, 440, 590)
grid = []
for lp in lengths:
    x0 = max(0.005, 0.100 - lp/2000)                # centred on the disc while it fits, else from 5 mm
    row = [lp]
    for mm in widths:
        mdl = Model(sec, discs=D1, plate=dict(x0=x0, lp=lp/1000, m=mm))
        row.append(hot(mdl.solve(QB*m3h))['Rmax']*P_W)
    grid.append(row)
np.savetxt(os.path.join(FIG, 'plate.dat'), grid, fmt='%.5g', comments='', header='lp T9 T13 T17 T20')
out['plate'] = dict(widths=[2*mm*p*1e3 for mm in widths], rows=grid, nocopper=R('A', QB)['Rmax']*P_W)
print(f"plate sizes done ({time.time() - t0:.0f} s)")

# ---- 5. temperature field, profiles and budget at the airflow of case B ----
def field(name, Qh):
    mdl = model(name); r = mdl.solve(Qh*m3h)
    T, Ts, Ta = r['T']*P_W, r['Ts']*P_W, r['Ta']*P_W
    ix = hot(r)['imax'][0]
    Ta_cell = 0.5*(np.vstack([np.zeros((1, Ta.shape[1])), Ta[:-1]]) + Ta)      # cell mean air temperature
    Tmix = (Ta_cell*mdl.wch).sum(1)/mdl.wch.sum()
    al_top = T[mdl.itp[:, :, 0]] + 0.0
    cu = mdl.cov
    if cu.any():                                   # aluminium face under the copper: node + half cell
        nb = mdl.icu[:, :, -1]
        qc = np.where(cu, (T[np.where(cu, nb, 0)] - T[mdl.itp[:, :, 0]]) /
                      (mdl.dzc/(2*mdl.kcu) + 1/mdl.hc + mdl.dz/(2*mdl.kal)), 0.0)
        al_top = T[mdl.itp[:, :, 0]] + qc*mdl.dz/(2*mdl.kal)
        cu_bot = np.where(cu, T[np.where(cu, nb, 0)] - qc*mdl.dzc/(2*mdl.kcu), np.nan)
    else:
        al_top = Ts; cu_bot = np.full(Ts.shape, np.nan); qc = np.zeros(Ts.shape)
    root = T[mdl.itp[:, :, -1]]; bot = T[mdl.ibp[:, :, 0]]
    return dict(mdl=mdl, r=r, ix=ix, Ts=Ts, al_top=al_top, cu_bot=cu_bot, qc=qc, root=root, bot=bot,
                Ta_cell=Ta_cell, Tmix=Tmix)

fB = field('B', QB); fA = field('A', QB)
mB, ix = fB['mdl'], fB['ix']
xmm = mB.xc*1e3
Fcum = fB['r']['Ta_mix']*rho_a*QB*m3h*cp_a       # share of the power given to the air up to the end of each cell
xout = mB.xe[1:]*1e3
np.savetxt(os.path.join(FIG, 'prof_x.dat'),
           np.c_[xmm, fB['Ts'][:, 0], fB['al_top'][:, 0], fB['root'][:, 0], fB['bot'][:, 0], fB['Ta_cell'][:, 0],
                 fB['Tmix'], xout, Fcum, fA['Ts'][:, 0], fA['root'][:, 0], fA['Tmix']],
           fmt='%.5g', comments='', header='x Tface Talface Troot Tbot Tairc Tmix xo Fcum TfaceA TrootA TmixA')
ymm = np.r_[-mB.yc[::-1], mB.yc]*1e3
sym = lambda v: np.r_[v[::-1], v]
np.savetxt(os.path.join(FIG, 'prof_y.dat'),
           np.c_[ymm, sym(fB['Ts'][ix]), sym(fB['al_top'][ix]), sym(fB['root'][ix]), sym(fB['bot'][ix]),
                 sym(fA['Ts'][fA['ix']]), sym(fA['root'][fA['ix']])],
           fmt='%.5g', comments='', header='y Tface Talface Troot Tbot TfaceA TrootA')
np.savetxt(os.path.join(FIG, 'hx.dat'),
           np.c_[xmm, h_cells(sec, 200*m3h, mB.xe), h_cells(sec, 400*m3h, mB.xe),
                 h_cells(sec, 700*m3h, mB.xe), h_cells(sec, 700*m3h, mB.xe, 'lam')],
           fmt='%.5g', comments='', header='x h200 h400 h700 h700lam')
def budget(f):
    i = f['ix']; T = f['Ts'][i, 0]
    d = dict(face=T, air_mix=f['Tmix'][i], air_c=f['Ta_cell'][i, 0], root=f['root'][i, 0], al_top=f['al_top'][i, 0])
    d['cu'] = T - f['cu_bot'][i, 0] if f['mdl'].cov[i, 0] else 0.0
    d['contact'] = f['cu_bot'][i, 0] - f['al_top'][i, 0] if f['mdl'].cov[i, 0] else 0.0
    d['al'] = d['al_top'] - d['root']
    d['conv'] = d['root'] - d['air_c']
    d['air_local'] = d['air_c'] - d['air_mix']
    return d
out['budget'] = dict(B=budget(fB), A=budget(fA))
out['field'] = dict(Fcum250=float(np.interp(250, xout, Fcum)), Fcum150=float(np.interp(150, xout, Fcum)),
                    disc2=fB['r']['discs'][1]['Rmax']*P_W, disc3=fB['r']['discs'][2]['Rmax']*P_W,
                    Tout=fB['r']['Ta_mix'][-1]*P_W, balance=fB['r']['balance'],
                    x_hot=float(xmm[ix]), N=int(mB.N), h100=float(np.interp(100, xmm, fB['r']['h'])),
                    mass_cu=0.230*0.240*0.005*8930, mass_cu590=0.230*0.590*0.005*8930)
# grid check at the airflow of case B
gc = {}
for key, kw in (('dx2.5', dict(dx=0.0025)), ('Nz14', dict(Nz=14)), ('Ns20', dict(Ns=20)), ('Nzc4', dict(Nzc=4))):
    gc[key] = hot(Model(sec, **CASES['B'], **kw).solve(QB*m3h))['Rmax']/req['B']['Rmax'] - 1
out['gridcheck'] = gc
print(f"field and checks done ({time.time() - t0:.0f} s)")

json.dump(out, open(os.path.join(HERE, 'results.json'), 'w'), indent=1, default=float)

# ---- 6. numbers quoted in the note ----
vals = {}
def put(name, v, fmt):
    vals[name] = format(v, fmt)
g = out['geometry']
put('W', g['W']*1e3, '.0f'); put('Aff', g['Aff']*1e4, '.1f'); put('sigma', g['sigma'], '.3f')
put('Dh', g['Dh']*1e3, '.2f'); put('Frect', g['F_rect'], '.2f'); put('NuTrect', g['NuT_rect'], '.2f')
put('QReLam', g['Q2300'], '.0f'); put('QReTurb', g['Q1e4'], '.0f'); put('RT', RT, '.4f')
put('RTmargin', RT/MARGIN, '.4f'); put('DTmargin', DT/MARGIN, '.1f')
for name, d in req.items():
    tag = name.replace('j', 'J').replace('k', 'K').replace('c', 'Cu').replace('m', 'M').replace('o', 'O')
    if np.isfinite(d['Q']):
        put('Q' + tag, round(d['Q'], -1), '.0f'); put('V' + tag, d['V'], '.1f'); put('Re' + tag, round(d['Re'], -2), '.0f')
        put('dpl' + tag, round(d['dp_lam'], -1), '.0f'); put('dpt' + tag, round(d['dp_turb'], -1), '.0f')
        put('dTair' + tag, d['dTair'], '.1f'); put('Ravg' + tag, d['Ravg'], '.4f')
        put('DTavg' + tag, d['Ravg']*P_W, '.1f'); put('DTlam' + tag, d['Rmax_lam']*P_W, '.0f')
    if 'Q_margin' in d:
        put('Qm' + tag, round(d['Q_margin'], -1) if np.isfinite(d['Q_margin']) else 0, '.0f')
    s = out['sens'][name]
    put('S' + tag, s['Rmax'], '.4f'); put('SDT' + tag, s['Rmax']*P_W, '.1f')
    put('Sd' + tag, 100*(s['Rmax']/out['sens']['B']['Rmax'] - 1), '+.0f')
for name, v in out['lam_high'].items():
    put('lamHigh' + name, v*P_W, '.0f')
for c in ('A', 'B'):
    put('hinf' + c, hs[c]['inf'], '.0f')
    put('hUpTen' + c, -100*hs[c]['f1.1'], '.0f'); put('hDownTen' + c, 100*hs[c]['f0.9'], '.0f')
    put('hUpTw' + c, -100*hs[c]['f1.2'], '.0f'); put('hDownTw' + c, 100*hs[c]['f0.8'], '.0f')
put('QhLowB', round(hs['B']['Q0.8'], -1), '.0f'); put('QhHighB', round(hs['B']['Q1.2'], -1), '.0f')
b = out['budget']
for c in ('A', 'B'):
    for key in ('face', 'cu', 'contact', 'al', 'conv', 'air_local', 'air_mix'):
        put('bud' + c + key.replace('_', ''), b[c][key], '.1f')
fd = out['field']
put('Fcumtwofifty', 100*fd['Fcum250'], '.0f'); put('Fcumonefifty', 100*fd['Fcum150'], '.0f')
put('discTwo', fd['disc2'], '.0f'); put('discThree', fd['disc3'], '.0f'); put('Tout', fd['Tout'], '.1f')
put('xhot', fd['x_hot'], '.1f'); put('Nunk', fd['N'], 'd'); put('hcento', fd['h100'], '.0f')
put('massCu', fd['mass_cu'], '.1f'); put('massCuLong', fd['mass_cu590'], '.1f')
put('gridMax', 100*max(abs(v) for v in gc.values()), '.1f')
pl = out['plate']
put('plateNoCu', pl['nocopper'], '.1f')
for i, w in enumerate(('Nine', 'Thirteen', 'Seventeen', 'Twenty')):
    put('plShort' + w, pl['rows'][0][1 + i], '.1f'); put('plBase' + w, pl['rows'][6][1 + i], '.1f')
    put('plLong' + w, pl['rows'][8][1 + i], '.1f')
for i, t in enumerate(out['teertstra600']):
    nm = ('Three', 'Six')[i]
    put('teerR' + nm, t['Rmax'], '.4f'); put('modelR' + nm, t['Rmax_model'], '.4f'); put('teerh' + nm, t['h'], '.0f')
with open(os.path.join(HERE, '..', 'chs600_values.tex'), 'w') as fh:
    fh.write('% numbers quoted in clamp_heatsink_600mm_it.tex, written by py/chs600_run.py\n')
    for k, v in vals.items():
        fh.write(f'\\newcommand{{\\ch{k}}}{{{v}}}\n')
print(f"done ({time.time() - t0:.0f} s)")
