"""Carico monofase da sorgente trifase: compendio dei metodi passivi e del bilanciamento con inserzione di L e C.

Script di accompagnamento della nota single_phase_load_passive_methods.tex
(research/electrical_machines/transformers): riproduce ogni numero citato nella nota e verifica le relazioni chiuse
con un calcolo fasoriale indipendente (python3, sola libreria standard).

    python3 single_phase_load_passive_methods_check.py

Contenuto:
  1. dati e corrente di riferimento I_eq = S/(sqrt(3) U)
  2. correnti di linea in funzione del collegamento (fase alpha della tensione di uscita rispetto a V_1)
  3. collegamenti che mantengono lo squilibrio: tre fili, neutro, potenza installata
  4. metodi che equilibrano senza L e C: Scott con il carico diviso in due, ponte a diodi su carico resistivo
  5. trasformatore di isolamento 400/400 V e effetto della frequenza
  6. inserzione di L e C: rete di Steinmetz, rete di compensazione per un collegamento qualsiasi, soli condensatori
     o soli reattori, bilanciamento parziale con un solo elemento, carico non resistivo, casi particolari
  7. carico variabile: moduli, scarto tra carico e gradino
  8. frequenza: costanti e valori di L e C a 50/3, 50 e 60 Hz; componenti fissi usati a frequenza diversa
  9. conversione elettronica: campo di L e C nel piano potenza-frequenza, DC link del bilanciatore attivo
 10. effetto sulla sorgente: squilibrio di tensione
Ogni relazione chiusa della nota e' confrontata con il calcolo fasoriale tramite assert.
"""
import cmath
import math

SQ3 = math.sqrt(3.0)
A = cmath.exp(2j * math.pi / 3.0)          # operatore a = exp(j 120 deg)


def pr(*args):
    print(*args)


def title(text):
    pr('=' * 100)
    pr(text)


# =============================================================================================== 1. dati
title('1. DATI')
U = 400.0                  # [V] tensione concatenata della sorgente trifase
V = U / SQ3                # [V] tensione di fase
P_MAX = 400e3              # [W] potenza massima del carico monofase resistivo
U_LOAD = 400.0             # [V] tensione nominale del carico (trasformatore 1:1)
FREQS = [('50/3', 50.0 / 3.0), ('50', 50.0), ('60', 60.0)]     # [Hz] frequenze considerate
I_EQ = P_MAX / (SQ3 * U)   # [A] corrente di linea del carico trifase equilibrato di pari potenza
G = P_MAX / U**2           # [S] conduttanza del carico a 400 kW vista tra due fasi
pr(f'U = {U:.0f} V, V = {V:.1f} V, P_max = {P_MAX/1e3:.0f} kW, R_min = {U_LOAD**2 / P_MAX:.2f} ohm')
pr(f'I_eq = S/(sqrt3 U) = {I_EQ:.1f} A')


def sequences(il):
    """Componenti di sequenza diretta, inversa e omopolare di una terna di correnti di linea."""
    return ((il[0] + A * il[1] + A**2 * il[2]) / 3.0, (il[0] + A**2 * il[1] + A * il[2]) / 3.0, sum(il) / 3.0)


def delta_lines(y12, y23, y31):
    """Correnti di linea del triangolo di ammettenze y12, y23, y31 alimentato dalla terna diretta L1-L2-L3."""
    v1, v2, v3 = V, V * A**2, V * A
    i12 = y12 * (v1 - v2)
    i23 = y23 * (v2 - v3)
    i31 = y31 * (v3 - v1)
    il = [i12 - i31, i23 - i12, i31 - i23]
    i_pos, i_neg, _ = sequences(il)
    # componenti di sequenza del triangolo: I+ = (Y12+Y23+Y31) V1, I- = -(a^2 Y12 + Y23 + a Y31) V1
    assert abs(i_pos - (y12 + y23 + y31) * v1) < 1e-6
    assert abs(i_neg + (A**2 * y12 + y23 + A * y31) * v1) < 1e-6
    return il


def load_lines(alpha_deg, s=P_MAX, phi_deg=0.0):
    """Correnti di linea di un carico monofase di potenza s la cui tensione ha fase alpha rispetto a V_1."""
    al, ph = math.radians(alpha_deg), math.radians(phi_deg)
    i_eq = s / (SQ3 * U)
    d = cmath.exp(1j * (al - ph))
    return [2 * i_eq * math.cos(al) * d, 2 * i_eq * math.cos(al + 2 * math.pi / 3) * d,
            2 * i_eq * math.cos(al - 2 * math.pi / 3) * d]


def steinmetz(p, f):
    """Potenza reattiva per ramo, C (tra L2 e L3) e L (tra L3 e L1) per il carico p tra L1 e L2 alla frequenza f."""
    w = 2.0 * math.pi * f
    return p / SQ3, p / (SQ3 * w * U**2), SQ3 * U**2 / (w * p)


def mags(seq):
    return ', '.join(f'{abs(x):.0f}' for x in seq)


def polar(seq):
    return ', '.join(f'{abs(x):.0f} A a {math.degrees(cmath.phase(x)):+.0f} deg' if abs(x) > 1e-6 else '0 A'
                     for x in seq)


# ============================================================================ 2. correnti di linea e collegamento
title('2. CORRENTI DI LINEA IN FUNZIONE DEL COLLEGAMENTO (S = 400 kVA)')
for name, alpha, ref in (('carico tra L1 e L2', 30.0, delta_lines(G, 0, 0)),
                         ('carico tra L2 e L3', -90.0, delta_lines(0, G, 0)),
                         ('carico tra L3 e L1', 150.0, delta_lines(0, 0, G))):
    il = load_lines(alpha)
    assert all(abs(x - y) < 1e-6 for x, y in zip(il, ref))          # formula generale contro triangolo
    pr(f'  alpha = {alpha:+5.0f} deg, {name}: {polar(il)}')
for alpha in (30.0, 0.0, -45.0, 15.0, 75.0):
    il = load_lines(alpha)
    i_pos, i_neg, i_zero = sequences(il)
    assert abs(abs(i_pos) - I_EQ) < 1e-6 and abs(abs(i_neg) - I_EQ) < 1e-6 and abs(i_zero) < 1e-6
    assert abs(sum(abs(x)**2 for x in il) - 2 * (P_MAX / U)**2) < 1e-3
pr('  per ogni alpha: I+ = I- = I_eq, somma dei quadrati 6 I_eq^2 = 2 (S/U)^2')
pr(f'  linea piu\' carica: minimo sqrt3 I_eq = S/U = {SQ3 * I_EQ:.0f} A (alpha = 30 deg + n 60 deg), '
   f'massimo 2 I_eq = {2 * I_EQ:.0f} A (alpha = n 60 deg)')

# ======================================================================== 3. collegamenti con squilibrio mantenuto
title('3. COLLEGAMENTI CHE MANTENGONO LO SQUILIBRIO (S = 400 kVA)')
pr('tre fili:')
pr(f'  1:1:0, carico visto tra L1 e L2 (alpha = 30 deg):   {polar(load_lines(30.0))}')
pr(f'  2:1:1, corrente doppia su L1 (alpha = 0 deg):       {polar(load_lines(0.0))}')
pr(f'  Scott, secondari in serie (alpha = -45 deg):        {polar(load_lines(-45.0))}')
# Scott con i secondari in serie, dal bilancio delle amperspire (teaser 0,866 N1 su L1, principale N1 tra L2 e L3)
k_i = P_MAX / (math.sqrt(2.0) * U)                      # corrente secondaria riportata, S = sqrt2 k U I
scott = [k_i / 0.8660254, -0.5 * k_i / 0.8660254 + k_i, -0.5 * k_i / 0.8660254 - k_i]
assert all(abs(abs(x) - abs(y)) < 0.5 for x, y in zip(scott, load_lines(-45.0)))
pr(f'  Scott in serie, dal bilancio delle amperspire:      {mags(scott)} A')
# due monofase a V (su L1-L2 e L2-L3) con i secondari in opposizione: I12 = +I_eq, I23 = -I_eq
il = [I_EQ, -I_EQ - I_EQ, I_EQ]
i_pos, i_neg, _ = sequences(il)
assert abs(abs(i_pos) - I_EQ) < 1e-6 and abs(abs(i_neg) - I_EQ) < 1e-6
pr(f'  due monofase a V, secondari in opposizione:         {mags(il)} A (1:2:1), uscita sqrt3 k U')
pr('potenza installata / potenza del carico:')
for name, val in (('monofase tra due fasi', 1.0), ('due monofase a V in opposizione', 2 / SQ3),
                  ('Scott, due secondari in serie', math.sqrt(2.0)), ('Yy tra due morsetti', SQ3),
                  ('Dyn tra due fasi', SQ3), ('Dd tra due morsetti, Yd su un lato del triangolo', 2.0),
                  ('Scott, un solo secondario', 2.0), ('due monofase a V, secondari concordi', 2.0),
                  ('Dyn fase-neutro', 3.0)):
    pr(f'  {name:50s} {val:.2f}')
pr('con il neutro:')
for name, il in (('monofase tra fase e neutro', [3 * I_EQ, 0.0, 0.0]),
                 ('tre monofase fase-neutro, secondari in serie [1,-1,-1]', [1.5 * I_EQ, -1.5 * I_EQ, -1.5 * I_EQ])):
    i_pos, i_neg, i_zero = sequences(il)
    assert abs(abs(i_pos) - I_EQ) < 1e-6 and abs(abs(i_neg) - I_EQ) < 1e-6
    pr(f'  {name}: linee {mags(il)} A, neutro {abs(sum(il)):.0f} A, I0 = {abs(i_zero) / I_EQ:.2f} I_eq')

# ===================================================================== 4. metodi che equilibrano senza L e C
title('4. METODI CHE EQUILIBRANO SENZA L E C')
pr('Scott con due carichi resistivi P_T (teaser, alpha = 0) e P_M (principale, alpha = -90 deg):')
for p_t, p_m in ((200e3, 200e3), (300e3, 100e3), (400e3, 0.0)):
    il = [x + y for x, y in zip(load_lines(0.0, p_t), load_lines(-90.0, p_m))]
    i_pos, i_neg, _ = sequences(il)
    assert abs(abs(i_neg) - abs(p_t - p_m) / (SQ3 * U)) < 1e-6 and abs(abs(i_pos) - (p_t + p_m) / (SQ3 * U)) < 1e-6
    pr(f'  P_T = {p_t/1e3:3.0f} kW, P_M = {p_m/1e3:3.0f} kW: linee {mags(il)} A, inversa {abs(i_neg):.0f} A')
vd_rms = math.sqrt(2.0) * math.sqrt(0.5 + 3.0 * SQ3 / (4.0 * math.pi))      # tensione raddrizzata efficace / U_2
pf = vd_rms / math.sqrt(2.0)                                                # fattore di potenza, carico resistivo
pr(f'ponte a diodi a sei impulsi su carico resistivo: U_d,rms/U_2 = {vd_rms:.4f}, fattore di potenza {pf:.3f}, '
   f'THD {100 * math.sqrt(1.0 / pf**2 - 1.0):.0f} %')
pr(f'  U_2 ideale per 400 V sul carico = {U_LOAD / vd_rms:.0f} V, corrente di linea a 400 V = '
   f'{P_MAX / (SQ3 * U * pf):.0f} A, S = {P_MAX / pf / 1e3:.0f} kVA')
thd12 = math.sqrt(sum(1.0 / h**2 for m in range(1, 200) for h in (12 * m - 1, 12 * m + 1)))
pr(f'  dodici impulsi, caso ideale: THD = {100 * thd12:.0f} %')

# ========================================================================= 5. trasformatore di isolamento
title('5. TRASFORMATORE DI ISOLAMENTO 400/400 V')
I_N = P_MAX / U
pr(f'I_1n = I_2n = S_n/U = {I_N:.0f} A')
for u_r, u_x in ((1.2, 3.8), (1.2, 5.9)):
    pr(f'  u_r = {u_r} %, u_x = {u_x} %: caduta a cos(phi) = 1 = u_r + u_x^2/200 = {u_r + u_x**2 / 200:.2f} %')
pr(f'  I_cc = I_n/u_k: {I_N / 0.06 / 1e3:.1f} kA (u_k = 6 %), {I_N / 0.04 / 1e3:.1f} kA (u_k = 4 %)')
pr('  flusso relativo a 50 Hz e tensione fissa (U/f), reattanza di dispersione relativa (f/50):')
for name, f in FREQS:
    pr(f'    f = {name:>4s} Hz: U/f = {U / f:5.2f} V/Hz, flusso {50.0 / f:.2f}, u_x {f / 50.0:.2f}')
pr(f'  tensione massima a 50/3 Hz di un trasformatore 400 V / 50 Hz: {U / 3:.0f} V')
pr(f'  massa a 50/3 Hz rispetto a 50 Hz, prodotto delle aree x3: 3^(3/4) = {3**0.75:.2f}')

# ====================================================================================== 6. inserzione di L e C
title('6. INSERZIONE DI L E C A 400 kW, 50 Hz')
W50 = 2.0 * math.pi * 50.0
Q, C, L = steinmetz(P_MAX, 50.0)
assert abs(W50 * C - G / SQ3) < 1e-12 and abs(1.0 / (W50 * L) - G / SQ3) < 1e-12      # condizione di equilibrio
assert abs(W50**2 * L * C - 1.0) < 1e-12 and abs(math.sqrt(L / C) - SQ3 / G) < 1e-9
il = delta_lines(G, 1j * W50 * C, 1.0 / (1j * W50 * L))
i_pos, i_neg, _ = sequences(il)
assert abs(i_neg) < 1e-6 and all(abs(abs(x) - I_EQ) < 1e-6 for x in il)
pr('rete di Steinmetz, carico tra L1 e L2:')
pr(f'  Q_C = Q_L = P/sqrt3 = {Q/1e3:.1f} kvar, X = sqrt3 R = {SQ3 / G:.4f} ohm, C = {C*1e3:.3f} mF, L = {L*1e3:.3f} mH')
pr(f'  correnti di lato  I12 = {abs(G * U):.0f} A a +30 deg, I23 = {abs(W50 * C * U):.0f} A a 0 deg, '
   f'I31 = {abs(U / (W50 * L)):.0f} A a +60 deg')
pr(f'  correnti di linea: {polar(il)}; energia per elemento Q/w = {Q / W50:.0f} J')

pr('rete di compensazione per un collegamento qualsiasi, B = (2G/3) [cos(2a+30), sin(2a), cos(2a+150)]:')
for name, alpha in (('1:1:0, carico tra L1 e L2', 30.0), ('2:1:1, corrente doppia su L1', 0.0),
                    ('Scott, secondari in serie', -45.0), ('alpha = 15 deg', 15.0), ('alpha = 7,5 deg', 7.5)):
    a2 = math.radians(2 * alpha)
    b = [2 * G / 3 * math.cos(a2 + math.radians(30.0)), 2 * G / 3 * math.sin(a2),
         2 * G / 3 * math.cos(a2 + math.radians(150.0))]
    il = [x + y for x, y in zip(load_lines(alpha), delta_lines(1j * b[0], 1j * b[1], 1j * b[2]))]
    i_pos, i_neg, _ = sequences(il)
    assert abs(i_neg) < 1e-6 and abs(i_pos - I_EQ) < 1e-6 and abs(sum(b)) < 1e-12
    pr(f'  {name:30s}: Q12, Q23, Q31 = ' + ', '.join(f'{x * U**2 / 1e3:+5.0f}' for x in b)
       + f' kvar (+ capacitiva), totale {sum(abs(x) for x in b) * U**2 / 1e3:.0f} kvar = '
       f'{sum(abs(x) for x in b) / G:.3f} P')

pr('famiglia (b, b + G/sqrt3, b - G/sqrt3) per il carico tra L1 e L2:')
for name, b in (('Steinmetz, b = 0', 0.0), ('soli condensatori, b = +G/sqrt3', G / SQ3),
                ('soli reattori, b = -G/sqrt3', -G / SQ3)):
    il = delta_lines(G + 1j * b, 1j * (b + G / SQ3), 1j * (b - G / SQ3))
    i_pos, i_neg, _ = sequences(il)
    assert abs(i_neg) < 1e-6 and abs(abs(i_pos) / I_EQ - math.sqrt(1.0 + 9.0 * (b / G)**2)) < 1e-9
    pr(f'  {name:32s}: Q12, Q23, Q31 = {b * U**2 / 1e3:+.0f}, {(b + G / SQ3) * U**2 / 1e3:+.0f}, '
       f'{(b - G / SQ3) * U**2 / 1e3:+.0f} kvar; linee {mags(il)} A, cos(phi) = {i_pos.real / abs(i_pos):.2f}, '
       f'Q = {3 * V * i_pos.imag / 1e3:+.0f} kvar')

pr('un solo elemento, x = Q/P: I-/I_eq = sqrt(1 - sqrt3 x + x^2), cos(phi) = 1/sqrt(1 + x^2):')
for x in (1.0 / SQ3, SQ3 / 2.0):
    for name, il in ((f'C su L2-L3, {x * P_MAX / 1e3:.0f} kvar', delta_lines(G, 1j * x * G, 0.0)),
                     (f'L su L3-L1, {x * P_MAX / 1e3:.0f} kvar', delta_lines(G, 0.0, -1j * x * G))):
        i_pos, i_neg, _ = sequences(il)
        assert abs(abs(i_neg) / I_EQ - math.sqrt(1.0 - SQ3 * x + x * x)) < 1e-9
        assert abs(i_pos.real / abs(i_pos) - 1.0 / math.sqrt(1.0 + x * x)) < 1e-9
        pr(f'  {name}: linee {mags(il)} A, inversa {100 * abs(i_neg) / I_EQ:.1f} %, '
           f'cos(phi) = {i_pos.real / abs(i_pos):.2f}')

pr('carico non resistivo, phi = 30 deg (Q = P tan(phi)):')
b_l = G * math.tan(math.radians(30.0))
il = delta_lines(G - 1j * b_l, 1j * G / SQ3, -1j * G / SQ3)
i_pos, i_neg, _ = sequences(il)
assert abs(abs(i_neg) - b_l * U**2 / (SQ3 * U)) < 1e-6
pr(f'  senza condensatore sul carico: linee {mags(il)} A, inversa {abs(i_neg):.0f} A = Q/(sqrt3 U)')
il = delta_lines(G - 1j * b_l + 1j * b_l, 1j * G / SQ3, -1j * G / SQ3)
pr(f'  con condensatore Q12 = Q sul carico: linee {mags(il)} A')

pr('casi particolari della rete di Steinmetz:')
il = delta_lines(G, 0.0, 0.0)
pr(f'  solo carico:      linee {mags(il)} A; inversa {abs(sequences(il)[1]):.0f} A')
il = delta_lines(G, 1.0 / (1j * W50 * L), 1j * W50 * C)
pr(f'  L e C scambiati:  linee {mags(il)} A; inversa {abs(sequences(il)[1]):.0f} A '
   f'({abs(sequences(il)[1]) / I_EQ:.2f} I_eq)')
il = delta_lines(0.0, 1j * W50 * C, 1.0 / (1j * W50 * L))
pr(f'  rete a vuoto:     linee {mags(il)} A; diretta {abs(sequences(il)[0]):.1f} A, inversa {abs(sequences(il)[1]):.0f} A')
Q_T = 25e3
il = delta_lines(G - 1j * Q_T / U**2, 1j * W50 * C, 1.0 / (1j * W50 * L))
assert abs(abs(sequences(il)[1]) - Q_T / (SQ3 * U)) < 1e-6
pr(f'  Q_T = 25 kvar del trasformatore non compensati: inversa {abs(sequences(il)[1]):.0f} A; condensatore tra L1 e '
   f'L2 = {Q_T / (W50 * U**2) * 1e6:.0f} uF a 50 Hz')
pr(f'  risonanza con la sorgente: h_r = sqrt(S_cc/Q_C) = {math.sqrt(20e6 / Q):.1f} con S_cc = 20 MVA')

# ====================================================================================== 7. carico variabile
title('7. CARICO VARIABILE')
pr(f'sequenza inversa per kilowatt di scarto: 1/(sqrt3 U) = {1e3 / (SQ3 * U):.3f} A/kW')
for p in (350e3, 450e3):
    il = delta_lines(p / U**2, 1j * W50 * C, 1.0 / (1j * W50 * L))
    i_neg = sequences(il)[1]
    assert abs(abs(i_neg) - abs(p - P_MAX) / (SQ3 * U)) < 1e-6
    assert max(abs(x) for x in il) <= (p + abs(p - P_MAX)) / (SQ3 * U) + 1e-6
    pr(f'  rete per 400 kW, carico {p/1e3:.0f} kW: inversa {abs(i_neg):.0f} A, linee {mags(il)} A')
P_B = P_MAX / 7.0
pr(f'moduli pesati 1-2-4: modulo base {P_B/1e3:.1f} kW, {P_B / SQ3 / 1e3:.0f} kvar per ramo '
   f'(poi {2 * P_B / SQ3 / 1e3:.0f} e {4 * P_B / SQ3 / 1e3:.0f} kvar)')

# ============================================================================================== 8. frequenza
title('8. FREQUENZA')
pr('costanti a 400 V e valori a 400 kW:')
for name, f in FREQS:
    w = 2.0 * math.pi * f
    q, c, l = steinmetz(P_MAX, f)
    pr(f'  f = {name:>4s} Hz: w = {w:6.1f} rad/s, C/P = {1e9 / (SQ3 * w * U**2):6.2f} uF/kW, '
       f'L P = {SQ3 * U**2 / w:6.0f} mH kW, W = {q / w / 1e3:.2f} kJ, psi = {math.sqrt(2.0) * U / w:.2f} V s, '
       f'C = {c*1e3:.2f} mF, L = {l*1e3:.2f} mH')
pr('valori di C [mF] e L [mH] per i gradini da 100 kW:')
for p in (100e3, 200e3, 300e3, 400e3):
    row = f'  P = {p/1e3:3.0f} kW, Q = {p / SQ3 / 1e3:5.1f} kvar, I = {p / (SQ3 * U):3.0f} A |'
    for name, f in FREQS:
        w = 2.0 * math.pi * f
        q, c, l = steinmetz(p, f)
        i_pos, i_neg, _ = sequences(delta_lines(p / U**2, 1j * w * c, 1.0 / (1j * w * l)))
        assert abs(i_neg) < 1e-6 and abs(i_pos.imag) < 1e-6
        row += f' {name:>4s} Hz: C = {c*1e3:5.2f}, L = {l*1e3:5.2f} |'
    pr(row)


def fixed_network(k):
    """Sequenza inversa I-/I_eq e potenza reattiva Q/P (>0 capacitiva) di una rete usata a f = k f0."""
    return abs(k - 1.0) / k * math.sqrt((k * k - k + 1.0) / 3.0), (k * k - 1.0) / (SQ3 * k)


pr('rete dimensionata per f0 e usata a f, 400 kW:')
for name0, f0 in FREQS:
    q, c, l = steinmetz(P_MAX, f0)
    for name, f in FREQS:
        if f == f0:
            continue
        w = 2.0 * math.pi * f
        il = delta_lines(G, 1j * w * c, 1.0 / (1j * w * l))
        i_pos, i_neg, _ = sequences(il)
        i_rel, q_rel = fixed_network(f / f0)
        assert abs(abs(i_neg) / I_EQ - i_rel) < 1e-9 and abs(i_pos.imag / I_EQ - q_rel) < 1e-9
        pr(f'  f0 = {name0:>4s} Hz, f = {name:>4s} Hz: k = {f / f0:.2f}, I-/I_eq = {100 * i_rel:5.1f} %, '
           f'Q/P = {100 * q_rel:+6.1f} %, linea piu\' carica {max(abs(x) for x in il):.0f} A')
i_rel, q_rel = fixed_network(1.01)
pr(f'  scostamento 1 %: I-/I_eq = {100 * i_rel:.2f} % (eps/sqrt3 = {100 * 0.01 / SQ3:.2f} %), '
   f'Q/P = {100 * q_rel:.2f} % (2 eps/sqrt3 = {200 * 0.01 / SQ3:.2f} %)')

# ================================================================================= 9. conversione elettronica
title('9. CONVERSIONE ELETTRONICA')
c_min, c_max = steinmetz(100e3, 60.0)[1], steinmetz(400e3, 50.0 / 3.0)[1]
l_min, l_max = steinmetz(400e3, 60.0)[2], steinmetz(100e3, 50.0 / 3.0)[2]
pr(f'campo dei valori tra 100 kW e 400 kW e tra 50/3 Hz e 60 Hz: C da {c_min*1e3:.2f} a {c_max*1e3:.1f} mF '
   f'({c_max / c_min:.1f}:1), L da {l_min*1e3:.2f} a {l_max*1e3:.1f} mH ({l_max / l_min:.1f}:1)')
U_DC, RIPPLE = 750.0, 0.10       # [V] DC link, ondulazione picco-picco (+-5 %)
pr(f'bilanciatore attivo: {I_EQ:.0f} A per fase, S = {SQ3 * U * I_EQ / 1e3:.0f} kVA; DC link a {U_DC:.0f} V, +-5 %:')
for name, f in FREQS:
    d_e = P_MAX / (2.0 * math.pi * f)
    pr(f'  f = {name:>4s} Hz: 2f = {2 * f:5.1f} Hz, dE = P/w = {d_e / 1e3:.2f} kJ, '
       f'C_dc = {d_e / (U_DC * U_DC * RIPPLE) * 1e3:.1f} mF')
pr(f'inverter monofase della conversione completa: I = P/U = {P_MAX / U_LOAD:.0f} A')

# ================================================================================ 10. effetto sulla sorgente
title('10. EFFETTO SULLA SORGENTE')
pr(f'S_cc per il 2 % con 400 kVA non bilanciati: {P_MAX / 0.02 / 1e6:.0f} MVA')
S_CC = 1000e3 / 0.06
pr(f'a valle di 1000 kVA, u_k = 6 %: S_cc = {S_CC / 1e6:.1f} MVA, squilibrio {100 * P_MAX / S_CC:.1f} %')
pr(f'scarto di 50 kW su 20 MVA: {100 * 50e3 / 20e6:.2f} %')
pr(f'solo condensatore da 231 kvar su L2-L3: inversa {100 / SQ3:.1f} %, squilibrio su 20 MVA '
   f'{100 * P_MAX / SQ3 / 20e6:.2f} %')
pr('=' * 100)
pr('tutte le verifiche superate')
