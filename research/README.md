# research — technical notes by domain

Shorter notes than the reports in `repos_doc`, each in its own folder with the `.tex` source, the
PDF and, where present, the companion script or Simscape component (`.m`, `.py`, `.ssc`,
`.mlx`). English unless marked (IT). Several of the `.ssc` files here are the source of the
components shipped in the [library](https://github.com/pwr-control/library) repository.

## `power_semiconductor_devices`

Physics:
- `physics/solid_state` — *Derivation and physical meaning of the Fermi level in semiconductors*.
- `diode/power_diode` — *Il power diode a giunzione PIN* (IT): carriers, Fermi levels, forward
  conduction, reverse recovery, lifetime control, MPS diodes.
- `diode/charge_control_model` — *Dall'equazione di continuità ambipolare al modello a controllo
  di carica* (IT): why the two-state Lauritzen-Ma form is needed for di/dt-dependent recovery.
- `diode/lauritzen_ma_datasheet_conversion` — *From datasheet data to the Lauritzen-Ma diode
  model* (EN and IT versions, `lauritzen_ma_datasheet_conversion.tex` and
  `lauritzen_ma_datasheet_conversion_it.tex`): theory of the two-charge model on a current ramp of any length (peak reverse current in
  closed form with the Lambert function, long-ramp and abrupt limits), recovery-time conventions and
  softness, conversion from $I_{rr}$, $Q_{rr}$, $t_{rr}$ to $\tau$ and $T_M$ with a convergent
  iteration and a criterion for the long-ramp closed form, sensitivity to the data, forward and
  blocking parameters, what the model cannot reproduce (slope and forward-current laws), two worked
  examples checked in a simulated commutation cell; `lm_conversion_calc.py` reproduces every number
  and figure (relations in the module `lm_conversion.py`).
- `diode/power_diode_fundamentals` — *Fundamentals of semiconductor devices: the power diode* (EN
  and IT versions, `power_diode_fundamentals.tex` and `power_diode_fundamentals_it.tex`): one
  document that collects the three diode notes above and harmonises them with a single notation.
  Device physics of the PIN structure (junction, blocking design of the base, ambipolar diffusion,
  catenary profile, exact drop on the modulated base, forward voltage, emitter recombination),
  reverse recovery and charge-control model, Lauritzen-Ma model with the conversion of datasheet
  data, technologies and the diode in the converter; an appendix maps the symbols to the three
  source notes and lists what was corrected or made precise. `power_diode_fundamentals_calc.py`
  reproduces the numbers it adds and draws every plot, in black and white with markers and in both
  languages (those of the two-charge model with the functions of `lm_conversion_calc.py`); the
  numbers of the two-charge model are read from the `lauritzen_ma_datasheet_conversion` folder.
- `power_mosfet/body_diode_lauritzen_ma` — *The body diode of a power MOSFET as a Lauritzen-Ma
  diode* (`body_diode_lauritzen_ma.tex`): parameter extraction from the datasheet of a low-voltage
  MOSFET, written to stand alone. The reverse recovery test charges $C_{oss}$, so the datasheet
  $Q_{rr}$ is the stored charge plus $Q_{oss}(V_R)$ (one half to five sixths of it for 100 V
  devices); the capacitive floor of the test; what the peak current and the recovery time contain
  under two driver limits (slope kept, Miller plateau); conversion from $Q_{rr}-Q_{oss}$ and
  $t_{rr}$, bracketing from the charge alone, the error of not subtracting the output charge;
  worked example IPT015N10N5 checked and refined in a simulated test with the complete device,
  IRFB4110 (two temperatures) and STP30N10F7; the channel in parallel, dead time, temperature,
  slope of the application, devices for which the model is not the right tool, procedure.
  `body_diode_calc.py` reproduces every number and figure (relations in `body_diode_lm.py`, on
  top of `lm_conversion.py` of the `lauritzen_ma_datasheet_conversion` folder).
- `igbt/igbt_fermi_levels`, `thyristor/thyristor_fermi_levels` — band diagrams with Fermi and
  quasi-Fermi levels in the rest, blocking and conduction states (IT).
- `thyristor/thyristor` — *Il tiristore (SCR): principio di funzionamento e fisica del
  dispositivo* (IT): two-transistor model linked to the datasheet parameters.
- `gto_igct` — *GTO and IGCT thyristors: device principles, switching behaviour and gate driver
  design*, with bibliography.

Simscape device models:
- `igbt/igbt_dyn` — *Modelli Simscape per la dinamica di commutazione: diode_rr e igbt_dyn* (IT).
- `power_mosfet/pwr_mosfet_dyn` — *Modello Simscape mos_dyn* (IT), with `mos_dyn.ssc`.
- `igbt/igbt_ssc_model` — *A simplified Simscape IGBT model with single-point switching energies
  and thermal ports*, with `igbt_simple.ssc` and `igbt_simple_2th.ssc`.
- `power_mosfet/pwr_mosfet_simple` — *mos_simple_2th: a simplified power MOSFET loss model*,
  with `mos_simple_2th.ssc`.
- `thyristor/thyristor_ssc_model` — *A Simscape language thyristor model with reverse recovery*
  (Lauritzen-Ma dynamics, latching logic, tq constraint), with `thyristor_rr.ssc`.
- `tvs_clamp` — *Active clamping of high-voltage IGBTs* (earlier copy of the note under
  `power_electronics/active_clamping`), with `tvs_clamp.ssc`.
- `mosfet/mosfet_dyn` — PDF of the `mos_dyn` note only.

Gate drivers and snubbers:
- `thyristor/thyristor_driver` — *Design guidelines for thyristor gate drivers* (EN and IT
  versions) with four driver topologies and a 6.5 kV / 2.6 kA press-pack example;
  `firing_channel.tex` is a circuitikz schematic of one firing channel.
- `snubbers` — three notes: snubber design guidelines for a half-bridge leg with FZ2400R33HE4
  modules; snubbers in paralleled 5SNA 1000G650300 modules; RC snubber for high-power three-phase
  diode bridges (IT, 690 V / 4 kA example).

Thermal models:
- `thermal/foster_to_cauer` — *From the Foster to the Cauer thermal network of a power device* (EN and IT
  versions, `foster_to_cauer.tex` and `foster_to_cauer_it.tex`):
  the transformation `foster_to_cauer()` from the datasheet Foster table of $Z_{th(j-c)}$ to the
  Cauer ladder by continued-fraction expansion, each step with its line of code, why the elements
  are positive and unique, the closed form of the first section, the invariants that check a
  conversion and the inverse by eigenvalues; numerical accuracy of the polynomial expansion against
  a 200-digit reference and a stable bidiagonalization for many terms; the split of the double-side
  impedance into one ladder per side with the single-side resistances; why a Foster network must not
  be connected to a heat sink or a busbar; a check against a press-pack with known layers (structure
  functions, what a fitted ladder does not contain); worked examples on a 2 kV diode and a 1.8 kV
  thyristor in press-pack, the diode clamped between two copper bars; `foster_cauer_calc.py`
  reproduces every number and figure of both versions (relations and a thermal network solver in the
  module `foster_cauer.py`).

## `power_electronics`

Converters and control:
- `single_phase_afe_traction_line` — *Convertitore di rete monofase 250 kW per l'immissione di
  energia eolica in rete di trazione 16.7 Hz* (IT) and *Energy-based control of a full-bridge
  active power decoupling circuit for a 350 kW single-phase AFE*.
- `single_phase_inverter` — phase relation between the line quantities at ω and the DC-link
  ripple at 2ω.
- `dead_time` — *Dead time in voltage source converters*: symmetric and asymmetric insertion,
  harmonic effects with emphasis on even harmonics, compensation.
- `mpc_three_phase_ttype_inverter_fpga` — *FCS-MPC for a three-level T-type inverter: FPGA
  implementation on Xilinx Zynq-7000*.
- `buck_boost_converter` — steady-state analysis: inductor and output current versus duty cycle.
- `upqc` — *A flipped unified power quality conditioner for active distribution networks*
  (PCIM-style paper).
- `converter_nomenclature` — *Nomenclature of line-commutated converter connections* (DIN 41761,
  IEC 60146, ANSI/IEEE, AFE/AIC).
- `LRCL_grid_filter_design` — two live scripts sizing an L-RC-L grid filter for the 400 V /
  250 kVA and 690 V / 1600 kVA cases; sub-notes `summary_EN50160` (IT) and `trafo_equivalente`
  (sequence equivalent circuits of a three-phase transformer, IT).
- `lrc_filter_design_guidelines` — *L(RC) filter design guidelines*: grid-side L / LCL / L(RC)L
  filters for active front ends (exact PWM inductor ripple for SPWM, SVM and DPWM, the ripple-inductance
  trade-off of the reactor with its loss optimum versus the switching frequency, capacitor reactive
  power, attenuation against IEEE 519, resonance placement versus the critical frequency $f_s/6$,
  passive damping and its losses, star or delta connection of the shunt branches, grid-impedance
  interaction) and LC / L(RC) sine and dv/dt output
  filters for induction and PMSM drives (reflected wave with long cables, resonance window, loaded
  resonance set by the machine inductance, damping, consequences for the current control and for
  sensorless control), with two step-by-step worked examples for a 450 kW, 480 V, 2 kHz drive (AFE
  grid filter; IM and PMSM sine filters), a review of a 690 V / 250 kW / 4 kHz L(RC) design without
  $L_2$ (grid as second inductance) with its aligned version, and a comparison table;
  `lrc_filter_example.py` reproduces the numbers.
- `grid_forming_control` — *Grid-forming control in the synchronous dq frame: structure,
  continuous-time design and discrete implementation*: the controller of the library block
  `grid_forming_dqctrl` (`afe_dq_ctrl_pwm`, 16.7 Hz traction application) and of the study model
  `grid_forming_dq.slx` of modelization-and-control (400 V / 250 kW / 50 Hz): free-running phase
  generator, FHT sequence separation, positive- and negative-sequence voltage PIs, PI plus resonant
  current loop, limiters and anti-windup; continuous-time analysis with complex space vectors
  (current loop, pole-displacement rule of the resonant term and the rule $k_r = 2k_{i,i}$,
  closed-form FHT gains and sequence-separation leakage, output impedance of the voltage loops) and
  the discrete implementation operation by operation, stating where the discretization must be exact
  (resonant term: semi-implicit form with $a = 2\sin(\omega_r t_s/2)$ or zero-order hold, forward
  Euler unstable at 100 Hz / 125 µs; FHT: $\delta = 0$ and quadrature output at the same instant as
  the in-phase one); `grid_forming_control_analysis.py` reproduces every number and figure.
- `dc_bias_single_phase_transformers` — *Componente continua nei trasformatori monofase alimentati da un
  inverter V/f in anello aperto* (IT): three gapless single-phase 1.7 MVA transformers fed by an open-loop
  V/f two-level IGBT inverter (1070 V, 1.25 kHz): why a DC current of the order of the no-load current
  saturates the core (half-cycle saturation, averaged magnetizing characteristic, incremental
  inductance), tolerable levels, DC loop resistance (2–4 mΩ), inverter DC error sources, dead-time
  damping, energization; DC compensation acting only on the $\alpha\beta$ components of the voltage
  space vector (with isolated neutral the three DC currents sum to zero and are driven by $\alpha\beta$
  only): Clarke of the one-period mean of the phase currents, PI per axis added to the open-loop V/f
  reference, why a pure integrator is not enough ($L_m/R \approx 100$ s), $k_p$ as virtual resistance
  limited by the saturated core, discrete implementation, sensor offset (common mode rejected,
  auto-zero, flux-gate) and the offset-insensitive 2nd-harmonic alternative; `dc_bias_analysis.py`
  reproduces every number and figure (nonlinear time simulation of the four scenarios).
- `fcs_mpc_ttype_psm` — *Finite-set predictive current control of a T-type wind-generator inverter:
  analysis and fixes of the model `mpc_ttype_psm`*: one of the six 267 kW systems of the 1.6 MW /
  17.8 rpm PM wind generator of modelization-and-control on a three-level T-type bridge with split DC
  link and battery, FCS-MPC over the 27 states at 8 kHz and a six-state EKF. Voltage of a state in the
  per unit of the machine (the prediction was 2.9 times too weak), delay compensation and the error
  equation $e(k+1) = (1-g)\,e(k-1)$ of the current loop, neutral-point term, switching term that
  breaks the ties between redundant states, voltage, inductance (active flux), state prediction and
  speed output of the EKF, turn-on delay against the one-step capacitor short at the O→P and O→N
  changes; switched check of the whole chain (torque within 0.4 % of the torque curve, neutral point
  within ±9 V, sensorless range of the machine inductances) and remaining points;
  `fcs_mpc_ttype_psm_analysis.py` reproduces every number and figure.
- `isop_rail_auxiliary_supply` — *Input-series output-parallel phase-shift full bridges for a 3 kV rail
  auxiliary supply (model `ps_isop_rail`)*: the four 250 kW phase-shift full bridges of modelization-and-control
  in series on the catenary and in parallel at 750 V, with the transformers of two modules paralleled on the AC
  side on one diode rectifier. Averaged module (the duty-cycle loss as the lossless resistance 4n²Lsf), turns
  ratio and leakage against the catenary voltage, why a common phase shift balances the input voltages of
  modules on separate rectifiers (1.2 ms) and why the balance almost disappears inside an AC-paralleled pair
  (reactive coupling through the leakages: 64 ms, a 5 % leakage difference splits the module voltages by
  ±15 %), remedies (one rectifier per module, a pair loop on the relative phase of the bridges), start,
  DC magnetizing current and voltage loop. Rev. 01 adds the balancing controls, with a block diagram of the
  whole control: a PI per pair on the relative phase of its two bridges plus a slow trim of the phase shift
  between the pairs (20 % more leakage in one module: all four voltages within 0.1 % in 10 ms), why the
  classic per-module loop diverges with the modulator of the model (one leg moved), and why the measured
  voltages must be averaged over a switching period (DC bias); `isop_rail_auxiliary_supply_analysis.py`
  (with the switched simulator `isop_sim.py`) reproduces every number and figure.
- `single_stage_dab_acdc` — *Single-stage DAB AC/DC converter with real-time mode transition (model
  `single_stage_dab_acdc`)*: the 1 kW, 220 V / 60 V converter of Sha, Zhang and Zhang (IEEE TPEL 2021), a half
  bridge of bidirectional switches on the grid voltage and a full bridge on the battery, with the two phase shifts
  of the secondary computed in real time (open-loop power factor correction, ZVS boundary of the primary, mode 1 on
  a circle and mode 2 on a hyperbola). The modulation derived again from the switching-period waveforms (the
  saturation of the arcsine and the clamp of the angle that the paper does not write, the margin $C_{eq}$ that
  it does not give), the Simscape model of modelization-and-control and its results from a Python twin that runs
  the same control code (power factor, THD, output ripple, load step, solver step), and the main finding: the
  ZVS margin of the primary is set by the dead time, $(|v_{ac}|/2 + n|v_{cd}|)\,t_d/L_k$, which is the margin
  of the paper with $C_{eq} = t_d^2/(4L_k)$ in mode 2 but must be 2.1 to 2.5 times larger in mode 1; a margin
  per mode tested in the twin, the distortion due to the edges that wait for the dead time and the input filter
  resonance; `single_stage_dab_acdc_note.py` reproduces the numbers and figures that are not in the model folder.

Line-commutated rectifiers and protection:
- `six_pulses_thyristor_based_rectifier/acdc_thyristor_sizing_src` — *Sizing of a 400 V / 1 MW
  thyristor AC/DC supply for a 1100 A resistive load at 16.4–200 V*, with `calc.py` generating
  the tables.
- `six_pulses_thyristor_based_rectifier/rectifier_16V4_1100A_src` — *Sizing of a 16.4 V / 1100 A
  six-pulse thyristor rectifier* (transformer, line reactor with 5th/7th/11th traps, DC LC
  filter), with `calc2.py`.
- `six_pulse_controlled_rectifier_design` — *Six-pulse thyristor bridge (B6C) with arm fuses, RC
  snubbers and DC LC filter: sizing formula sheet and design path* (fourteen steps, 440 V /
  1000 A worked example; Rev. 01 adds the RC snubber design criteria), with `b6c_example_calc.py`
  and the switched-circuit check `b6c_snubber_sim.py`.
- `../diode-stack` (top-level folder of `research`) — *Series-connected diode stacks for medium-voltage
  six-pulse rectifiers: design guidelines*: the arms of a line-commutated diode bridge on an MV transformer,
  each a stack of press-pack rectifier diodes with a balancing resistor and an RC snubber per diode. Design
  path in nine steps: operating point (overlap, commutation voltage, current slope of 0.1 to 0.2 A/µs on a
  ramp of about half a millisecond), first cut of the number of devices from a transient factor and a sharing
  factor, static sharing (leakage at the working point; with $R_b C_{sn}$ longer than the blocking interval
  the sharing of the running bridge is capacitive), recovered charge at the slope of the circuit (the
  datasheet point can be scaled neither linearly nor along the $Q_S$ curve: charge-control model with a
  quadratic recombination term, floor and ceiling of the charge, a 10 % band of $Q_S$ at datasheet conditions
  is 25 % in the bridge), charge model of the level that blocks first with the capacitor tolerance, two-mode
  closed form of the commutation transient with the recovery tail (a current-stiff DC side raises the highest
  arm voltage by about 20 % over the crest, on the arms across the DC terminals and not on the arm that turns
  off), snubber resistor (its lower and upper limit, its losses), ratings and layout, thermal stability of the
  blocking diode, insulation inside the stack and to earth, faults (DC short circuit, one device failed short,
  lowest $u_k$). Worked example with generic data (10 kV / 100 A, six 4.5 kV diodes per arm, assumed component
  data), checked against a switched simulation of the whole bridge (weak level at 78 % of $V_{RRM}$ with a
  resistive load and at 89 % with a smoothing reactor, where seven devices or a larger snubber are needed),
  comparison with the application-note rules for snubbers and series connection, thirteen design rules;
  `diode_stack_calc.py` (with the switched simulator `diode_stack_sim.py` and the recovery model
  `diode_stack_recovery.py`) reproduces every number and figure.
- `soft_starters_and_snubbers` — *Thyristor-based soft starters for high-power motors*.
- `thyristor_based_crowbar/unidirectional_crowbar` — *Crowbar thyristor for the 3 kV / 3600 A
  static-switch test bench*: device selection and passive self-triggering gate circuit, with
  `gate_network_sim.py`.
- `thyristor_based_crowbar/bidirectional_crowbar` — *Bidirectional self-triggered thyristor
  crowbar*, with `crowbar_bidir.ssc`.
- `dump_resistor_energy_extraction` — dump resistor as alternative to repetitive MOV clamping
  for million-cycle test-bench duty.
- `active_clamping` — *Active clamping of high-voltage IGBTs: theory, design for a 6.5 kV /
  1000 A module and a Simscape TVS model* (with the adiabatic energy-budget section).
- `double_pulse_test` — *Extraction of Eon, Eoff and Err from double pulse test waveforms*
  (FF1200R17IP5), with the MATLAB procedure.
- `igbt_ageing` — *Aging estimation of an IGBT-based drive* (Arrhenius model with current and
  coolant temperature thresholds), EN and IT.

Magnetics and thermal:
- `dab_cllc_inductor_sizing` — series inductance design in DAB versus CLLC.
- `planar_transformer` — *Trasformatore planare: nota tecnica di dimensionamento* (IT), with
  `planar_xfmr_design.m`.
- `cooling_plate` — thermal impedance of a liquid-cooled aluminium plate (IT and EN).
- `cooling_plate_mersen` — the same on a Mersen pin-fin cold plate, with `thermal_cold_plate.m`.
- `clamp_heatsink_thermal` — *Thermal impedance estimate of a clamp heatsink* (PADA profile "G", forced air,
  press-pack thyristor with a 100 mm contact face; EN and IT versions, `clamp_heatsink_thermal.tex` and
  `clamp_heatsink_thermal_it.tex`): channel convection, fins, spreading resistance and pressure drop, a 3-D
  finite-difference model, step response, four-cell Foster network and Cauer ladder with the same impedance
  (parameters in `py/networks.json`) and their use behind the thermal network of the device; the same with a
  5 mm copper plate between the heatsink and the device (size, contact, thickness, networks in
  `py/networks_plate.json`), with the Python scripts in `py/`.
- `clamp_heatsink_600mm` — *Portata d'aria di un dissipatore per clamp lungo 600 mm con tre dischi press-pack*
  (IT, `clamp_heatsink_600mm_it.tex`): the same profile, 248 x 91 x 600 mm, three 100 mm discs with 1200 W on
  the first; airflow for 50 K under the disc without and with a 5 mm copper plate, local convection along the
  channels with the air heating up, copper plate size, pressure drop and sensitivity, with the Python scripts in `py/`.
- `shielded_cable_model` — *Lumped RLC formulation for the Simscape implementation of a shielded
  three-phase cable* (120 m, 90 mm²).

## `control_system_engineering`

- `im_foc_ekf_sensorless` — *Controllo a orientamento di campo del motore asincrono e stima senza
  sensore di velocità con un filtro di Kalman esteso* (IT, rev. 01): the 261 kW / 460 V / 60 Hz induction
  machine of the modelization-and-control models `im_analysis_and_design` and `inv_im`. Per-unit
  model including the inverter output inductor; current (200 Hz, zero on the pole), flux
  (feed-forward plus PI with clamping) and speed loops, compared with the gains of the models;
  six-state EKF (stator currents, rotor flux, speed, load torque): bias of forward Euler at 8 kHz (−18° at
  rated speed) and the second-order prediction that removes it, process noise of the flux (in low-speed
  regeneration 1e-10 per sample loses the machine as soon as the dead-time compensation is 5 % low, 1e-7 keeps
  it), observability (lost at zero stator frequency), voltage input, delays and dead-time compensation; simulations with averaged and switched inverter
  (estimators in open loop against the encoder, sensorless operation at rated torque down to ±5 % speed,
  parameter and compensation errors, reversal and regeneration, map of the compensation that holds the
  machine, steady-state sensitivity table) and state of the library EKF (`ekf_im_setup` rev. 01,
  `ekf_im_step`, `inv_im`): errors corrected in November 2026 and what is left. `im_foc_ekf_analysis.py`
  computes the numbers and the data of the charts (about half a minute).
- `psm_nonlinear_observer` — *Controllo sensorless del motore sincrono a magneti permanenti: osservatore della library,
  iniezione di alta frequenza e confronto con l'osservatore di Cignali* (IT, rev. 02), on one of the six 288 kW, 15 rpm,
  690 V systems of a direct-drive machine, with little and with strong saliency (L_q/L_d = 2.5). Complete equations in the
  form dx/dt = f(x, u) of the control of the `library`: observer `bemf_obsv`, its extension `bemf_obsv_ipm` (L_d ≠ L_q) and the
  regulators, with the link to the parameters of the code, a stability condition and the closed form of the steady-state
  errors. Model of the high-frequency injection: signal, demodulation, polarity, passage to the back-EMF. Control and
  adaptive observer of G. Cignali's PhD thesis (Bologna 2013), and how to verify its asymptotic stability: Lyapunov
  function, persistence of excitation, then eigenvalues and maps of the initial conditions for the complete loop.
  Simulations and comparison: figures of the thesis repeated, start at rated load, wrong parameters, transients, voltage
  offset, the two observers in the same Simulink model; why the speed of the adaptive observer is wrong at steady state
  (14.5 rpm instead of 15) and how to correct it. Each result says where it comes from: Python, C code of `library` and of
  `modelization-and-control`, Simulink.
  Four scripts compute the numbers and the data of the charts (less than a minute each):
  `psm_library_analysis.py`, `psm_comparison_analysis.py`, `psm_nonlinear_observer_analysis.py`, `psm_startup_analysis.py`;
  `test_vectors/` has inputs and states of the adaptive observer step by step, to check an implementation in C. Nothing was
  measured on a motor; L_d, L_q, R_s and inertia are assumed values.
- `im_sensorless_fan` — *Controllo sensorless di un motore asincrono per un ventilatore* (IT, preliminary):
  field-oriented control without speed sensor of a fan driven by any standard 22 kW, 4-pole induction motor.
  Six catalogue motors, how different they are and what the nameplate alone gives; the PMSM observer
  `bemf_obsv` of the library used unchanged (leakage inductance instead of the synchronous one, amplitude of a
  current model with saturation instead of the magnet flux, slip added outside), its angle error against wrong
  parameters, and its comparison with the EKF of the library on the same samples; start sequence in which a
  constant current, held for 0.1 to 0.3 s, tells from the voltage it needs whether the fan is turning, how fast
  and in which direction, and whether the motor is in star instead of delta or has a missing wire; then flux and
  closed loop, or DC braking and imposed current; measurement of the motor at standstill with the inverter alone. Simulations: the Simulink model `inv_im_sensorless` of
  `modelization-and-control`, whose control is the C code for the microcontroller, and the same code outside
  MATLAB on the six motors and on 1000 random drives. Also what the repositories had before: the unfinished
  linear Kalman filter of `im_inv_sensorless_ctrl_model` (the rated speed is fixed in its matrix) and the
  five faults of the present flux observer `obs_td`, confirmed by running the model (the fifth correction only
  in a simplified copy). The scripts in `py/` reproduce every number and figure from the folder of the model.

## `electrical_machines`

- `pmsm` — *Torque ripple and cogging torque in PMSM* and its propagation through a back-to-back
  drive into interharmonic grid emission.
- `synrm` — *The synchronous reluctance motor (SynRM): principle, induced voltage and control compared with the
  PMSM* (EN and IT versions, `synrm.tex` and `synrm_it.tex`): how a rotor of laminations and air barriers gives
  torque, $dq$ model and change of axes to reuse PMSM equations and code, induced voltage with and without
  current, what changes in the vector control (MTPA angle, saturation, minimum current, sensorless operation,
  flying start), power factor and inverter current against induction motors from catalogue data, comparison with
  induction motor, PMSM and PM-assisted SynRM; `py/synrm_measured.py` (measured 6.7 kW motor) and
  `py/synrm_fem.py` (2-D finite element example) reproduce the numbers and the figures.
- `dy11_fault_analysis` — Dy11 secondary voltages under a single-phase sag on the primary.
- `parallel_transformers` — passive current sharing in parallel-connected medium-frequency
  transformers under parametric mismatch.
- `tap_staggering_master_follower` — master-follower on-load tap changer control for parallel
  transformers.
- `transformers/scott` — *The Scott-T transformer*, with `scott_t.ssc`.
- `transformers/tri_monophase_transformer` — *Three-phase to single-phase transformer with two
  star-connected primaries*: magnetic model of the three-limb core (positive- and zero-sequence
  magnetizing inductances), secondary turns distribution on the limbs, no-load ratio and phase,
  line currents reflected by the single-phase load, short-circuit impedance, role of the neutral
  and of the zero-sequence flux, two primaries in parallel or on two sources; with
  `tri_monophase_transformer.ssc` and the Python check script that reproduces the numbers.
- `transformers/transformer_sizing_theory` — single-phase HF high-power transformer sizing
  (800 V / 800 V, 10 kHz, 250 kW example).
- `transformers/induttanza_dispersione` — leakage inductance from nameplate data (IT).
- `transformers/single_phase_load_passive_methods` — *Carico monofase da sorgente trifase:
  compendio dei metodi passivi e del bilanciamento con inserzione di L e C* (IT): why no
  transformer connection balances a single-phase load (the negative-sequence current always
  equals the positive-sequence one), catalogue of the connections that keep the unbalance
  (line-to-line 1:1:0, 2:1:1, Scott, neutral) with line currents and installed power, methods
  that balance without L and C (split load on a Scott transformer, diode bridge), the Steinmetz
  L-C network and its variants (other connections, capacitors only, single-element partial
  balancing), variable resistive load up to 400 kW at 400 V, values at 50/3, 50 and 60 Hz, and
  the electronic conversion needed when power and frequency vary continuously; with the Python
  check script that reproduces the numbers.
- `polar_diagram` — MATLAB script drawing the polar diagram of a balanced three-phase set.

## `power_systems`

- `even_harmonics` — *Even harmonics in three-phase AFE rectifiers: origins, mechanisms and
  mitigation*.
- `three_phase_power_system_fault_analaysis` — grid voltage during a single phase-to-earth fault,
  phasor analysis in the RST plane for the different neutral earthing cases.
- `dy11_fault_analysis` — the Dy11 note extended with the grid-voltage constraint for AFE
  operation.
- `frequency_accuracy_by_role` — *Frequency accuracy by role in an islanded power system:
  required accuracy and clock hardware* (EN and IT versions, `frequency_accuracy_by_role.tex` and
  `frequency_accuracy_by_role_it.tex`; Rev. 00, Dec 2026): accuracy of the frequency value
  required from each role of a 1 GW islanded network (unit control, FCR, protection, power quality,
  central secondary control, synchronous time, PMU), equivalent time-base tolerance in ppm and the
  oscillator class that follows (XO, TCXO, OCXO, GPS-disciplined); where the clock error ends up
  (power sharing, time error, phase drift without droop).

## Other domains

- `electronics/opamp_current_feedback` — *Modello Simscape di amplificatore a retroazione di
  corrente (CFA)* (IT), LT1210 parameterization, with `opamp_cfa.ssc`.
- `varistors/varistor_B80K680` — *The EPCOS SIOV-B80K680 block varistor: operating
  characteristics and application sizing*, with `varistor_mov.ssc` and `test_varistor_mov.m`.
- `svm` — *Space vector modulation for a two-level three-phase inverter*: classical SVM versus
  triangular third-harmonic injection.
- `signal_processing/phasor_dft_explained` — three-phase phasor extraction via DFT with MATLAB
  implementation.
- `cable_acustic_model` — electromagnetic-acoustic model of PWM-excited differential forces on a
  120 m single-core cable run.
- `physics/thermal_diffusion` — 1D thermal diffusion (EN and IT) with `thermal_diffusion_bar.m`.
- `physics/comsol` — Anand viscoplastic model of the SAC305 solder layer for COMSOL (IT).
- `physics/fermi_levels` — PDF only.
- `mathematics/graph_theory` — *Teoria dei grafi algebrica*, summary of Bullo's *Lectures on
  Network Systems* (IT).
- `system_engineering/gantt` — pgfgantt template for a proposal-attachment Gantt chart, with its
  own README and Makefile.
- `shielded_cable_model` — PDF of the cable-model note (source under `power_electronics`).

## Notes

`cooling_plate/thermal_impedance.tex` and `cooling_plate_mersen/thermal_impedance.tex` are
identical; `tvs_clamp` and `power_electronics/active_clamping` are two revisions of the same note.
