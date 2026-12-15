# clamp_heatsink_thermal

*Thermal impedance estimate of a clamp heatsink*: PADA profile "G" (225 x 91 mm section, 250 mm long,
36 internal fins, 37 closed channels), forced air, one press-pack thyristor with a 100 mm contact face.
Heatsink-to-inlet-air resistance versus flow (analytical model and 3-D finite-difference model), pressure
drop, sensitivity (module joints, alloy, fin and channel tolerances, tie rods, convection model), transient
thermal impedance, four-cell Foster network and Cauer ladder with the same impedance, their use behind the
thermal network of the device, design values. Since Rev. 3 also a 5 mm copper plate between the heatsink and
the device (Section 7): steady state against the flow, size of the plate, contact conductance, thickness,
module joints, transient impedance and the two networks with the plate.

English and Italian editions (Rev. 3, December 2026): the two `.tex` files correspond line by line and share
the figure files. The Italian edition has no script listings (its appendices are commented out).

## Files

- `clamp_heatsink_thermal.tex`, `clamp_heatsink_thermal.pdf` — English edition
- `clamp_heatsink_thermal_it.tex`, `clamp_heatsink_thermal_it.pdf` — Italian edition
- `figures/chs_figstyle.tex` — common figure style (colours of the drawings, grey scale and markers of the plots)
- `figures/fig_*.tex` — drawings (TikZ, circuitikz) and plots (pgfplots, grey scale with markers); each label
  is written as `\EnIt{english}{italiano}` and each document defines `\EnIt` for its own language
- `figures/*.dat` — plotted data: `fd_profile_x.dat`, `fd_profile_y.dat`, `rth_sweep.dat` and `zth_fd.dat` are
  written by `py/clamp_heatsink_fd.py`, `zth_networks.dat` by `py/clamp_heatsink_networks.py`, `rth_local.dat`
  by `py/clamp_heatsink_xcheck.py`, `rth_plate.dat`, `plate_profile_y.dat`, `zth_plate.dat` and
  `zth_plate_networks.dat` by `py/clamp_heatsink_plate.py`
- `py/clamp_heatsink_analytic.py` — analytical steady-state model (NumPy)
- `py/clamp_heatsink_fd.py` — finite-difference model (NumPy, SciPy; about 3 min); writes `results_fd.json`
  (not kept in the repository) and `foster.json` next to itself and its data files in `figures/`
- `py/clamp_heatsink_networks.py` — Foster and Cauer networks (NumPy, about a second): reads `foster.json`,
  converts each Foster set into the Cauer ladder with the same impedance, checks the conversion, writes
  `networks.json` and computes the example of the note (device ladder, contact resistance, heatsink network)
- `py/foster.json`, `py/networks.json` — parameters of the networks with all their digits, for the six sets
  of the note (three flows, contact-area average and centre); R in K/W, tau in s, C in J/K
- `py/clamp_heatsink_xcheck.py` — cross-checks of Rev. 2 (NumPy, SciPy; about 2 min, about 10 min more with
  `--slow` for the mesh and time-step study): local convection coefficient with the air heating up along the
  channels, module joints, tie rods, two devices, corrugated fins, step of the inlet-air temperature. It
  imports the model of the 600 mm note, `../clamp_heatsink_600mm/py/chs600_model.py`
- `py/clamp_heatsink_plate.py` — copper plate between the heatsink and the device, Section 7 (NumPy, SciPy;
  about 2 min, about 5 min more with `--slow` for the mesh study): the same model of the 600 mm note, which
  has the plate and its contact conductance, with the heat capacities for the step response; steady state
  against the flow, size, contact, thickness, module joints and convection model, spreading resistance of the
  layered plate by series, step response, Foster fit, Cauer ladder and the example with the device. It imports
  the three scripts above, reads `networks.json` and the data of `py/clamp_heatsink_fd.py`, and writes
  `networks_plate.json` and its data files in `figures/`
- `py/networks_plate.json` — as `networks.json`, with the copper plate 250 x 225 x 5 mm and a contact
  conductance of 20 kW/(m2 K) between copper and aluminium

## Networks

`py/networks.json` holds, for each set, the Foster cells (`R`, `tau`, `C`: cells R_i || C_i in series) and the
Cauer ladder (`C[0]` on the contact face, then `R[0]`, `C[1]`, ..., `R[-1]` to the inlet air). Both have the
impedance of the heatsink from the contact face to the inlet air, for one device on one face; the contact
resistance case-heatsink is not included. Behind the Cauer ladder of the device either form gives the same
temperatures; the Cauer ladder also takes a variable flow (only the last resistance changes) and a varying
inlet-air temperature.

`py/networks_plate.json` has the same layout for the heatsink with the copper plate; there the first node is
the copper face under the device, and the plate with its contact towards the aluminium is inside the networks.

## Scripts

Run order, from `py/`: `clamp_heatsink_fd.py`, then `clamp_heatsink_networks.py`, then
`clamp_heatsink_xcheck.py` and `clamp_heatsink_plate.py`. The first one is needed only if the model changes:
`foster.json` is kept in the repository, so the networks script runs on its own. The plate script prints the
rows of the tables of Section 7.

## Build

From this folder, two or three runs per document:

    pdflatex clamp_heatsink_thermal.tex
    pdflatex clamp_heatsink_thermal_it.tex

The Italian edition needs the Italian babel language (`texlive-lang-italian`).
