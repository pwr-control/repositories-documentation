# clamp_heatsink_thermal

*Thermal impedance estimate of a clamp heatsink*: PADA profile "G" (225 x 91 mm section, 250 mm long,
36 internal fins, 37 closed channels), forced air, one press-pack thyristor with a 100 mm contact face.
Heatsink-to-inlet-air resistance versus flow (analytical model and 3-D finite-difference model), pressure
drop, sensitivity (module joints, alloy, fin and channel tolerances), transient thermal impedance and
four-cell Foster network, design values.

English and Italian editions: the two `.tex` files correspond line by line and share the figure files.

## Files

- `clamp_heatsink_thermal.tex`, `clamp_heatsink_thermal.pdf` — English edition
- `clamp_heatsink_thermal_it.tex`, `clamp_heatsink_thermal_it.pdf` — Italian edition
- `figures/chs_figstyle.tex` — common figure style (colours, plot and drawing styles)
- `figures/fig_*.tex` — drawings (TikZ, circuitikz) and plots (pgfplots); each label is written as
  `\EnIt{english}{italiano}` and each document defines `\EnIt` for its own language
- `figures/*.dat` — plotted data, written by `py/clamp_heatsink_fd.py`
- `py/clamp_heatsink_analytic.py` — analytical steady-state model (NumPy)
- `py/clamp_heatsink_fd.py` — finite-difference model (NumPy, SciPy; about 3 min); writes
  `results_fd.json` and `foster.json` next to itself and the data files in `figures/`

## Build

From this folder, twice per document:

    pdflatex clamp_heatsink_thermal.tex
    pdflatex clamp_heatsink_thermal_it.tex

The Italian edition needs the Italian babel language (`texlive-lang-italian`).
