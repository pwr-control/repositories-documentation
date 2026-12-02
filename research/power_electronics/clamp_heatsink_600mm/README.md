# clamp_heatsink_600mm

*Portata d'aria di un dissipatore per clamp lungo 600 mm con tre dischi press-pack* (Italian): PADA profile "G",
248 x 91 mm section, 600 mm long (40 internal fins, 41 closed channels), three press-pack discs with a 100 mm
contact face on one face, only the first one (air inlet side) dissipating 1200 W. Airflow through the heatsink for
a 50 K rise between the inlet air and the face under the disc, without and with a 5 mm copper plate under the disc;
size of the copper plate, temperature budget under the disc, pressure drop, sensitivity (copper-aluminium contact,
copper thickness, module joints, alloy, position of the dissipating disc, convection correlation) and design margin.

It follows `../clamp_heatsink_thermal` (same profile, 225 x 91 x 250 mm, one disc in the middle). The
finite-difference model of that note is extended with a local heat transfer coefficient along the channels
(laminar developing flow, transition and turbulent flow after Gnielinski), the air heating up channel by channel,
and the copper plate with its contact conductance; with the settings of that note it reproduces its results.

## Files

- `clamp_heatsink_600mm_it.tex`, `clamp_heatsink_600mm_it.pdf` — the note (Italian, pwr-control template)
- `chs600_values.tex` — numbers quoted in the text, written by `py/chs600_run.py`
- `figures/chs600_figstyle.tex` — common figure style (colours, plot and drawing styles)
- `figures/fig_layout.tex` — drawing of the heatsink, discs and copper plate (TikZ)
- `figures/fig_hx.tex`, `fig_rq.tex`, `fig_plate.tex`, `fig_profiles.tex` — plots (pgfplots) of the data files
  `figures/*.dat`, written by `py/chs600_run.py`
- `py/chs600_model.py` — model library: section of profile G, convection and pressure-drop correlations,
  finite-difference model with air advection and copper plate (NumPy, SciPy)
- `py/chs600_run.py` — runs every case of the note (about 13 min); writes `figures/*.dat`, `chs600_values.tex`
  and `py/results.json` (not committed)

## Build

From this folder, twice:

    pdflatex clamp_heatsink_600mm_it.tex

The note uses `../../../AAA_template_latex_settings` and needs the Italian babel language (`texlive-lang-italian`).
