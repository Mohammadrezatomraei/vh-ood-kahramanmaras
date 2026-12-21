# Chronologically held-out test of ML V/H models on the 2023 Kahramanmaraş sequence

Analysis code, result tables and figure sources for the article

> Najaftomaraei, M. *Implicit station identification and a chronologically held-out test of
> machine-learning V/H spectral-ratio models on the 2023 Kahramanmaraş sequence.* Submitted to *Earthquake Spectra*.

Machine-learning models (ridge baseline, XGBoost, LightGBM, CatBoost) of the vertical-to-horizontal
response spectral ratio, y(T) = ln[V/H(T)], are tuned and selected on SMD-TR records from 1976–2022
and the frozen CV-selected model is scored on the 6,037 records of the 2023 Kahramanmaraş sequence.

## Data

The strong-motion data are **not** redistributed here. Download SMD-TR version 3 from DesignSafe-CI,
project PRJ-3950: <https://doi.org/10.17603/ds2-f21x-s189> (Sandıkkaya et al. 2024, *Earthquake Spectra* 40(1)).
Point the code to the folder that contains `Metadata/` and `Intensity Measures/`:

```bash
export SMDTR_DIR=/path/to/PRJ-3950v3        # Windows PowerShell: $env:SMDTR_DIR = "C:\path\to\PRJ-3950v3"
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.12
pip install -r requirements.txt
```

The empirical V/H benchmark (`code/oq_vh.py`) uses the OpenQuake hazard library (openquake.engine 3.26.2)
in a separate environment; see the header of `code/oq_vh.py`. Its verification tables are taken from the
oq-engine test suite (`openquake/hazardlib/tests/gsim/data`) and are not included here (AGPL-3.0); copy them
into `code/oq_verif_data/` to run the verification step.

## Running

```bash
python code/run_all.py              # full run: all steps s01–s19, then the sanity gate
python code/run_all.py --smoke      # quick check on 25 % of development events
python code/run_all.py --step s03   # a single step
python code/s20_vertical_usable.py  # vertical-component usable-period sensitivity (stored predictions)
python figures/scripts/fig_data_overview.py <gmrt_grid.asc>   # map relief and data-overview figures
```

Steps and dependencies are documented at the top of `code/run_all.py`. All random seeds are fixed.
A full run takes several hours on a desktop CPU; large intermediate files go to `results/cache/` and
`results/preds/` (not tracked).

## Repository layout

| Path | Content |
|---|---|
| `code/` | experiment steps `s01`–`s20`, shared definitions (`common.py`: partitions, target, features, metrics), mixed-effects REML (`mixed.py`) |
| `results/` | result tables of the full run (CSV/JSON) used for every number in the article |
| `evidence/` | `evidence.json` (ledger linking reported numbers to result files) and generated LaTeX tables |
| `figures/` | pgfplots/TikZ figure sources (`*.tex`), their data (`figures/data/`) and generating scripts (`figures/scripts/`) |

The map relief (`figures/data/fig_map_relief.png`) is derived from the Global Multi-Resolution Topography
synthesis (Ryan et al. 2009, doi:10.1029/2008GC002332).

## License

Code: MIT (see `LICENSE`). Third-party data keep their own licenses.
