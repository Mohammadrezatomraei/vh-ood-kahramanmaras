# Chronologically held-out test of ML V/H models on the 2023 Kahramanmaraş sequence

Analysis code, trained models, result tables and figure sources for the article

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
python code/s22_vh_spectra.py       # V/H spectra and error summaries for the spectra and error figures (stored predictions)
python code/s23_faulty_record.py    # locked gap without the record with a faulty vertical channel (stored predictions)
python figures/scripts/fig_vh_spectra.py   # data of the V/H spectra, error-analysis and observed-vs-predicted figures
python figures/scripts/fig_data_overview.py <gmrt_grid.asc>   # map relief and data-overview figures
```

Steps and dependencies are documented at the top of `code/run_all.py`. All random seeds are fixed.
A full run takes several hours on a desktop CPU; large intermediate files go to `results/cache/` and
`results/preds/` (not tracked).

## Trained models

`models/` holds the final models, fitted on all 1976-2022 development records, in native formats (no pickles):

| Folder | Models | Format |
|---|---|---|
| `models/core/` | ridge baseline (1 fit) and XGBoost, LightGBM, CatBoost (seeds 0-2) at each of 7 periods: 70 models | `.json`, `.ubj`, `.txt`, `.cbm` |
| `models/rich/` | LightGBM with the richer predictors, 7 periods x 3 seeds: 21 models | `.txt` |
| `models/joint/` | period-conditioned LightGBM, 3 seeds: 3 models | `.txt` |

The CV-selected family of each period is in `results/A_selected.csv`. `models/manifest.csv` lists hyperparameters,
SHA-256 checksums, scores on the 2023 records, and the difference of each file from the original run.
Fold models of the cross-validation schemes and the refits of the sensitivity analyses are not stored; the code
regenerates them with fixed seeds.

```bash
python code/s21_export_models.py --verify   # score the shipped models on SMD-TR and compare with results/
python code/s21_export_models.py            # refit any missing model file
```

Models predict ln(V/H). Predictor columns, in order: `Mag, Depth, Rhyp (km), Vs30 (m/s), Stat_Elevation (m)`
(`CORE` in `code/common.py`; `RICH` for the richer set; `CORE + lnT` for the joint model).
`load_predict` in `code/s21_export_models.py` reads every format.

## Repository layout

| Path | Content |
|---|---|
| `code/` | experiment steps `s01`–`s20`, model export `s21`, descriptive spectra and error checks `s22`–`s23`, shared definitions (`common.py`: partitions, target, features, metrics), mixed-effects REML (`mixed.py`) |
| `models/` | trained models and their manifest (see above) |
| `results/` | result tables of the full run (CSV/JSON) used for every number in the article |
| `evidence/` | `evidence.json` (ledger linking reported numbers to result files) and generated LaTeX tables |
| `figures/` | pgfplots/TikZ figure sources (`*.tex`), their data (`figures/data/`) and generating scripts (`figures/scripts/`) |

The map relief (`figures/data/fig_map_relief.png`) is derived from the Global Multi-Resolution Topography
synthesis (Ryan et al. 2009, doi:10.1029/2008GC002332).

## Citation

Cite the article and the archived release (`CITATION.cff`; DOI on the release page).

## License

Code: MIT (see `LICENSE`).

Database notice: the files in `results/`, `evidence/`, `figures/data/` and `models/` are produced from, and in part
contain values of, the *Updated Strong-Motion Database of Türkiye (SMD-TR), version 3* (Sandıkkaya et al., DesignSafe-CI,
PRJ-3950, <https://doi.org/10.17603/ds2-f21x-s189>), which is made available under the Open Data Commons Attribution
License (ODC-By 1.0): <https://opendatacommons.org/licenses/by/1-0/>. Keep this attribution and notice when reusing them.

Other third-party data keep their own licenses.
