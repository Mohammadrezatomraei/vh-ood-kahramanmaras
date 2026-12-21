"""Write one single-figure preview document per figure (sn-jnl class, real \textwidth) into figures/_onizleme/,
compile each with pdflatex and report Overfull boxes and caption word counts (figure-style.md E2: <= 40 words)."""
import re
import shutil
import subprocess
from pathlib import Path

FIG = Path(__file__).resolve().parents[1]
PRE = FIG / "_onizleme"
PRE.mkdir(exist_ok=True)
shutil.copy(FIG.parents[2] / "sn-article-template" / "sn-jnl.cls", PRE / "sn-jnl.cls")

CAPTIONS = {
    "fig_hierarchy": (r"Validation hierarchy and chronological partitions. Levels 1--2 use only pre-2023 records; the "
                      r"model selected at Level 2 is refitted and frozen before the single Level-3 evaluation."),
    "fig_rmse_hierarchy": (r"(a) RMSE of $\ln V/H$ for the CV-selected model at each validation level versus period; "
                           r"(b) locked minus grouped-CV RMSE for all four model families. Error bars: 95\% "
                           r"earthquake-bootstrap intervals."),
    "fig_bias_period": (r"Mean locked residual (observed minus predicted $\ln V/H$) of the CV-selected model versus period, "
                        r"for all records and for stations seen or unseen before 2023. Error bars: 95\% intervals, two-way "
                        r"bootstrap for all records, earthquake bootstrap for the station groups."),
    "fig_seen_unseen": (r"Locked RMSE of the CV-selected model by (a) station group and (b) shock group. Error bars: 95\% "
                        r"earthquake-bootstrap intervals in (a), two-way bootstrap for the aftershocks in (b); none for "
                        r"the two mainshocks."),
    "fig_variance": (r"Crossed random-effects components of CV-selected-model residuals: (a) $\tau$, (b) $\phi_{S2S}$, "
                     r"(c) $\phi_{SS}$, for development out-of-fold, locked (all and seen-only stations) and other-2023 "
                     r"residuals. Error bars: 95\% Wald intervals."),
    "fig_gmm": (r"Locked RMSE of the CV-selected ML model (shaded: 95\% earthquake-bootstrap interval), four empirical "
                r"V/H models and fixed ratios: (a) all records, models as published; (b) common applicability domain, "
                r"mixed-effects calibrated models."),
    "fig_coverage": (r"Locked-set coverage of nominal 90\% prediction intervals by station group: (a) Gaussian with "
                     r"development-CV $\sigma$; (b) CQR. Error bars: 95\% two-way (earthquake $\times$ station) bootstrap "
                     r"intervals; dashed line: nominal level."),
    "fig_cv_schemes": (r"(a) RMSE of the CV-selected model under four cross-validation designs and on the locked sequence "
                       r"(95\% earthquake-bootstrap interval); (b) station-grouped minus earthquake-grouped CV RMSE with "
                       r"95\% two-way bootstrap intervals."),
    "fig_map": (r"(a) Epicentres of the locked 2023 sequence and its recording stations, seen or unseen before 2023; "
                r"(b) station-mean within-event residual of the CV-selected model at 5 s. Rupture traces and coastline "
                r"omitted."),
    "fig_residual_trends": (r"Binned residuals of the CV-selected model (mean $\pm$ 1 SE; open markers: fewer than three "
                            r"values): (a) between-event terms versus magnitude; within-event residuals at 1 s versus "
                            r"(b) hypocentral distance and (c) $V_{S30}$."),
    "fig_spectra": (r"Observed $\ln(V/H)$ spectra of one near-fault record per mainshock with the CV-selected ML "
                    r"predictions, four empirical V/H medians, the 2/3 rule and the TBDY-2018 ratio ($T_B=0.5$ s)."),
    "fig_shap_shift": (r"(a) Mean absolute SHAP value of each predictor on the locked set (LightGBM). (b) Univariate "
                       r"classifier AUC separating development from 2023 records per predictor; 0.5 means no shift."),
}
DOC = r"""\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}
\usepackage{xcolor,amsmath}
\usepackage{pgfplots,pgfplotstable}\pgfplotsset{compat=1.17}
\usetikzlibrary{arrows.meta,positioning,fit,calc,backgrounds}
\usepgfplotslibrary{groupplots,fillbetween}
\newcommand{\figdatadir}{../data}
\input{../figstyle}
\begin{document}
\begin{figure}[!htbp]
\centering
\input{../%s}
\caption{%s}\label{fig:%s}
\end{figure}
\end{document}
"""
bad = 0
for name, cap in CAPTIONS.items():
    words = len(re.sub(r"\$[^$]*\$", "X", cap).split())
    tex = PRE / f"{name}.tex"
    tex.write_text(DOC % (name, cap, name.replace("fig_", "")), encoding="utf-8")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=PRE,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = (PRE / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    over = len(re.findall(r"Overfull \[hv]box", log))
    errs = re.findall(r"^! .*", log, re.M)
    print(f"{name:22s} rc={r.returncode} overfull={over} caption_words={words} errors={errs[:2]}")
    bad += (r.returncode != 0) + over + (words > 40)
print("TOTAL problems:", bad)
