"""F8 data: (a) mean |SHAP| of LightGBM on the locked set by period and feature; (b) univariate dev-vs-K-seq AUC per
feature (all records) and the multivariate adversarial AUC."""
import pandas as pd
from _common import PER, read, write_dat

s = read("E_shap_importance.csv")
s = s[s.dataset == "kseq"].pivot(index="period_s", columns="feature", values="mean_abs_shap").reset_index()
s = s.rename(columns={"period_s": "T", "Stat_Elevation": "Elev"})
write_dat(s[["T", "Mag", "Depth", "Rhyp", "Vs30", "Elev"]], "fig_shap_shift_a", "mean |SHAP| (ln units), LightGBM, locked K-seq")
e = read("E_shift.csv")
e = e[(e.subset == "all_records") & (e.comparison == "dev_vs_kseq")]
lab = {"Mag": "$M$", "Depth": "Depth", "Rhyp": r"$R_\mathrm{hyp}$", "Vs30": "$V_{S30}$", "Stat_Elevation": "Elevation"}
rows = []
for i, f in enumerate(["Mag", "Depth", "Rhyp", "Vs30", "Stat_Elevation"]):
    q = e[e.feature == f].set_index("metric").value
    rows.append(dict(idx=i, feature=lab[f], auc=q["univariate_auc"], gain=q["adversarial_gain_share"]))
write_dat(pd.DataFrame(rows), "fig_shap_shift_b", "univariate AUC and adversarial gain share, dev vs K-seq, all records")
adv = e[(e.feature == "ALL") & (e.metric == "adversarial_auc")].value.iloc[0]
(write_dat(pd.DataFrame([dict(adv_auc=adv)]), "fig_shap_shift_adv", "multivariate adversarial AUC dev vs K-seq"))
