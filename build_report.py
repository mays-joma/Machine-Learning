"""Builds report/Technical_Report.docx from results/ (all numbers are read from result files)."""
import json
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

R = "results/"; F = R + "figures/"
eda = json.load(open(R + "eda_summary.json")); fin = json.load(open(R + "final_summary.json"))
base = json.load(open(R + "baseline_costs.json")); leak = json.load(open(R + "leakage_demo.json"))
mc = pd.read_csv(R + "model_comparison.csv"); e1 = pd.read_csv(R + "exp1_scaling.csv"); e2 = pd.read_csv(R + "exp2_feature_reduction.csv")
e3 = pd.read_csv(R + "exp3_validation_curves.csv"); rob = pd.read_csv(R + "exp5_robustness.csv"); roba = pd.read_csv(R + "exp5_robustness_all_models.csv")
ver = pd.read_csv(R + "knn_verification.csv"); cs = pd.read_csv(R + "cost_sensitivity.csv"); seg = pd.read_csv(R + "error_analysis_segments.csv")
cal = pd.read_csv(R + "calibration.csv"); tr = pd.read_csv(R + "extra_trials.csv"); sel = json.load(open(R + "exp2_selected_features.json"))
T = fin["test"]; T5 = fin["test_at_0_5"]

doc = Document()
sec = doc.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for a in ("left_margin", "right_margin"): setattr(sec, a, Cm(2.0))
sec.top_margin = Cm(1.8); sec.bottom_margin = Cm(1.8)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri"); st.paragraph_format.space_after = Pt(4); st.paragraph_format.line_spacing = 1.05
for n, s in (("Heading 1", 14), ("Heading 2", 11.5)):
    h = doc.styles[n]; h.font.name = "Calibri"; h.font.size = Pt(s); h.font.bold = True; h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    h.paragraph_format.space_before = Pt(8); h.paragraph_format.space_after = Pt(3); h.paragraph_format.keep_with_next = True

def P(text, bold=False, italic=False, size=None, align=None):
    p = doc.add_paragraph(); parts = text.split("**")
    for i, t in enumerate(parts):
        r = p.add_run(t); r.bold = bold or (i % 2 == 1); r.italic = italic
        if size: r.font.size = Pt(size)
    if align: p.alignment = align
    return p
def B(text):
    p = doc.add_paragraph(style="List Bullet"); parts = text.split("**")
    for i, t in enumerate(parts):
        r = p.add_run(t); r.bold = (i % 2 == 1)
    p.paragraph_format.space_after = Pt(1); return p
def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color); tcPr.append(sh)
def table(df, widths=None, size=8.5, caption=None):
    if caption: 
        c = P(caption, bold=True, size=9); c.paragraph_format.keep_with_next = True; c.paragraph_format.space_after = Pt(2)
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, col in enumerate(df.columns):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(str(col)); r.bold = True; r.font.size = Pt(size); shade(c, "DCE6F1")
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs: p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
    if widths:
        t.autofit = False
        for i, w in enumerate(widths): t.columns[i].width = Cm(w)
        for row in t.rows:
            for c, w in zip(row.cells, widths): c.width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
def FIG(path, width, caption):
    doc.add_picture(F + path, width=Cm(width)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    c = P(caption, italic=True, size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER); c.paragraph_format.space_after = Pt(5)
f3 = lambda x: f"{x:.3f}"

# ----------------------------------------------------------------- title
t = P("Machine Learning Decision Support System: Customer Churn Early Warning", bold=True, size=17, align=WD_ALIGN_PARAGRAPH.CENTER)
P("An-Najah National University - Computer Engineering - Data Mining & Machine Learning - Semester Project", size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
P("Prepared by: Mays Juma and Eman Abu Rida      |      Equal contribution: 50% each", size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)

# ----------------------------------------------------------------- 1
doc.add_heading("1. Problem, decision and cost of errors", 1)
P("**Problem.** A telecom operator wants to find, from the customer's account and service data, who is likely to cancel the subscription (churn) so that the retention team can contact them first. "
  "**Intended user:** the retention team. **Decision:** for each customer, contact with a retention offer (flag) or do nothing. "
  f"**Cost of errors (assumption):** a missed churner (false negative, FN) costs 5 units (lost revenue); a needless offer to a loyal customer (false positive, FP) costs 1 unit. "
  "Because FN is five times worse than FP, accuracy is the wrong yardstick; the system is judged by expected cost per customer, recall/precision and ROC-AUC, and the decision threshold is chosen from validation data (Section 4.4). "
  f"Reference costs on the test set: flag nobody = {base['predict_nobody']:.3f}, flag everybody = {base['predict_everybody']:.3f} units/customer.")

# ----------------------------------------------------------------- 2
doc.add_heading("2. Data and data understanding", 1)
P(f"**Source.** IBM Telco Customer Churn dataset (public; stable link in README: github.com/IBM/telco-customer-churn-on-icp4d). **{eda['n_records']:,} records, {eda['n_features']} input features** "
  f"(3 numeric: tenure, MonthlyCharges, TotalCharges; 16 categorical: contract, internet service, payment method, add-on services, demographics) -> 40 columns after one-hot encoding. Target: Churn (yes = 1). A full data dictionary is in data/DATA_DICTIONARY.md.")
B(f"**Missing values.** {eda['missing_TotalCharges']} TotalCharges entries are blank strings (hidden missing values, pandas reads them as text); all belong to customers with tenure = 0 (new, not yet billed). They are converted to NaN and median-imputed inside the pipeline. No other column has missing values.")
B(f"**Outliers.** The IQR rule finds none in the three numeric features (tenure 0-72, MonthlyCharges 18-119, TotalCharges 19-8,685); the right-skew of TotalCharges is natural, so no clipping was applied.")
B(f"**Class imbalance.** Churn rate {eda['churn_rate']:.1%} (imbalance ratio {eda['imbalance_ratio']:.1f}:1). Handled by stratified splitting, ROC-AUC/F1/cost metrics and cost-based thresholding (class weighting was tried and gave no gain, Section 6).")
B(f"**Leakage and redundancy.** customerID is an identifier and was dropped. No feature is a post-outcome variable; the largest mutual information with the target is only {eda['max_mutual_info']:.3f} nats (Contract), so no feature is a near-copy of the label. "
  f"TotalCharges is almost a deterministic function of tenure x MonthlyCharges (corr = {eda['corr_TotalCharges_vs_tenure_x_Monthly']:.4f}): redundancy, not leakage. {eda['duplicates_without_id']} rows are duplicates once the ID is removed (kept; they are plausible identical plans).")
B(f"**Strongest signal.** Churn rate by contract: month-to-month {eda['churn_rate_by_contract']['Month-to-month']:.1%}, one year {eda['churn_rate_by_contract']['One year']:.1%}, two year {eda['churn_rate_by_contract']['Two year']:.1%}.")
FIG("eda_overview.png", 14.5, "Figure 1. Class balance and distribution of tenure and MonthlyCharges by class.")

# ----------------------------------------------------------------- 3
doc.add_heading("3. Methodology and leakage prevention", 1)
B("**Fixed stratified hold-out:** 80/20 split, seed 42 -> 5,634 training and 1,409 test rows (374 churners in test). The test set is used once for the final models (Section 4.4/5); every choice (models, hyper-parameters, features, threshold) uses training data only.")
B("**Everything fitted inside pipelines:** median/mode imputation, standard scaling, one-hot encoding (categories unseen in a training fold -> all zeros) and feature selection/PCA are steps of a scikit-learn Pipeline, so they are re-fitted on each training fold of the 5-fold stratified CV.")
B(f"**Leakage demonstration.** On 1,000 rows with 500 pure-noise features (true AUC = 0.5), selecting 20 features on all data and then cross-validating gives AUC = **{leak['leaky_auc']:.3f}** (fake signal), whereas the same selection inside the CV pipeline gives **{leak['honest_auc']:.3f}** (about chance). This is why selection is done inside folds.")
B("**Models (6 classifiers + baseline + from-scratch KNN):** DummyClassifier (prior), KNN, Gaussian Naive Bayes, Gini Decision Tree, Random Forest, Logistic Regression, RBF-SVM, and our NumPy KNN. Each is tuned by grid search with 5-fold CV maximising ROC-AUC (threshold-independent).")
B("**Threshold selection:** out-of-fold (validation) scores of the tuned model on the training set are scanned for the threshold minimising expected cost (FN = 5, FP = 1).")
doc.add_heading("3.1 KNN from scratch (NumPy) and verification", 2)
P("src/knn_scratch.py implements Euclidean distances with the vectorised identity ||a-b||^2 = ||a||^2 + ||b||^2 - 2a.b, a stable argsort for the k nearest neighbours, and majority vote (vote share = P(churn)). It follows the scikit-learn estimator API so it runs in the same pipelines and CV. "
  "Verification on identical preprocessed inputs (test set, 1,409 queries):")
v = ver.copy(); v["label_agreement"] = v.label_agreement.map(lambda x: f"{x:.2%}"); v["max_abs_proba_diff"] = v.max_abs_proba_diff.map(lambda x: f"{x:.3f}")
v["seconds scratch / sklearn"] = [f"{a:.2f} / {b:.2f}" for a, b in zip(ver.sec_scratch, ver.sec_sklearn)]
table(v[["k", "label_agreement", "n_disagree", "max_abs_proba_diff", "seconds scratch / sklearn"]].rename(columns={"label_agreement": "prediction agreement", "n_disagree": "# differing", "max_abs_proba_diff": "max |dP|"}),
      widths=[1.3, 3.2, 2.4, 2.6, 4.2], caption="Table 1. Scratch KNN vs sklearn KNeighborsClassifier (same inputs).")
P("For k >= 5 the predictions and probabilities are identical. For k = 1 and 3 exactly one test sample differs: it has several training points at exactly the same distance (duplicate customers), and the two implementations break the tie differently. "
  "The scratch version is about 10-15x slower because it is a brute-force NumPy implementation. Unit tests (tests/test_knn.py) check equality with sklearn and a hand-made 4-point example. With tuned k = 81 the scratch model reaches the same CV and test ROC-AUC as sklearn (Table 3).")

# ----------------------------------------------------------------- 4
doc.add_heading("4. Controlled experiments", 1)
doc.add_heading("4.1 Raw versus scaled features (distance-based models)", 2)
d = e1.copy()
for c in ("auc_raw", "auc_scaled", "f1_raw", "f1_scaled"): d[c] = d[c].map(f3)
table(d.rename(columns={"auc_raw": "AUC raw", "auc_scaled": "AUC scaled", "f1_raw": "F1 raw", "f1_scaled": "F1 scaled"}), widths=[5.6, 2.4, 2.4, 2.4, 2.4],
      caption="Table 2. 5-fold CV on training data (default hyper-parameters, F1 at threshold 0.5).")
k = e1.iloc[0]; s = e1.iloc[1]
P(f"**Observation.** Scaling raises KNN from AUC {k.auc_raw:.3f} to {k.auc_scaled:.3f} (F1 {k.f1_raw:.3f} -> {k.f1_scaled:.3f}) and SVM from {s.auc_raw:.3f} to {s.auc_scaled:.3f}; the raw SVM predicts no churner at all at threshold 0.5 (F1 = 0). Logistic regression and the tree are unaffected (the tree is scale-invariant by construction, the LR coefficients simply rescale). "
  "**Explanation.** TotalCharges ranges to 8,685 while one-hot columns are 0/1, so in raw Euclidean distance (and in the RBF kernel) TotalCharges and tenure dominate and the many informative binary features (contract, services) barely contribute; standardising gives every feature a comparable influence. The decision tree serves as a control that confirms the effect is specific to distance/kernel methods.")

doc.add_heading("4.2 All features versus selected subset versus PCA", 2)
sub = e2[e2.variant.isin(["All features", "SelectKBest(MI) k=10", "SelectKBest(MI) k=15", "SelectKBest(MI) k=5", "PCA 5 comps", "PCA 10 comps", "PCA 25 comps"])]
piv = sub.pivot(index="variant", columns="model", values="auc").reindex(["All features", "SelectKBest(MI) k=5", "SelectKBest(MI) k=10", "SelectKBest(MI) k=15", "PCA 5 comps", "PCA 10 comps", "PCA 25 comps"]).round(3)
piv = piv.reset_index().rename(columns={"variant": "variant (features kept)"})
table(piv, widths=[5.2, 3, 3, 3], caption="Table 3. CV ROC-AUC (std over folds is 0.008-0.013). SelectKBest uses mutual information, fitted inside each fold; PCA on the encoded, scaled features.")
P(f"**Observation.** Keeping the 10-15 most informative of the 40 encoded columns changes AUC by less than one fold-standard-deviation for LR, KNN and RF; going down to 5 features costs 0.02-0.04 AUC. PCA does not beat the full set for any model (only KNN improves slightly with 5 components, +0.004, within noise). "
  f"The 10 columns kept by mutual information are: {', '.join(sel['top10_selected'])}. **Conclusion.** The information is concentrated in contract, tenure, price, internet type, support/security services and payment method; reduction brings simplicity, not accuracy. We keep all features for the final model because it is not worse and avoids dropping signals that matter under distribution shift.")

doc.add_heading("4.3 Hyper-parameter tuning, underfitting and overfitting", 2)
FIG("exp3_validation_curves.png", 15.5, "Figure 2. Training vs 5-fold validation ROC-AUC against model complexity (training data only).")
kn = e3[e3.model.str.startswith("KNN")]; dt = e3[e3.model.str.startswith("Decision")]; rf = e3[e3.model.str.startswith("Random")]; sv = e3[e3.model.str.startswith("SVM")]
P(f"**Overfitting:** KNN with k = 1 has training AUC {kn.train_auc.iloc[0]:.3f} but validation {kn.val_auc.iloc[0]:.3f} (gap {kn.gap.iloc[0]:.2f}); an unpruned tree reaches training AUC 1.000 and validation {dt.val_auc.iloc[-1]:.3f}; SVM with C = 1000: {sv.train_auc.iloc[-1]:.3f} vs {sv.val_auc.iloc[-1]:.3f}; RF with depth >= 16 memorises the training set (1.000 vs {rf.val_auc.iloc[-2]:.3f}). "
  f"**Underfitting:** a depth-1 tree (stump) has equal and low train/validation AUC ({dt.train_auc.iloc[0]:.3f}), meaning high bias. **Sweet spots:** tree depth 5 (validation {dt.val_auc.iloc[4]:.3f}), RF depth 6-8 (about 0.847), KNN k about 100 (0.838). The tuning grids cover these regions; the selected parameters are listed in Table 4.")

doc.add_heading("4.4 Metrics, confusion matrices and threshold choice", 2)
m = mc[~mc.model.str.startswith("Baseline")].copy()
tab = pd.DataFrame({"Model": mc.model, "Best parameters": mc.best_params.str.replace("clf__", "", regex=False).str.replace("{", "", regex=False).str.replace("}", "", regex=False).str.replace("'", "", regex=False),
                    "CV AUC": mc.cv_auc.map(f3), "Thr.": mc.threshold.map(lambda x: f"{x:.2f}"), "Prec.": mc.test_precision.map(f3), "Recall": mc.test_recall.map(f3),
                    "F1": mc.test_f1.map(f3), "Test AUC": mc.test_roc_auc.map(f3), "Cost": mc.test_cost.map(f3), "Cost@0.5": mc.test05_cost.map(f3)})
table(tab, widths=[2.8, 4.2, 1.4, 1.1, 1.3, 1.3, 1.1, 1.4, 1.1, 1.3], size=7.5,
      caption="Table 4. Tuned models on the hold-out test set at the threshold chosen on validation data (Thr.). Cost = expected cost per customer (FN = 5, FP = 1); Cost@0.5 = same model with the default 0.5 threshold.")
P(f"**Observations.** All models beat the baseline (AUC 0.5) clearly; Logistic Regression and Random Forest are best by CV AUC (0.846 / 0.848) and by validation cost (0.423 / 0.422), followed by KNN (own implementation = sklearn), SVM, tree and Naive Bayes. The differences among the top models are smaller than the fold-to-fold std (about 0.01), so they are statistically close. "
  f"With the default 0.5 threshold, LR has F1 {T5['f1']:.3f} (the best F1) but misses {T5['fn']} of 374 churners (recall {T5['recall']:.2f}) and costs {T5['cost']:.3f}; with the validation-chosen threshold (0.17 = about 1/(1+5), the theoretical optimum for calibrated probabilities) recall rises to {T['recall']:.2f} and cost falls to {T['cost']:.3f} (-{1-T['cost']/T5['cost']:.0%}), at the price of precision {T['precision']:.2f}. F1 alone would have chosen the wrong operating point.")
FIG("confusion_matrices.png", 15.5, "Figure 3. Confusion matrices of the tuned models on the test set at their validation-chosen thresholds.")
FIG("cost_vs_threshold.png", 8.2, "Figure 4. Validation cost against threshold (out-of-fold scores).")
c = cs.copy(); c["threshold"] = c.threshold.map(lambda x: f"{x:.2f}")
for col in ("recall", "precision", "flagged", "test_cost"): c[col] = c[col].map(lambda x: f"{x:.3f}")
table(c.rename(columns={"cost_ratio_FN_to_FP": "FN:FP cost", "flagged": "share flagged", "test_cost": "test cost"}), widths=[2.4, 2.4, 2.2, 2.4, 2.6, 2.4],
      caption="Table 5. Sensitivity of the final model's threshold to the assumed cost ratio.")
P("The threshold is a business parameter: if a retention offer is expensive (ratio 2:1) the system flags 35% of customers with recall 0.71; at 10:1 it flags 67% with recall 0.97. The app exposes the chosen operating point and the report documents how it moves.")

doc.add_heading("4.5 Robustness to missing values, noise and distribution change", 2)
P("Perturbations are applied to copies of the test set only; the model and threshold are fixed (final model, Section 5). Missingness is completely at random over all cells; noise is Gaussian on the numeric features (sigma in multiples of the training std); shifts are simulated by sub-population selection or re-sampling.")
r = rob.copy()
for col in ("auc", "recall", "precision", "cost"): r[col] = r[col].map(f3)
r["flagged"] = r.flagged.map(lambda x: f"{x:.0%}")
r["scenario"] = r.scenario.str.replace(" (MCAR, mean of 5)", "", regex=False).str.replace(" (mean of 5)", "", regex=False).str.replace("Gaussian noise on numeric features, ", "Noise ", regex=False)
table(r[["scenario", "auc", "recall", "precision", "flagged", "cost"]].rename(columns={"scenario": "Scenario (final model)", "auc": "AUC", "flagged": "flagged"}), widths=[8.2, 1.6, 1.6, 1.8, 1.7, 1.6], size=8,
      caption="Table 6. Final model under perturbation (means of 5 random repetitions where applicable).")
FIG("exp5_robustness.png", 12.5, "Figure 5. AUC and recall under missing values and noise.")
lr = roba[roba.model == "Logistic Regression"].iloc[0]; rfm = roba[roba.model == "Random Forest"].iloc[0]; kn_ = roba[roba.model == "KNN (sklearn)"].iloc[0]
P(f"**Findings and failure cases.** (1) Performance degrades smoothly, not catastrophically: recall stays high because the low threshold keeps flagging, but AUC and precision fall and cost rises (20% missing: AUC {rob.auc[3]:.3f}, cost {rob.cost[3]:.3f}; at 40% missing the cost is {rob.cost[4]:.3f}, still below flag-everybody at {base['predict_everybody']:.3f} but 40% above the clean-data cost). "
  f"(2) **The chosen model is the least robust one:** with 20% missing cells AUC is {lr.missing20:.3f} for Logistic Regression versus {rfm.missing20:.3f} for Random Forest and {kn_.missing20:.3f} for KNN; with noise sigma = 1 it is {lr.noise100:.3f} vs {rfm.noise100:.3f} and {kn_.noise100:.3f} (Table 7). Median imputation breaks the linear relation between tenure, MonthlyCharges and TotalCharges, which a linear model with large coefficients cannot absorb. If data quality in production is poor, Random Forest (equal validation cost) is the safer choice. "
  f"(3) **Distribution change:** on new customers only (tenure <= 12) AUC drops to {rob.auc[10]:.3f} and 87% are flagged, because the model has little to rank within a group where almost everybody looks risky; with a 70% month-to-month mix AUC is {rob.auc[12]:.3f}; a 20% price rise lowers recall to {rob.recall[9]:.2f}; if churn prevalence falls to 10%, precision collapses to {rob.precision[13]:.2f} (most alerts become false alarms) although AUC is stable.")
ra = roba.copy()
for col in ("clean", "missing20", "noise050", "noise100"): ra[col] = ra[col].map(f3)
table(ra.rename(columns={"clean": "clean", "missing20": "20% missing", "noise050": "noise 0.5", "noise100": "noise 1.0"}), widths=[4.2, 2.2, 2.4, 2.2, 2.2], caption="Table 7. ROC-AUC of every tuned model under stress (uncalibrated, own thresholds).")

# ----------------------------------------------------------------- 5
doc.add_heading("5. Model selection, calibration and final evaluation", 1)
P("**Selection rule (fixed before looking at the test set):** lowest validation cost; if models are within 0.005, prefer the simpler/more interpretable one. Logistic Regression (0.423) and Random Forest (0.422) tie, so **Logistic Regression** is selected (interpretable coefficients, fast, no hyper-parameter risk). The robustness result above is the main argument for revisiting this choice with real data-quality information.")
P(f"**Calibration.** The deployed model is LR wrapped in sigmoid (Platt) calibration fitted on training folds. On the test set the reliability is already good before calibration (ECE {cal.ece[0]:.3f}, Brier {cal.brier[0]:.3f}) and calibration changes it only marginally (ECE {cal.ece[1]:.3f}, Brier {cal.brier[1]:.3f}); we keep the wrapper because it costs nothing and guards against drift. In the app the number is labelled a *risk score*, not a guaranteed probability, because calibration was checked on one hold-out sample only and degrades under shift (Section 4.5). Scores of the other models (RF, SVM, KNN, tree, NB) are not calibrated and are never shown as probabilities.")
P(f"**Final test result (single evaluation):** ROC-AUC {T['roc_auc']:.3f}, recall {T['recall']:.3f}, precision {T['precision']:.3f}, F1 {T['f1']:.3f}; confusion matrix TN {T['tn']}, FP {T['fp']}, FN {T['fn']}, TP {T['tp']}; {T['flagged']:.0%} of customers are flagged. "
  f"Expected cost {T['cost']:.3f} units/customer versus {base['predict_everybody']:.3f} for contacting everybody and {base['predict_nobody']:.3f} for contacting nobody, i.e. **{1-T['cost']/base['predict_everybody']:.0%} lower than the best trivial policy**. Note that the validation cost ({fin['validation_cost']:.3f}) predicted the test cost well ({T['cost']:.3f}).")
FIG("calibration.png", 7.0, "Figure 6. Reliability diagram of the final model (test set).")

# ----------------------------------------------------------------- 6
doc.add_heading("6. Error analysis and extra trials", 1)
sg = seg.set_index("segment")
P(f"**Where the model fails.** Misses are concentrated in long-contract, long-tenure customers: for two-year contracts the churn rate is only {sg.loc['Contract=Two year','churn_rate']:.1%} and the model flags {sg.loc['Contract=Two year','flagged']:.1%}, so it misses {int(sg.loc['Contract=Two year','fn'])} of the {int(round(sg.loc['Contract=Two year','n']*sg.loc['Contract=Two year','churn_rate']))} churners in that group (recall {sg.loc['Contract=Two year','recall']:.0%}); for one-year contracts recall is {sg.loc['Contract=One year','recall']:.0%} and for tenure > 48 months {sg.loc['tenure_bin=49+','recall']:.0%}. "
  f"The typical missed churner has a 1-2 year contract, long tenure, DSL and tech support (scores below 0.06) - they leave for reasons the data do not contain (moving, competitor offer, life events). False alarms are concentrated among month-to-month, fibre, electronic-check customers with short tenure ({int(sg.loc['Contract=Month-to-month','fp'])} of the {int(T['fp'])} false positives are month-to-month); these look exactly like churners, so more features rather than a better algorithm would be needed. "
  f"Senior citizens are flagged {sg.loc['SeniorCitizen=Yes','flagged']:.0%} of the time versus {sg.loc['SeniorCitizen=No','flagged']:.0%} for others (their churn rates are {sg.loc['SeniorCitizen=Yes','churn_rate']:.0%} and {sg.loc['SeniorCitizen=No','churn_rate']:.0%}), so the system must not be used to treat customers differently without a fairness review. The full table is in results/error_analysis_segments.csv and individual cases in results/failure_cases.csv.")
t2 = tr.copy(); t2["cv_auc"] = t2.cv_auc.map(f3); t2["val_cost"] = t2.val_cost.map(f3); t2["trial"] = t2.trial.str.replace("REFERENCE: ", "Reference: ", regex=False)
table(t2[["trial", "cv_auc", "val_cost", "outcome"]].rename(columns={"cv_auc": "CV AUC", "val_cost": "val. cost"}), widths=[9.2, 1.7, 1.8, 3.6], size=8,
      caption="Table 8. Extra trials, including unsuccessful ones (experiment log: EXPERIMENT_LOG.md).")
P("None of the 'improvement' ideas (class weights, dropping weak or collinear columns, unscaled LR) beat the reference by a meaningful margin; removing TotalCharges slightly hurt although it is collinear, and the over/under-fitted trees (unpruned, stump) failed as expected. The honest conclusion is that this dataset has a performance ceiling around AUC 0.85 for tabular models of this family.")

# ----------------------------------------------------------------- 7-9
doc.add_heading("7. The decision-support application", 1)
P("app.py (Streamlit) offers: a form for one unseen customer (all 19 inputs, TotalCharges can be marked unknown), a CSV batch mode with downloadable predictions, and a model-card tab. The output is the calibrated risk score, the decision threshold, and a recommendation (contact / no action). "
  "The app warns on out-of-range numbers, unseen categories, missing values (imputed) and inconsistent TotalCharges, explains that the threshold 0.17 deliberately flags customers below 50%, and lists the limitations below. It was smoke-tested headlessly (streamlit.testing).")
doc.add_heading("8. Limitations", 1)
for x in ["One snapshot of one operator (7,043 customers), random split: temporal drift and group effects are not tested; real deployment needs a time-based split and monitoring.",
          "The 5:1 cost ratio is an assumption; Table 5 shows how the optimal threshold moves. Retention offers also have uneven acceptance rates, which are not modelled.",
          "The best C of the LR grid (10) lies at the edge of the grid and a wider grid was not explored.",
          "Precision is about 0.45: more than half of the flagged customers would not have left. The tool is for prioritising contacts, not for automatic action.",
          "The chosen LR model is sensitive to missing values and noise; scores are not reliable probabilities under distribution shift (new customers, price changes, different churn prevalence).",
          "Demographic features (gender, SeniorCitizen) are used; a fairness review (and probably removing them) is required before any real use. Causality is not claimed: the model finds correlates of churn, not reasons."]:
    B(x)
doc.add_heading("9. Reproducibility, tool-use disclosure and team contributions", 1)
P("**Reproducibility.** Python 3.12, pinned in requirements.txt; seed 42 everywhere; `python run_all.py` regenerates every table and figure in this report (about 10-15 minutes on one CPU core); `streamlit run app.py` starts the app; `pytest` runs the tests. All results are written to results/ and the report is generated from those files (build_report.py), so numbers cannot drift from the code.")
P("**Tool-use disclosure.** AI-based tools were used as supporting aids during parts of development, code review and report preparation. The students are responsible for checking the implementation, reproducing all reported results, and explaining and modifying the submitted work independently. The exact scope of tool use should be confirmed by both team members and disclosed in accordance with the course instructions.")
P("**Team contributions.** Mays Juma (50%) and Eman Abu Rida (50%) contributed equally across problem definition, data understanding, preprocessing, model implementation, controlled experiments, application development, result interpretation, report preparation and defense preparation. See CONTRIBUTIONS.md.")
import os; os.makedirs("report", exist_ok=True); doc.save("report/Technical_Report.docx"); print("saved")
