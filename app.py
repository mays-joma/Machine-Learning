"""Streamlit decision-support app: customer churn early warning.
Run:  streamlit run app.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="Churn Decision Support", page_icon="📞", layout="wide")


@st.cache_resource
def load():
    model = joblib.load(ROOT / "models" / "final_model.joblib")
    meta = json.load(open(ROOT / "models" / "metadata.json"))
    return model, meta


try:
    model, meta = load()
except FileNotFoundError:
    st.error("Model not found. Run `python run_all.py` (or `python -m src.stage3_final`) first.")
    st.stop()

THR = meta["threshold"]
st.title("📞 Customer Churn - Decision Support System")
st.caption("Intended user: retention team of a telecom operator. Decision: which customers to contact with a "
           f"retention offer. Cost model: missing a churner = {meta['cost_fn']:.0f} units, "
           f"a needless offer = {meta['cost_fp']:.0f} unit.")


def predict(df: pd.DataFrame):
    score = model.predict_proba(df[meta["features"]])[:, 1]
    return score, (score >= THR).astype(int)


def warnings_for(df: pd.DataFrame):
    msgs = []
    for c, (lo, hi) in meta["num_range"].items():
        bad = df[c].notna() & ((df[c] < lo) | (df[c] > hi))
        if bad.any():
            msgs.append(f"{c}: {int(bad.sum())} value(s) outside the training range [{lo:g}, {hi:g}] - extrapolation, treat with caution.")
    for c in meta["cat_cols"]:
        bad = df[c].notna() & ~df[c].isin(meta["cat_values"][c])
        if bad.any():
            msgs.append(f"{c}: unseen category {sorted(df.loc[bad, c].unique().tolist())} - encoded as all-zeros, prediction unreliable.")
    miss = int(df[meta["features"]].isna().sum().sum())
    if miss:
        msgs.append(f"{miss} missing value(s) were filled with the training median / most frequent value (imputation lowers reliability).")
    return msgs


tab1, tab2, tab3 = st.tabs(["Single customer", "Batch (CSV)", "Model card & limitations"])

with tab1:
    c1, c2, c3 = st.columns(3)
    d = meta["defaults"]; cv = meta["cat_values"]; nr = meta["num_range"]
    vals = {}
    with c1:
        st.subheader("Account")
        vals["tenure"] = st.number_input("tenure (months)", 0, 120, int(d["tenure"]))
        vals["MonthlyCharges"] = st.number_input("MonthlyCharges", 0.0, 500.0, float(d["MonthlyCharges"]), 0.05)
        unknown_tc = st.checkbox("TotalCharges unknown")
        tc = st.number_input("TotalCharges", 0.0, 50000.0, float(round(vals["tenure"] * vals["MonthlyCharges"], 2)), 0.05, disabled=unknown_tc)
        vals["TotalCharges"] = np.nan if unknown_tc else tc
        for c in ["Contract", "PaperlessBilling", "PaymentMethod"]:
            vals[c] = st.selectbox(c, cv[c], index=cv[c].index(d[c]))
    with c2:
        st.subheader("Services")
        for c in ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup"]:
            vals[c] = st.selectbox(c, cv[c], index=cv[c].index(d[c]))
    with c3:
        st.subheader("More services / demographics")
        for c in ["DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "gender", "SeniorCitizen", "Partner", "Dependents"]:
            vals[c] = st.selectbox(c, cv[c], index=cv[c].index(d[c]))

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([vals])
        score, flag = predict(row)
        s = float(score[0])
        m1, m2, m3 = st.columns(3)
        m1.metric("Churn risk score", f"{s:.0%}")
        m2.metric("Decision threshold", f"{THR:.0%}")
        m3.metric("Recommendation", "CONTACT - offer retention deal" if flag[0] else "No action")
        st.progress(min(max(s, 0.0), 1.0))
        st.info(f"Score is a sigmoid-calibrated estimate from the **{meta['model']}** model. "
                f"Calibration was checked on a hold-out set only; treat it as a ranking/risk indicator, not an exact probability. "
                f"The threshold {THR:.2f} was chosen on validation data to minimise expected cost, "
                f"so scores above it are flagged even though they are below 50%.")
        for w in warnings_for(row):
            st.warning(w)
        if abs(vals["TotalCharges"] - vals["tenure"] * vals["MonthlyCharges"]) > 0.35 * max(vals["TotalCharges"], 1) if not unknown_tc else False:
            st.warning("TotalCharges is inconsistent with tenure x MonthlyCharges - check the inputs.")

with tab2:
    st.write("Upload a CSV with the columns: `" + "`, `".join(meta["features"]) + "`")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        missing_cols = [c for c in meta["features"] if c not in df.columns]
        if missing_cols:
            st.error(f"Missing columns: {missing_cols}")
        else:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
            if df["SeniorCitizen"].dtype != object:
                df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
            for w in warnings_for(df):
                st.warning(w)
            score, flag = predict(df)
            out = df.copy(); out["churn_risk_score"] = score.round(3); out["contact"] = flag
            st.write(f"{int(flag.sum())} of {len(out)} customers flagged ({flag.mean():.0%}).")
            st.dataframe(out.sort_values("churn_risk_score", ascending=False), use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")

with tab3:
    t = meta["test"]
    st.subheader(f"Final model: {meta['model']} + {meta['calibration']}")
    st.write(f"Evaluated **once** on a stratified 20% hold-out test set (threshold {THR:.2f} chosen on out-of-fold validation data).")
    st.table(pd.DataFrame({"metric": ["ROC-AUC", "Recall", "Precision", "F1", "Brier", "Expected cost / customer", "Share flagged"],
                           "value": [t["roc_auc"], t["recall"], t["precision"], t["f1"], t["brier"], t["cost"], t["flagged"]]}).round(3))
    st.markdown("""
**Limitations - read before use**
- Trained on one telecom dataset (7,043 customers, one snapshot); no time split, so drift over time is untested.
- The cost ratio (FN : FP = 5 : 1) is an assumption; change it and the best threshold changes (see report).
- Precision is modest: most flagged customers will *not* churn. The tool prioritises, it does not decide.
- Scores are calibrated on hold-out data only and degrade under missing values, noise and population shift (see robustness experiments).
- Customers with tenure 0 have no TotalCharges and are imputed. Unseen categories are not handled meaningfully.
- Model uses demographic features (gender, SeniorCitizen): review fairness before any real deployment.
""")
