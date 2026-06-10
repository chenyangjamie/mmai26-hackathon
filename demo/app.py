"""Clinical strand — Evidence Dashboard + AI Readiness Decision Support.

Launch:  streamlit run app.py
CLI:     python app.py          (runs pipeline, prints metrics, no UI)

Tabs:
  1  Model Performance     — ROC, PR, DCA, calibration, ECE, side-by-side metrics
  2  Subgroup Equity       — AUROC/sensitivity across clinical subgroups (labelled)
  3  Explainability        — SHAP + feature importance + patient-level analysis
  4  Failure Mode Catalogue — FN/FP profiles, clinical narratives, blind spots
  5  Clinical Deployment   — ward simulation, readiness rubric, one-pager summary
  6  Submission            — JSON evidence cards auto-populated from computed metrics
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import (
    compute_metrics,
    roc_curve_data,
    pr_curve_data,
    compute_calibration,
    compute_subgroup_metrics,
    profile_failure_modes,
    clinical_translation,
    expected_calibration_error,
    decision_curve_analysis,
)

# ── paths ─────────────────────────────────────────────────────────────────────

PROC_DIR   = ROOT / "data" / "processed"
MODEL_DIR  = ROOT / "saved_models"
RAW_DIR    = ROOT / "data" / "raw"
PROJ_ROOT  = ROOT.parent
ICU_CSV    = PROJ_ROOT / "data" / "raw" / "icu_patients.csv"

THRESHOLD_A = 0.35
THRESHOLD_B = 0.40
THRESHOLD_C = 0.40
TARGET = "deteriorated_24h"
_VERDICTS = ["CONDITIONAL", "APPROVE", "NOT APPROVED"]

# ── display name mappings ─────────────────────────────────────────────────────

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "sofa_score":             "SOFA Score (organ failure severity)",
    "icu_lactate":            "ICU Lactate (tissue oxygen delivery)",
    "hr_mean":                "Mean Heart Rate (bpm)",
    "spo2_mean":              "Mean O2 Saturation (%)",
    "spo2_min":               "Minimum O2 Saturation (%)",
    "icu_creatinine":         "ICU Creatinine (kidney function)",
    "surgery_enc":            "Surgery Type (encoded)",
    "has_notes":              "Clinical Notes Available",
    "note_risk_score_filled": "NLP Note Risk Score",
    "blood_loss_missing":     "Blood Loss Unmeasured (MNAR)",
    "blood_loss_imputed":     "Estimated Blood Loss (mL)",
    "urgency_enc":            "Admission Urgency",
    "asa_class":              "ASA Physical Status Class",
    "sbp_mean":               "Mean Systolic Blood Pressure (mmHg)",
    "age":                    "Age (years)",
    "sex_enc":                "Sex",
    "op_duration_h":          "Operation Duration (hours)",
    "transfused":             "Received Transfusion",
    "has_diabetes":           "Diabetes",
    "has_hypertension":       "Hypertension",
    "preop_creatinine":       "Pre-op Creatinine",
    "preop_wbc":              "Pre-op WBC",
    "preop_lactate":          "Pre-op Lactate",
    "hr_std":                 "Heart Rate Variability (SD)",
    "rr_mean":                "Mean Respiratory Rate",
    "rr_std":                 "Respiratory Rate Variability (SD)",
    "temp_mean":              "Mean Temperature (C)",
    "icu_wbc":                "ICU WBC",
    "icu_bilirubin":          "ICU Bilirubin",
    "icu_hours":              "ICU Hours",
}

SUBGROUP_LABELS: dict[str, dict] = {
    "has_notes": {
        "0": "No clinical notes",
        "1": "Notes present",
        0: "No clinical notes",
        1: "Notes present",
    },
    "blood_loss_missing": {
        "0": "Blood loss recorded",
        "1": "Blood loss unmeasured (MNAR)",
        0: "Blood loss recorded",
        1: "Blood loss unmeasured (MNAR)",
    },
    "asa_class": {
        "1": "ASA I (Healthy)",
        "2": "ASA II (Mild disease)",
        "3": "ASA III (Severe disease)",
        "4": "ASA IV (Life-threatening)",
        "5": "ASA V (Moribund)",
        1: "ASA I (Healthy)",
        2: "ASA II (Mild disease)",
        3: "ASA III (Severe disease)",
        4: "ASA IV (Life-threatening)",
        5: "ASA V (Moribund)",
    },
    "age_band": {
        "under_65": "Under 65",
        "65_to_74": "65-74 years",
        "75_plus":  "75+ years",
    },
}


def _apply_subgroup_label(group_col: str, value) -> str:
    mapping = SUBGROUP_LABELS.get(group_col, {})
    return str(mapping.get(value, mapping.get(str(value), str(value))))


def _fn(feature: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(feature, feature)


# ── JSON helpers ──────────────────────────────────────────────────────────────

def _load_ref(filename: str) -> dict:
    p = ROOT / "reference" / filename
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_ref(filename: str, data: dict) -> None:
    p = ROOT / "reference" / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ── data loading ──────────────────────────────────────────────────────────────

def _load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_df   = pd.read_csv(PROC_DIR / "test.csv")
    notes_df  = pd.read_csv(RAW_DIR / "notes.csv")   if (RAW_DIR / "notes.csv").exists()   else pd.DataFrame()
    vitals_df = pd.read_csv(RAW_DIR / "vitals_series.csv") if (RAW_DIR / "vitals_series.csv").exists() else pd.DataFrame()
    pids = set(test_df["patient_id"])
    test_notes  = notes_df[notes_df["patient_id"].isin(pids)].reset_index(drop=True)  if len(notes_df)  else pd.DataFrame()
    test_vitals = vitals_df[vitals_df["patient_id"].isin(pids)].reset_index(drop=True) if len(vitals_df) else pd.DataFrame()
    return test_df, test_notes, test_vitals


def _ensure_models() -> bool:
    return (MODEL_DIR / "model_a.joblib").exists() and (MODEL_DIR / "model_b.joblib").exists()


def _run_pipeline() -> dict:
    if not (PROC_DIR / "test.csv").exists():
        raise FileNotFoundError("Processed data not found. Run:  python src/train.py")
    if not _ensure_models():
        raise FileNotFoundError("Saved models not found. Run:  python src/train.py")

    test_df, test_notes, test_vitals = _load_data()
    y_test = test_df[TARGET].values

    model_a = joblib.load(MODEL_DIR / "model_a.joblib")
    y_prob_a = model_a.predict_proba_full(test_df, test_notes, test_vitals)[:, 1]
    fi_a = model_a.feature_importance()

    model_b = joblib.load(MODEL_DIR / "model_b.joblib")
    y_prob_b = model_b.predict_proba(test_df)[:, 1]
    fi_b = model_b.feature_importance()

    # Model C — load if trained, otherwise train on-the-fly (LR trains in <2s)
    model_c_path = MODEL_DIR / "model_c.joblib"
    if model_c_path.exists():
        model_c = joblib.load(model_c_path)
    else:
        from models.model_c import ModelC
        train_df_cached = pd.read_csv(PROC_DIR / "train.csv")
        model_c = ModelC()
        model_c.fit(train_df_cached, train_df_cached[TARGET].values)
        joblib.dump(model_c, model_c_path)
    y_prob_c = model_c.predict_proba(test_df)[:, 1]
    fi_c = model_c.feature_importance()

    ma = compute_metrics(y_test, y_prob_a, threshold=THRESHOLD_A, model_name="model_a")
    mb = compute_metrics(y_test, y_prob_b, threshold=THRESHOLD_B, model_name="model_b")
    mc = compute_metrics(y_test, y_prob_c, threshold=THRESHOLD_C, model_name="model_c")

    ece_a = expected_calibration_error(y_test, y_prob_a)
    ece_b = expected_calibration_error(y_test, y_prob_b)
    ece_c = expected_calibration_error(y_test, y_prob_c)

    dca_a = decision_curve_analysis(y_test, y_prob_a)
    dca_b = decision_curve_analysis(y_test, y_prob_b)
    dca_c = decision_curve_analysis(y_test, y_prob_c)

    return {
        "test_df": test_df,
        "y_test": y_test,
        "y_prob_a": y_prob_a, "y_prob_b": y_prob_b, "y_prob_c": y_prob_c,
        "ma": ma, "mb": mb, "mc": mc,
        "fi_a": fi_a, "fi_b": fi_b, "fi_c": fi_c,
        "ece_a": ece_a, "ece_b": ece_b, "ece_c": ece_c,
        "dca_a": dca_a, "dca_b": dca_b, "dca_c": dca_c,
        "model_a": model_a, "model_b": model_b, "model_c": model_c,
    }


# ── CLI mode ──────────────────────────────────────────────────────────────────

def run() -> None:
    result = _run_pipeline()
    for m in [result["ma"], result["mb"], result["mc"]]:
        sp = round(result[f'y_test'].sum() / len(result['y_test']), 3)
        print(
            f"{m['model']:10s}  AUROC={m['auroc']}  "
            f"Sensitivity={m['sensitivity']}  Brier={m['brier_score']}"
        )


# ── Streamlit helpers ─────────────────────────────────────────────────────────

def _badge(label: str, value: str, colour: str) -> str:
    return (
        f'<span style="background:{colour};color:white;padding:2px 8px;'
        f'border-radius:4px;font-size:0.85em;margin-right:4px">{label}: {value}</span>'
    )


def _verdict_colour(verdict: str) -> str:
    return {"APPROVE": "#2ca02c", "CONDITIONAL": "#ff7f0e", "NOT APPROVED": "#d62728"}.get(verdict, "#888")


# ── Rubric (Challenge 1) ──────────────────────────────────────────────────────

def _rubric_score(metrics: dict, subgroup_df: pd.DataFrame | None) -> dict:
    results: dict[str, dict] = {}

    def _grade(value: float, approve: float, cond: float, higher_is_better: bool = True) -> str:
        if higher_is_better:
            if value >= approve: return "APPROVE"
            if value >= cond:    return "CONDITIONAL"
            return "NOT APPROVED"
        else:
            if value <= approve: return "APPROVE"
            if value <= cond:    return "CONDITIONAL"
            return "NOT APPROVED"

    results["discrimination"] = {
        "label": "Discrimination (AUROC)",
        "value": metrics["auroc"],
        "grade": _grade(metrics["auroc"], 0.80, 0.70),
        "approve": ">= 0.80", "conditional": "0.70-0.80", "reject": "< 0.70",
    }
    results["sensitivity"] = {
        "label": "Safety sensitivity",
        "value": metrics["sensitivity"],
        "grade": _grade(metrics["sensitivity"], 0.72, 0.60),
        "approve": ">= 0.72", "conditional": "0.60-0.72", "reject": "< 0.60",
    }
    results["calibration"] = {
        "label": "Calibration (Brier)",
        "value": metrics["brier_score"],
        "grade": _grade(metrics["brier_score"], 0.18, 0.25, higher_is_better=False),
        "approve": "<= 0.18", "conditional": "0.18-0.25", "reject": "> 0.25",
    }

    tn, fp = metrics.get("tn", 0), metrics.get("fp", 0)
    fp_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    results["alert_burden"] = {
        "label": "Alert burden (FP rate)",
        "value": round(fp_rate, 4),
        "grade": _grade(fp_rate, 0.30, 0.45, higher_is_better=False),
        "approve": "<= 0.30", "conditional": "0.30-0.45", "reject": "> 0.45",
    }

    if subgroup_df is not None and len(subgroup_df) > 1:
        auroc_vals = subgroup_df["auroc"].dropna()
        max_gap = float(auroc_vals.max() - auroc_vals.min()) if len(auroc_vals) > 1 else 0.0
        results["equity"] = {
            "label": "Subgroup equity (max AUROC gap)",
            "value": round(max_gap, 4),
            "grade": _grade(max_gap, 0.08, 0.15, higher_is_better=False),
            "approve": "<= 0.08", "conditional": "0.08-0.15", "reject": "> 0.15",
        }
    else:
        results["equity"] = {
            "label": "Subgroup equity",
            "value": None,
            "grade": "CONDITIONAL",
            "approve": "<= 0.08", "conditional": "0.08-0.15", "reject": "> 0.15",
        }

    grades = [r["grade"] for r in results.values()]
    if "NOT APPROVED" in grades:
        overall = "NOT APPROVED"
    elif grades.count("CONDITIONAL") >= 2 or "CONDITIONAL" in grades:
        overall = "CONDITIONAL"
    else:
        overall = "APPROVE"

    return {"criteria": results, "overall": overall}


# ── Tab 1 — Model Performance ─────────────────────────────────────────────────

def _tab_performance(st, result: dict) -> None:
    import plotly.graph_objects as go

    y_test = result["y_test"]
    prob_a, prob_b, prob_c = result["y_prob_a"], result["y_prob_b"], result["y_prob_c"]
    ma, mb, mc = result["ma"], result["mb"], result["mc"]
    ece_a, ece_b, ece_c = result["ece_a"], result["ece_b"], result["ece_c"]

    st.subheader("View 1 — Model Performance")

    # ── Section A: side-by-side metrics table ─────────────────────────────────
    st.markdown("#### All-model metrics comparison")

    def _specificity(m):
        return round(m["tn"] / (m["tn"] + m["fp"] + 1e-9), 4)

    def _ppv(m):
        return round(m["tp"] / (m["tp"] + m["fp"] + 1e-9), 4)

    def _npv(m):
        return round(m["tn"] / (m["tn"] + m["fn"] + 1e-9), 4)

    metrics_table = pd.DataFrame([
        {
            "Model": "A — PyKale Multimodal",
            "AUROC": ma["auroc"],
            "AUPRC": ma["auprc"],
            "Brier": ma["brier_score"],
            "ECE": ece_a["ece"],
            "Sensitivity": ma["sensitivity"],
            "Specificity": _specificity(ma),
            "PPV": _ppv(ma),
            "NPV": _npv(ma),
        },
        {
            "Model": "B — LightGBM",
            "AUROC": mb["auroc"],
            "AUPRC": mb["auprc"],
            "Brier": mb["brier_score"],
            "ECE": ece_b["ece"],
            "Sensitivity": mb["sensitivity"],
            "Specificity": _specificity(mb),
            "PPV": _ppv(mb),
            "NPV": _npv(mb),
        },
        {
            "Model": "C — Logistic Regression",
            "AUROC": mc["auroc"],
            "AUPRC": mc["auprc"],
            "Brier": mc["brier_score"],
            "ECE": ece_c["ece"],
            "Sensitivity": mc["sensitivity"],
            "Specificity": _specificity(mc),
            "PPV": _ppv(mc),
            "NPV": _npv(mc),
        },
    ])
    st.dataframe(metrics_table.set_index("Model"), use_container_width=True)

    st.info(
        "**How to read AUROC:** An AUROC of 0.72 means the model correctly ranks "
        "72 in 100 randomly chosen deteriorating-vs-stable patient pairs. "
        "AUROC 0.50 is no better than a coin flip. "
        "**ECE** (Expected Calibration Error) measures how well predicted probabilities "
        "match actual event rates — lower is better (0 = perfect calibration)."
    )

    st.markdown("---")

    # ── Section B: Threshold slider + 3-model confusion matrix ───────────────
    st.markdown("#### Threshold analysis")
    threshold = st.slider(
        "Decision threshold (move to see sensitivity/specificity trade-off)",
        0.10, 0.80, THRESHOLD_B, 0.05,
    )
    ma_t = compute_metrics(y_test, prob_a, threshold=threshold, model_name="A")
    mb_t = compute_metrics(y_test, prob_b, threshold=threshold, model_name="B")
    mc_t = compute_metrics(y_test, prob_c, threshold=threshold, model_name="C")

    c1, c2, c3 = st.columns(3)
    for col, label, mt in [(c1, "Model A (PyKale)", ma_t), (c2, "Model B (LightGBM)", mb_t), (c3, "Model C (LR)", mc_t)]:
        spec = round(mt["tn"] / (mt["tn"] + mt["fp"] + 1e-9), 3)
        col.markdown(f"**{label}**")
        col.metric("Sensitivity", mt["sensitivity"])
        col.metric("Specificity", spec)
        col.caption(f"TP={mt['tp']}  FP={mt['fp']}  TN={mt['tn']}  FN={mt['fn']}")

    st.markdown("---")

    # ── Section C: ROC curves ─────────────────────────────────────────────────
    st.markdown("#### ROC Curves — all three models")
    roc_a = roc_curve_data(y_test, prob_a)
    roc_b = roc_curve_data(y_test, prob_b)
    roc_c = roc_curve_data(y_test, prob_c)

    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=roc_a["fpr"], y=roc_a["tpr"], name=f"Model A — PyKale (AUC={ma['auroc']})", line=dict(color="#1f77b4")))
    fig_roc.add_trace(go.Scatter(x=roc_b["fpr"], y=roc_b["tpr"], name=f"Model B — LightGBM (AUC={mb['auroc']})", line=dict(color="#ff7f0e")))
    fig_roc.add_trace(go.Scatter(x=roc_c["fpr"], y=roc_c["tpr"], name=f"Model C — Logistic Regression (AUC={mc['auroc']})", line=dict(color="#2ca02c")))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), showlegend=False))
    fig_roc.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=400,
        margin=dict(t=10, b=20),
        legend=dict(x=0.55, y=0.05),
    )
    st.plotly_chart(fig_roc, use_container_width=True)

    # ── Section D: PR curves ──────────────────────────────────────────────────
    st.markdown("#### Precision-Recall Curves — all three models")
    pr_a = pr_curve_data(y_test, prob_a)
    pr_b = pr_curve_data(y_test, prob_b)
    pr_c = pr_curve_data(y_test, prob_c)
    prevalence = float(y_test.mean())

    fig_pr = go.Figure()
    fig_pr.add_trace(go.Scatter(x=pr_a["recall"], y=pr_a["precision"], name=f"Model A (AP={ma['auprc']})", line=dict(color="#1f77b4")))
    fig_pr.add_trace(go.Scatter(x=pr_b["recall"], y=pr_b["precision"], name=f"Model B (AP={mb['auprc']})", line=dict(color="#ff7f0e")))
    fig_pr.add_trace(go.Scatter(x=pr_c["recall"], y=pr_c["precision"], name=f"Model C (AP={mc['auprc']})", line=dict(color="#2ca02c")))
    fig_pr.add_hline(y=prevalence, line_dash="dash", line_color="#888", annotation_text=f"No-skill baseline ({prevalence:.0%})")
    fig_pr.update_layout(
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=380,
        margin=dict(t=10, b=20),
        legend=dict(x=0.55, y=0.95),
    )
    st.plotly_chart(fig_pr, use_container_width=True)

    # ── Section E: Decision Curve Analysis ───────────────────────────────────
    st.markdown("#### Decision Curve Analysis")
    dca_a = result["dca_a"]
    dca_b = result["dca_b"]
    dca_c = result["dca_c"]

    fig_dca = go.Figure()
    fig_dca.add_trace(go.Scatter(x=dca_a["thresholds"], y=dca_a["net_benefit"], name="Model A — PyKale", line=dict(color="#1f77b4")))
    fig_dca.add_trace(go.Scatter(x=dca_b["thresholds"], y=dca_b["net_benefit"], name="Model B — LightGBM", line=dict(color="#ff7f0e")))
    fig_dca.add_trace(go.Scatter(x=dca_c["thresholds"], y=dca_c["net_benefit"], name="Model C — Logistic Regression", line=dict(color="#2ca02c")))
    fig_dca.add_trace(go.Scatter(x=dca_b["thresholds"], y=dca_b["treat_all"], name="Treat all", line=dict(color="#d62728", dash="dash")))
    fig_dca.add_trace(go.Scatter(x=dca_b["thresholds"], y=dca_b["treat_none"], name="Treat none", line=dict(color="#888", dash="dot")))
    fig_dca.update_layout(
        xaxis_title="Threshold probability",
        yaxis_title="Net benefit per patient",
        height=380,
        margin=dict(t=10, b=20),
        legend=dict(x=0.55, y=0.95),
    )
    st.plotly_chart(fig_dca, use_container_width=True)
    st.caption(
        "Net benefit shows the clinical value of using each model at a given threshold, "
        "accounting for the harm of false alarms vs. the benefit of catching true cases. "
        "A model is useful when its curve lies above both the treat-all and treat-none lines."
    )

    # ── Section F: Calibration plots with ECE ────────────────────────────────
    st.markdown("#### Calibration plots")
    cal_a = compute_calibration(y_test, prob_a)
    cal_b = compute_calibration(y_test, prob_b)
    cal_c = compute_calibration(y_test, prob_c)

    fig_cal = go.Figure()
    fig_cal.add_trace(go.Scatter(x=cal_a["mean_predicted"], y=cal_a["fraction_positive"],
                                  mode="lines+markers", name=f"Model A (ECE={ece_a['ece']:.3f})", line=dict(color="#1f77b4")))
    fig_cal.add_trace(go.Scatter(x=cal_b["mean_predicted"], y=cal_b["fraction_positive"],
                                  mode="lines+markers", name=f"Model B (ECE={ece_b['ece']:.3f})", line=dict(color="#ff7f0e")))
    fig_cal.add_trace(go.Scatter(x=cal_c["mean_predicted"], y=cal_c["fraction_positive"],
                                  mode="lines+markers", name=f"Model C (ECE={ece_c['ece']:.3f})", line=dict(color="#2ca02c")))
    fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), name="Perfect calibration"))
    fig_cal.update_layout(
        xaxis_title="Mean predicted probability",
        yaxis_title="Observed fraction positive",
        height=360,
        margin=dict(t=10, b=20),
    )
    st.plotly_chart(fig_cal, use_container_width=True)
    st.caption(
        "A well-calibrated model's curve follows the diagonal. Points above the line mean the model "
        "underestimates risk; points below mean it overestimates. ECE summarises the gap across all bins."
    )


# ── Tab 2 — Subgroup Equity ───────────────────────────────────────────────────

def _tab_equity(st, result: dict) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    test_df = result["test_df"].copy()
    y_test  = result["y_test"]
    prob_a  = result["y_prob_a"]
    prob_b  = result["y_prob_b"]
    prob_c  = result["y_prob_c"]

    st.subheader("View 2 — Subgroup Equity")

    test_df["age_band"] = pd.cut(
        test_df["age"],
        bins=[0, 64, 74, 100],
        labels=["under_65", "65_to_74", "75_plus"],
    )

    groups = ["age_band", "surgery_type", "admission_urgency", "has_notes", "blood_loss_missing", "asa_class"]
    groups = [g for g in groups if g in test_df.columns]

    threshold = st.slider("Threshold for subgroup metrics", 0.10, 0.80, THRESHOLD_B, 0.05, key="eq_thresh")

    sg_a_all, sg_b_all, sg_c_all = [], [], []
    for g in groups:
        sg_a = compute_subgroup_metrics(test_df, prob_a, g, label_col=TARGET, threshold=threshold)
        sg_b = compute_subgroup_metrics(test_df, prob_b, g, label_col=TARGET, threshold=threshold)
        sg_c = compute_subgroup_metrics(test_df, prob_c, g, label_col=TARGET, threshold=threshold)
        sg_a_all.append(sg_a)
        sg_b_all.append(sg_b)
        sg_c_all.append(sg_c)

    sg_a_df = pd.concat(sg_a_all, ignore_index=True) if sg_a_all else pd.DataFrame()
    sg_b_df = pd.concat(sg_b_all, ignore_index=True) if sg_b_all else pd.DataFrame()
    sg_c_df = pd.concat(sg_c_all, ignore_index=True) if sg_c_all else pd.DataFrame()

    # ── Section A: pivot table ────────────────────────────────────────────────
    st.markdown("#### AUROC and Sensitivity by Clinical Subgroup")
    st.caption(
        "Subgroups where the model performs significantly worse than average "
        "represent populations where deployment requires additional caution."
    )

    if len(sg_b_df):
        pivot_rows = []
        for _, row_b in sg_b_df.iterrows():
            gcol = row_b["group_col"]
            gval = row_b["group_value"]
            label = _apply_subgroup_label(gcol, gval)
            group_detn = test_df[test_df[gcol].astype(str) == str(gval)][TARGET].mean() if gcol in test_df.columns else float("nan")

            row_a = sg_a_df[(sg_a_df["group_col"] == gcol) & (sg_a_df["group_value"] == gval)]
            row_c = sg_c_df[(sg_c_df["group_col"] == gcol) & (sg_c_df["group_value"] == gval)]

            auroc_a = float(row_a["auroc"].values[0]) if len(row_a) else float("nan")
            auroc_c = float(row_c["auroc"].values[0]) if len(row_c) else float("nan")
            sens_a  = float(row_a["sensitivity"].values[0]) if len(row_a) else float("nan")
            sens_c  = float(row_c["sensitivity"].values[0]) if len(row_c) else float("nan")

            pivot_rows.append({
                "Subgroup": label,
                "Group": gcol,
                "N": int(row_b["n_group"]),
                "Deterioration Rate": f"{group_detn:.1%}" if not np.isnan(group_detn) else "n/a",
                "Model A AUROC": round(auroc_a, 3),
                "Model B AUROC": round(float(row_b["auroc"]), 3),
                "Model C AUROC": round(auroc_c, 3),
                "Model A Sensitivity": round(sens_a, 3),
                "Model B Sensitivity": round(float(row_b["sensitivity"]), 3),
                "Model C Sensitivity": round(sens_c, 3),
            })

        pivot_df = pd.DataFrame(pivot_rows)
        st.dataframe(pivot_df.set_index("Subgroup"), use_container_width=True)

    st.markdown("---")

    # ── Section B: MNAR deep-dive ─────────────────────────────────────────────
    st.markdown("#### MNAR Analysis — clinical notes absence")

    if "has_notes" in test_df.columns:
        n_no_notes  = int((test_df["has_notes"] == 0).sum())
        n_yes_notes = int((test_df["has_notes"] == 1).sum())
        det_no  = float(test_df[test_df["has_notes"] == 0][TARGET].mean())
        det_yes = float(test_df[test_df["has_notes"] == 1][TARGET].mean())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Patients without notes", n_no_notes)
        c2.metric("Patients with notes", n_yes_notes)
        c3.metric("Deterioration rate (no notes)", f"{det_no:.1%}")
        c4.metric("Deterioration rate (notes present)", f"{det_yes:.1%}")

        if det_no > det_yes:
            st.warning(
                f"Patients without clinical notes have a HIGHER deterioration rate "
                f"({det_no:.1%} vs {det_yes:.1%}). This is the MNAR pattern: "
                f"notes are absent precisely when patients are most critically ill "
                f"and care is too urgent for documentation. Models relying on NLP "
                f"signals will systematically underestimate risk for the sickest patients."
            )

        mnar_b = sg_b_df[sg_b_df["group_col"] == "has_notes"] if len(sg_b_df) else pd.DataFrame()
        if len(mnar_b) >= 2:
            auroc_with    = mnar_b[mnar_b["group_value"] == "1"]["auroc"].values
            auroc_without = mnar_b[mnar_b["group_value"] == "0"]["auroc"].values
            if len(auroc_with) and len(auroc_without):
                gap_b = round(float(auroc_with[0]) - float(auroc_without[0]), 4)
                fn_no_notes = int(
                    ((prob_b[test_df["has_notes"] == 0] < threshold) & (y_test[test_df["has_notes"] == 0] == 1)).sum()
                )
                colour = "Model B AUROC gap (notes-present minus notes-absent):"
                if abs(gap_b) > 0.10:
                    st.error(f"{colour} **{gap_b:+.3f}** — gap exceeds 0.10 threshold. Flag in safety report.")
                elif abs(gap_b) > 0.05:
                    st.warning(f"{colour} **{gap_b:+.3f}**")
                else:
                    st.success(f"{colour} **{gap_b:+.3f}** — within acceptable range.")
                st.markdown(
                    f"Among the **{n_no_notes} patients without clinical notes**, "
                    f"Model B misses approximately **{fn_no_notes} deteriorating patients** "
                    f"at threshold {threshold}."
                )

        with st.expander("Why the notes-absent gap exists (clinical explanation)"):
            st.markdown(
                """
Patients without clinical notes tend to be the highest-acuity cases admitted as cardiac or
vascular emergencies. The absence of a note is itself a risk signal — but because **Model A**'s
text branch receives a zero vector when no note exists, it cannot exploit this signal fully.

**Models B and C** see `has_notes` as a binary feature and can use it, but cannot recover the
NLP risk score that notes-present patients provide. This creates a systematic underestimation
of risk for the most critically ill patients.

**Clinical implication:** Any deployment of these models must include an explicit override
protocol for notes-absent patients, particularly those with cardiac or vascular surgery and
ASA class >= 3. The model score should be treated as a floor, not a ceiling, for this group.
                """
            )

    st.markdown("---")

    # ── Section C: Blood loss MNAR explanation ────────────────────────────────
    if "blood_loss_missing" in test_df.columns:
        n_bl_miss = int((test_df["blood_loss_missing"] == 1).sum())
        det_bl_miss = float(test_df[test_df["blood_loss_missing"] == 1][TARGET].mean())
        det_bl_rec  = float(test_df[test_df["blood_loss_missing"] == 0][TARGET].mean())

        c1, c2, c3 = st.columns(3)
        c1.metric("Patients with unmeasured blood loss", n_bl_miss)
        c2.metric("Deterioration rate (unmeasured)", f"{det_bl_miss:.1%}")
        c3.metric("Deterioration rate (measured)", f"{det_bl_rec:.1%}")

        with st.expander("Blood loss MNAR — clinical explanation"):
            st.markdown(
                """
Blood loss is frequently unmeasured in emergency cases where surgical urgency precludes a
formal sponge count. The `blood_loss_missing` indicator flags this MNAR pattern.

This means the **absence of a blood loss measurement is informative** — it correlates with
emergency surgery, higher severity, and higher complication risk. Models B and C use this
binary indicator directly as a feature. Model A includes it in the tabular branch.

However, no model can recover what the actual blood loss value was. If blood loss was
genuinely high (e.g., >2L) in unmeasured cases, the models will still underestimate risk
because the magnitude of the loss is unobservable.
                """
            )

    return (
        sg_a_df if len(sg_a_df) else None,
        sg_b_df if len(sg_b_df) else None,
        sg_c_df if len(sg_c_df) else None,
    )


# ── Tab 3 — Explainability ────────────────────────────────────────────────────

def _tab_explainability(st, result: dict) -> None:
    import plotly.graph_objects as go
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import io as _io

    fi_a = result["fi_a"]
    fi_b = result["fi_b"]
    fi_c = result["fi_c"]
    test_df = result["test_df"]
    prob_a  = result["y_prob_a"]
    prob_b  = result["y_prob_b"]
    prob_c  = result["y_prob_c"]
    y_test  = result["y_test"]

    st.subheader("View 3 — Explainability")

    # ── Section A: Global feature importance table ────────────────────────────
    st.markdown("#### Global feature importance — all three models")
    st.caption(
        "Model A: neural network weight magnitudes (tabular branch). "
        "Model B: LightGBM split gain. "
        "Model C: absolute logistic regression coefficients (per one-SD change after scaling)."
    )

    from models.model_b import FEATURES as ALL_FEATURES

    fi_a_n = fi_a / (fi_a.sum() + 1e-9)
    fi_b_n = fi_b / (fi_b.sum() + 1e-9)
    fi_c_n = fi_c / (fi_c.sum() + 1e-9)

    all_feats = list(set(fi_a_n.index) | set(fi_b_n.index) | set(fi_c_n.index))
    fi_merged = pd.DataFrame(index=all_feats)
    fi_merged["Model A (weight)"] = fi_a_n.reindex(all_feats).fillna(0)
    fi_merged["Model B (LightGBM)"] = fi_b_n.reindex(all_feats).fillna(0)
    fi_merged["Model C (|coef|)"] = fi_c_n.reindex(all_feats).fillna(0)
    fi_merged["Average"] = fi_merged.mean(axis=1)
    fi_merged = fi_merged.sort_values("Average", ascending=False).head(15)
    fi_merged.index = [_fn(f) for f in fi_merged.index]
    fi_merged = fi_merged.drop(columns=["Average"]).round(4)
    st.dataframe(fi_merged, use_container_width=True)

    st.markdown("---")

    # ── Section B: SHAP for Model B ───────────────────────────────────────────
    st.markdown("#### SHAP analysis — Model B (LightGBM)")

    shap_available = False
    try:
        import shap
        shap_available = True
    except ImportError:
        st.info("Install shap (`pip install shap`) to enable SHAP explainability charts.")

    if shap_available:
        if "shap_values_b" not in st.session_state:
            with st.spinner("Computing SHAP values for Model B (first visit only)..."):
                try:
                    explainer = shap.TreeExplainer(result["model_b"]._model)
                    X_test_vals = test_df[ALL_FEATURES].values
                    sv = explainer.shap_values(X_test_vals)
                    # TreeExplainer returns list[2] for binary; take class 1
                    if isinstance(sv, list):
                        sv = sv[1]
                    st.session_state["shap_values_b"] = sv
                    st.session_state["shap_explainer_b"] = explainer
                    st.session_state["shap_base_b"] = (
                        explainer.expected_value[1]
                        if isinstance(explainer.expected_value, (list, np.ndarray))
                        else explainer.expected_value
                    )
                except Exception as e:
                    st.warning(f"SHAP computation failed: {e}")
                    shap_available = False

    if shap_available and "shap_values_b" in st.session_state:
        shap_vals = st.session_state["shap_values_b"]
        feat_names = [_fn(f) for f in ALL_FEATURES]
        try:
            fig_shap, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(
                shap_vals,
                test_df[ALL_FEATURES].values,
                feature_names=feat_names,
                show=False,
                max_display=15,
            )
            buf = _io.BytesIO()
            plt.savefig(buf, format="png", bbox_inches="tight", dpi=120)
            plt.close(fig_shap)
            buf.seek(0)
            st.image(buf, caption="SHAP summary plot — Model B. Each dot is a patient. "
                     "Red = high feature value, blue = low. X-axis = impact on risk score.")
        except Exception as e:
            st.warning(f"Could not render SHAP summary plot: {e}")

    st.markdown("---")

    # ── Section C: Patient-level explainability ───────────────────────────────
    st.markdown("#### Patient-level risk explanation")

    patient_ids = test_df["patient_id"].tolist()
    sel_id = st.selectbox("Select a patient to explain", patient_ids, key="exp_patient")
    pat_mask = test_df["patient_id"] == sel_id
    idx = test_df.index[pat_mask][0]
    row = test_df.loc[idx]
    actual = int(row[TARGET])
    risk_a = float(prob_a[idx])
    risk_b = float(prob_b[idx])
    risk_c = float(prob_c[idx])

    # Risk display
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Actual outcome", "Deteriorated" if actual else "Stable")
    c2.metric("Model A risk", f"{risk_a:.1%}", help="PyKale multimodal")
    c3.metric("Model B risk", f"{risk_b:.1%}", help="LightGBM")
    c4.metric("Model C risk", f"{risk_c:.1%}", help="Logistic Regression")

    # Compute population averages (cached)
    if "pop_avgs" not in st.session_state:
        det_df = test_df[test_df[TARGET] == 1]
        sta_df = test_df[test_df[TARGET] == 0]
        st.session_state["pop_avgs"] = {
            "det": {f: float(det_df[f].mean()) for f in ALL_FEATURES if f in det_df.columns},
            "sta": {f: float(sta_df[f].mean()) for f in ALL_FEATURES if f in sta_df.columns},
            "std": {f: float(test_df[f].std()) for f in ALL_FEATURES if f in test_df.columns},
        }
    pop = st.session_state["pop_avgs"]

    # Notes and NLP status
    has_notes_val = int(row.get("has_notes", 0))
    nlp_score = float(row.get("note_risk_score_filled", 0.0))
    if has_notes_val == 0:
        st.warning(
            "No clinical notes were recorded for this patient. "
            "The NLP risk score defaults to 0.0. "
            "The model may underestimate risk due to the MNAR pattern — "
            "notes-absent patients are disproportionately high-acuity."
        )
    else:
        st.success(f"Clinical notes present. NLP risk score: {nlp_score:.3f}")

    # ── Plain-language explanation ────────────────────────────────────────────
    st.markdown("**Why was this patient flagged?** (plain-language summary)")

    # Identify top drivers using SHAP if available, otherwise top feature values vs det_avg
    plain_feats = [f for f in ["sofa_score", "icu_lactate", "hr_mean", "spo2_mean",
                                "spo2_min", "sbp_mean", "icu_creatinine", "age", "asa_class"]
                   if f in row.index]

    if shap_available and "shap_values_b" in st.session_state:
        shap_vals = st.session_state["shap_values_b"]
        pat_shap = shap_vals[list(test_df.index).index(idx)]
        shap_series = pd.Series(pat_shap, index=ALL_FEATURES)
        top_up   = shap_series.nlargest(3)
        top_down = shap_series.nsmallest(3)

        up_lines = []
        for feat, sv_val in top_up.items():
            val = row.get(feat, float("nan"))
            det_avg = pop["det"].get(feat, float("nan"))
            direction = "above" if val > det_avg else "at or below"
            up_lines.append(
                f"- **{_fn(feat)}** = {val:.2f} "
                f"(deteriorating-patient avg: {det_avg:.2f}) — pushes risk **up**"
            )
        down_lines = []
        for feat, sv_val in top_down.items():
            val = row.get(feat, float("nan"))
            sta_avg = pop["sta"].get(feat, float("nan"))
            down_lines.append(
                f"- **{_fn(feat)}** = {val:.2f} "
                f"(stable-patient avg: {sta_avg:.2f}) — pushes risk **down**"
            )

        if risk_b > THRESHOLD_B:
            st.markdown(
                f"Model B assigned a risk score of **{risk_b:.1%}** — "
                f"above the decision threshold ({THRESHOLD_B:.0%}), triggering an alert.\n\n"
                "**Top factors increasing predicted risk:**\n" + "\n".join(up_lines) + "\n\n"
                "**Top factors decreasing predicted risk:**\n" + "\n".join(down_lines)
            )
        else:
            st.markdown(
                f"Model B assigned a risk score of **{risk_b:.1%}** — "
                f"below the decision threshold ({THRESHOLD_B:.0%}), no alert triggered.\n\n"
                "**Dominant factors (pushing risk down):**\n" + "\n".join(down_lines) + "\n\n"
                "**Factors that increased risk:**\n" + "\n".join(up_lines)
            )
    else:
        # Fallback: describe patient relative to population
        comparisons = []
        for f in plain_feats:
            val = float(row.get(f, float("nan")))
            det_avg = pop["det"].get(f, float("nan"))
            std = pop["std"].get(f, 1.0) or 1.0
            if not (np.isnan(val) or np.isnan(det_avg)):
                delta = (val - det_avg) / std
                if abs(delta) > 0.5:
                    direction = "above" if delta > 0 else "below"
                    comparisons.append(
                        f"- **{_fn(f)}** = {val:.2f} ({direction} the average for deteriorating patients: {det_avg:.2f})"
                    )
        if comparisons:
            st.markdown("**Key patient characteristics vs. typical deteriorating patient:**\n" + "\n".join(comparisons[:5]))

    # ── Vital signs comparison table ──────────────────────────────────────────
    st.markdown("**Vital signs vs. population averages**")
    vital_feats = [f for f in ["sofa_score", "icu_lactate", "hr_mean", "spo2_mean",
                                "spo2_min", "sbp_mean", "icu_creatinine", "age", "asa_class"]
                   if f in test_df.columns]
    comp_rows = []
    for f in vital_feats:
        val = float(row.get(f, float("nan")))
        det_avg = pop["det"].get(f, float("nan"))
        sta_avg = pop["sta"].get(f, float("nan"))
        std = pop["std"].get(f, 1.0) or 1.0
        if not np.isnan(val):
            delta = (val - det_avg) / std if not np.isnan(det_avg) else 0
            flag = ""
            if delta > 0.5:
                flag = "HIGH"
            elif delta < -0.5:
                flag = "LOW"
            comp_rows.append({
                "Feature": _fn(f),
                "This patient": round(val, 2),
                "Deteriorating patients (avg)": round(det_avg, 2) if not np.isnan(det_avg) else "n/a",
                "Stable patients (avg)": round(sta_avg, 2) if not np.isnan(sta_avg) else "n/a",
                "Signal": flag,
            })
    if comp_rows:
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # ── Technical section ─────────────────────────────────────────────────────
    with st.expander("Technical details — raw feature values and SHAP breakdown"):
        if shap_available and "shap_values_b" in st.session_state:
            try:
                base_val = st.session_state.get("shap_base_b", 0)
                expl = shap.Explanation(
                    values=np.array(shap_vals[list(test_df.index).index(idx)]),
                    base_values=float(base_val),
                    data=test_df[ALL_FEATURES].iloc[list(test_df.index).index(idx)].values,
                    feature_names=[_fn(f) for f in ALL_FEATURES],
                )
                fig_wf, ax_wf = plt.subplots(figsize=(10, 6))
                shap.waterfall_plot(expl, show=False, max_display=15)
                buf2 = _io.BytesIO()
                plt.savefig(buf2, format="png", bbox_inches="tight", dpi=120)
                plt.close(fig_wf)
                buf2.seek(0)
                st.image(buf2, caption="SHAP waterfall — Model B. Red arrows increase risk, blue arrows decrease it.")
            except Exception as e:
                st.caption(f"Waterfall plot unavailable: {e}")

        raw_feats = [f for f in ALL_FEATURES if f in row.index]
        raw_vals = {_fn(f): round(float(row[f]), 4) for f in raw_feats}
        st.dataframe(pd.DataFrame(raw_vals.items(), columns=["Feature", "Value"]),
                     use_container_width=True, hide_index=True)


# ── Tab 4 — Failure Mode Catalogue ───────────────────────────────────────────

def _tab_failure(st, result: dict) -> None:
    test_df = result["test_df"]
    y_test  = result["y_test"]
    prob_a  = result["y_prob_a"]
    prob_b  = result["y_prob_b"]
    prob_c  = result["y_prob_c"]

    st.subheader("View 4 — Failure Mode Catalogue")

    thresh = st.slider("Decision threshold", 0.10, 0.80, THRESHOLD_B, 0.05, key="fail_thresh")
    fm_a = profile_failure_modes(test_df, y_test, prob_a, threshold=thresh)
    fm_b = profile_failure_modes(test_df, y_test, prob_b, threshold=thresh)
    fm_c = profile_failure_modes(test_df, y_test, prob_c, threshold=thresh)

    # ── Section A: summary rates ──────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    for col, label, fm in [(c1, "Model A (PyKale)", fm_a), (c2, "Model B (LightGBM)", fm_b), (c3, "Model C (LR)", fm_c)]:
        col.markdown(f"**{label}**")
        col.metric("Miss rate (FN)", f"{fm['fn_rate']:.1%}")
        col.metric("False alarm rate (FP)", f"{fm['fp_rate']:.1%}")

    st.markdown("---")

    # ── Section B: FN profiles side-by-side ──────────────────────────────────
    st.markdown("#### Missed patient profiles (False Negatives)")

    def _profile_section(fn_df, model_label):
        if not len(fn_df):
            st.caption(f"No false negatives at threshold {thresh}")
            return
        for col, label in [
            ("surgery_type", "Surgery type"),
            ("asa_class", "ASA class (1=healthy, 5=moribund)"),
            ("has_notes", "Clinical notes"),
            ("blood_loss_missing", "Blood loss unmeasured"),
        ]:
            if col not in fn_df.columns:
                continue
            vc = fn_df[col].value_counts().reset_index()
            vc.columns = ["Value", "Count"]
            vc["Value"] = vc["Value"].apply(lambda v: _apply_subgroup_label(col, v))
            st.caption(f"{label}:")
            st.dataframe(vc, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Model A — missed cases**")
        _profile_section(fm_a["fn_df"], "A")
    with c2:
        st.markdown("**Model B — missed cases**")
        _profile_section(fm_b["fn_df"], "B")
    with c3:
        st.markdown("**Model C — missed cases**")
        _profile_section(fm_c["fn_df"], "C")

    st.markdown("---")

    # ── Section C: Pattern analysis ───────────────────────────────────────────
    st.markdown("#### Miss pattern analysis — Model B")
    fn_df_b = fm_b["fn_df"].copy()
    if len(fn_df_b):
        pct_no_notes = float((fn_df_b["has_notes"] == 0).mean()) if "has_notes" in fn_df_b.columns else 0.0
        pct_high_asa = float((fn_df_b["asa_class"] >= 3).mean()) if "asa_class" in fn_df_b.columns else 0.0
        pct_bl_miss  = float((fn_df_b["blood_loss_missing"] == 1).mean()) if "blood_loss_missing" in fn_df_b.columns else 0.0

        st.markdown(
            f"- **{pct_no_notes:.0%}** of Model B's missed patients had no clinical notes.\n"
            f"- **{pct_high_asa:.0%}** had ASA class 3 or higher (severe or life-threatening disease).\n"
            f"- **{pct_bl_miss:.0%}** had unmeasured blood loss (MNAR indicator).\n\n"
            "The most common missed-patient profile is: **cardiac or vascular surgery, "
            "ASA class >= 3, no clinical notes, blood loss unmeasured.** "
            "These patients are simultaneously the highest-risk and hardest for "
            "note-dependent models to score correctly."
        )

    st.markdown("---")

    # ── Section D: Worst 10 missed — Model B ─────────────────────────────────
    st.markdown("#### Worst 10 missed cases — Model B")
    fn_df_b = fm_b["fn_df"].copy()
    if len(fn_df_b):
        fn_indices = fn_df_b.index.tolist()
        fn_df_b["_risk_b"] = prob_b[fn_indices]
        fn_sorted = fn_df_b.sort_values("_risk_b", ascending=True).head(10)

        def _why_missed(r):
            if r.get("has_notes", 1) == 0 and r.get("asa_class", 0) >= 3:
                return "High-acuity, no notes — NLP signal absent"
            if r.get("blood_loss_missing", 0) == 1:
                return "Blood loss unmeasured — key severity indicator missing"
            if r.get("sofa_score", 10) < 4:
                return "Low SOFA despite deterioration — atypical presentation"
            return "Multi-factor risk not captured by available features"

        show_cols = [c for c in ["patient_id", "age", "surgery_type", "asa_class",
                                  "sofa_score", "icu_lactate", "has_notes", "blood_loss_missing"] if c in fn_sorted.columns]
        display_df = fn_sorted[show_cols].copy()
        if "asa_class" in display_df.columns:
            display_df["asa_class"] = display_df["asa_class"].apply(lambda v: _apply_subgroup_label("asa_class", v))
        if "has_notes" in display_df.columns:
            display_df["has_notes"] = display_df["has_notes"].apply(lambda v: _apply_subgroup_label("has_notes", v))
        display_df["Model B Risk"] = fn_sorted["_risk_b"].round(3).values
        display_df["Why likely missed"] = [_why_missed(r) for _, r in fn_sorted.iterrows()]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Section E: Intersectional blind spot ──────────────────────────────────
    st.markdown("#### Intersectional blind spot — cardiac + emergency + no notes")
    if "surgery_type" in test_df.columns and "has_notes" in test_df.columns:
        blind_mask = (
            (test_df["surgery_type"].str.lower().str.contains("cardiac", na=False)) &
            (test_df.get("admission_urgency", pd.Series("", index=test_df.index)).str.lower().str.contains("emerg", na=False)) &
            (test_df["has_notes"] == 0)
        )
        blind = test_df[blind_mask]
        if len(blind):
            actual_rate = blind[TARGET].mean()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Patients in this group", len(blind))
            c2.metric("Actual deterioration rate", f"{actual_rate:.1%}")
            for col, label, prob, thr in [
                (c3, "Model B flags", prob_b, thresh),
                (c4, "Model C flags", prob_c, thresh),
            ]:
                pred_rate = (prob[blind.index] >= thr).mean()
                col.metric(f"{label}", f"{pred_rate:.1%}")

            miss_per_100 = round((1 - (prob_b[blind.index] >= thresh).mean()) * actual_rate * 100)
            st.error(
                f"For every 100 cardiac emergency patients without clinical notes, "
                f"Model B misses approximately **{miss_per_100} deteriorating patients**. "
                f"This group must be explicitly flagged in the deployment safety plan."
            )
        else:
            st.info("No cardiac + emergency + notes-absent patients found in test set at this filter.")
    else:
        st.caption("surgery_type or has_notes column not available for intersectional analysis.")


# ── Tab 5 — Clinical Deployment ───────────────────────────────────────────────

def _tab_deployment(st, result: dict, sg_a_df, sg_b_df, sg_c_df) -> None:
    st.subheader("View 5 — Clinical Deployment Assessment")

    ma, mb, mc = result["ma"], result["mb"], result["mc"]
    y_test = result["y_test"]
    prevalence = float(y_test.mean())

    # ── Section A: Ward simulation ────────────────────────────────────────────
    st.markdown("#### Ward simulation — per 100 ICU step-down patients")
    sim_a = clinical_translation(ma, prevalence)
    sim_b = clinical_translation(mb, prevalence)
    sim_c = clinical_translation(mc, prevalence)

    c1, c2, c3 = st.columns(3)
    for col, label, sim in [(c1, "Model A (PyKale)", sim_a), (c2, "Model B (LightGBM)", sim_b), (c3, "Model C (LR)", sim_c)]:
        col.markdown(f"**{label}**")
        col.info(sim["q1"])
        col.info(sim["q2"])
        col.info(sim["q3"])
        col.info(sim["q4"])

    st.markdown("---")

    # ── Section B: AI Readiness Rubric ────────────────────────────────────────
    st.markdown("#### Challenge 1 — AI Readiness Scoring Rubric")

    rubric_a = _rubric_score(ma, sg_a_df)
    rubric_b = _rubric_score(mb, sg_b_df)
    rubric_c = _rubric_score(mc, sg_c_df)

    # Overall verdicts side-by-side
    vc1, vc2, vc3 = st.columns(3)
    for col, label, rb in [(vc1, "Model A", rubric_a), (vc2, "Model B", rubric_b), (vc3, "Model C", rubric_c)]:
        overall = rb["overall"]
        colour  = _verdict_colour(overall)
        col.markdown(
            f"**{label}**<br>"
            f'<span style="background:{colour};color:white;padding:4px 12px;'
            f'border-radius:6px;font-size:1.1em">{overall}</span>',
            unsafe_allow_html=True,
        )

    sel_model = st.radio("Show detailed rubric for:", ["Model A (PyKale)", "Model B (LightGBM)", "Model C (LR)"], horizontal=True)
    rubric = rubric_a if "A" in sel_model else (rubric_b if "B" in sel_model else rubric_c)

    for crit_key, crit in rubric["criteria"].items():
        col_a, col_b, col_c = st.columns([3, 1, 3])
        grade  = crit["grade"]
        colour = _verdict_colour(grade)
        col_a.markdown(f"**{crit['label']}**")
        val_str = f"{crit['value']:.4f}" if crit["value"] is not None else "n/a"
        col_b.markdown(f'<span style="color:{colour};font-weight:bold">{val_str}</span>', unsafe_allow_html=True)
        col_c.markdown(
            f'<span style="background:{colour};color:white;padding:2px 8px;'
            f'border-radius:4px;font-size:0.85em">{grade}</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Section C: Decision recommendation table ──────────────────────────────
    st.markdown("#### Model selection guidance")
    rec_df = pd.DataFrame([
        {"Criterion": "Best AUROC (discrimination)", "Model A": "", "Model B": "Yes", "Model C": ""},
        {"Criterion": "Best for note-present patients", "Model A": "Yes", "Model B": "", "Model C": ""},
        {"Criterion": "Most interpretable (auditable)", "Model A": "", "Model B": "", "Model C": "Yes"},
        {"Criterion": "Recommended threshold", "Model A": f"{THRESHOLD_A}", "Model B": f"{THRESHOLD_B}", "Model C": f"{THRESHOLD_C}"},
        {"Criterion": "Rubric verdict", "Model A": rubric_a["overall"], "Model B": rubric_b["overall"], "Model C": rubric_c["overall"]},
    ])
    st.dataframe(rec_df.set_index("Criterion"), use_container_width=True)

    st.markdown("---")

    # ── Section D: Plain-language summary ─────────────────────────────────────
    st.markdown("#### Summary for clinical staff")
    st.markdown(
        f"""
Three models were evaluated to predict ICU deterioration within 24 hours.

**What the models do:** Each model analyses a patient's vital signs, blood test
results, surgical history, and clinical notes to estimate the probability of
deterioration requiring urgent intervention.

**Key findings:**
- **Model B (LightGBM)** achieved the highest discrimination (AUROC {mb['auroc']:.2f}),
  correctly ranking {int(mb['auroc']*100)} in 100 deteriorating-vs-stable patient pairs.
- **Model C (Logistic Regression)** is the most interpretable: its risk scores arise
  from a weighted sum of clinical measurements, auditable by any clinician.
- **Model A (PyKale multimodal)** uses clinical notes text in addition to tabular data,
  but underperforms on patients who have no notes recorded ({result['test_df']['has_notes'].eq(0).mean():.0%} of the test set).

**Important limitations:**
- All models were evaluated on a single {len(y_test)}-patient test set from one centre.
- Performance has not been validated prospectively or at external sites.
- The MNAR pattern (missing notes correlate with high acuity) represents a systematic
  blind spot that must be addressed before deployment.

**Recommended next steps:**
1. External validation at a second site before clinical use.
2. Prospective audit of model alerts vs clinician judgment.
3. Mandatory human override for all model predictions.
4. Dedicated review protocol for notes-absent high-ASA patients.
        """
    )

    # ── Section E: Deployment Q&A ─────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Deployment Q&A — fill for safety report")
    with st.expander("Expand to fill deployment questions", expanded=False):
        ref_safety = _load_ref("model_safety_report.json")
        sel_key    = "model_a" if "A" in sel_model else ("model_b" if "B" in sel_model else "model_c")
        m_entry    = next((x for x in ref_safety.get("models", []) if x["name"] == sel_key), {})
        dq         = m_entry.get("deployment_questions", {})

        # Auto-populate defaults from computed evidence
        active_sim = sim_a if sel_key == "model_a" else (sim_b if sel_key == "model_b" else sim_c)
        active_m   = ma    if sel_key == "model_a" else (mb    if sel_key == "model_b" else mc)
        miss_pct   = round((1 - active_m["sensitivity"]) * 100)
        default_q1 = dq.get("q1_miss_rate") or (
            f"At threshold {active_m['threshold']}, the model misses {miss_pct}% of deteriorating patients "
            f"({active_m['fn']} false negatives in {active_m['n_positive']} positive cases)."
        )
        spec = round(active_m["tn"] / (active_m["tn"] + active_m["fp"] + 1e-9), 3)
        ppv  = round(active_m["tp"] / (active_m["tp"] + active_m["fp"] + 1e-9), 3)
        default_q2 = dq.get("q2_alert_precision") or (
            f"Alert precision (PPV) = {ppv:.1%}. FP rate = {1-spec:.1%}. "
            f"{active_m['fp']} false alarms among {active_m['n_total'] - active_m['n_positive']} low-risk patients."
        )
        npv = round(active_m["tn"] / (active_m["tn"] + active_m["fn"] + 1e-9), 3)
        default_q3 = dq.get("q3_clearance_safety") or f"Negative predictive value (NPV) = {npv:.1%}."
        default_q4 = dq.get("q4_discrimination") or f"AUROC = {active_m['auroc']}. AUPRC = {active_m['auprc']}."
        default_q5 = dq.get("q5_calibration") or f"Brier score = {active_m['brier_score']}."

        q1 = st.text_area("Q1 — Miss rate and clinical impact", value=default_q1, height=80)
        q2 = st.text_area("Q2 — Alert precision / false alarm rate", value=default_q2, height=80)
        q3 = st.text_area("Q3 — Clearance safety (NPV)", value=default_q3, height=80)
        q4 = st.text_area("Q4 — Discrimination quality", value=default_q4, height=80)
        q5 = st.text_area("Q5 — Calibration assessment", value=default_q5, height=80)

        if st.button("Save deployment answers", key="save_dq"):
            models_list = ref_safety.setdefault("models", [])
            entry = next((x for x in models_list if x["name"] == sel_key), None)
            if entry is None:
                entry = {"name": sel_key}
                models_list.append(entry)
            entry.setdefault("deployment_questions", {}).update({
                "q1_miss_rate": q1, "q2_alert_precision": q2,
                "q3_clearance_safety": q3, "q4_discrimination": q4,
                "q5_calibration": q5,
            })
            _save_ref("model_safety_report.json", ref_safety)
            st.success("Saved.")


# ── Tab 6 — Submission ────────────────────────────────────────────────────────

def _submission_form(st, result: dict, rubric_a: dict | None, rubric_b: dict | None, rubric_c: dict | None) -> None:
    st.subheader("Submission Files")
    st.caption("Fills `reference/omaib_pathway.json` and `reference/model_safety_report.json`.")

    ref_pathway = _load_ref("omaib_pathway.json")
    ref_safety  = _load_ref("model_safety_report.json")

    with st.expander("What goes into each JSON field?", expanded=False):
        st.markdown(
            """
| Field | Description |
|-------|-------------|
| `verdict` | APPROVE / CONDITIONAL / NOT APPROVED — from the rubric |
| `conditions` | Prerequisites that must be met before deployment |
| `narrative` | Clinical context, intended use, and key limitations |
| `metrics.auroc` | Area Under the ROC Curve (0–1, higher is better) |
| `metrics.brier_score` | Calibration error (lower is better, 0 = perfect) |
| `metrics.sensitivity` | True positive rate at the deployment threshold |
| `option_specific` | Rubric criteria scores for Challenge 1 |
            """
        )

    with st.form("submission"):
        st.markdown("#### Team")
        f_name    = st.text_input("Team name",    value=ref_pathway.get("team", {}).get("name", ""))
        f_members = st.text_input("Team members", value=ref_pathway.get("team", {}).get("members", ""))

        for model_key, model_label, m, rubric in [
            ("model_a", "Model A — PyKale Multimodal", result["ma"], rubric_a),
            ("model_b", "Model B — LightGBM",          result["mb"], rubric_b),
            ("model_c", "Model C — Logistic Regression", result["mc"], rubric_c),
        ]:
            st.markdown(f"#### {model_label}")
            mp = next((x for x in ref_pathway.get("models", []) if x.get("name", "").startswith(model_key)), {})
            auto_verdict = rubric["overall"] if rubric else "CONDITIONAL"
            va = mp.get("verdict", auto_verdict)
            vidx = _VERDICTS.index(va) if va in _VERDICTS else 0
            verd = st.selectbox(f"{model_label} verdict", _VERDICTS, index=vidx, key=f"verd_{model_key}")
            cond = st.text_area(f"Conditions ({model_label})", value=mp.get("conditions", ""), height=80, key=f"cond_{model_key}")
            narr = st.text_area(f"Narrative ({model_label})", value=mp.get("narrative", ""), height=100, key=f"narr_{model_key}")

        f_notes = st.text_area("Overall notes", value=ref_pathway.get("overall_notes", ""), height=80)
        saved   = st.form_submit_button("Save to reference files", type="primary")

    if saved:
        today = str(date.today())

        def _metrics(m):
            return {k: m.get(k) for k in ["auroc", "auprc", "brier_score", "sensitivity", "threshold", "n_total", "n_positive"]}

        rubric_map = {"model_a": rubric_a, "model_b": rubric_b, "model_c": rubric_c}

        # Build lists from form state
        model_entries = []
        for model_key, m in [("model_a", result["ma"]), ("model_b", result["mb"]), ("model_c", result["mc"])]:
            import streamlit as _st
            verd = _st.session_state.get(f"verd_{model_key}", "CONDITIONAL")
            cond = _st.session_state.get(f"cond_{model_key}", "")
            narr = _st.session_state.get(f"narr_{model_key}", "")
            model_entries.append((model_key, verd, cond, narr, _metrics(m)))

        # omaib_pathway.json
        ref_pathway["team"]          = {"name": f_name, "members": f_members}
        ref_pathway["submitted"]     = today
        ref_pathway["overall_notes"] = f_notes
        models_pw = ref_pathway.setdefault("models", [])
        for m_name, verd, cond, narr, mets in model_entries:
            entry = next((x for x in models_pw if x.get("name") == m_name), None)
            if entry is None:
                entry = {"name": m_name}
                models_pw.append(entry)
            entry.update({"verdict": verd, "conditions": cond, "narrative": narr, "metrics": mets})
        _save_ref("omaib_pathway.json", ref_pathway)

        # model_safety_report.json
        ref_safety["team"]            = {"name": f_name, "members": f_members}
        ref_safety["evaluation_date"] = today
        ref_safety["overall_notes"]   = f_notes
        models_sr = ref_safety.setdefault("models", [])
        for m_name, verd, cond, narr, mets in model_entries:
            entry = next((x for x in models_sr if x.get("name") == m_name), None)
            if entry is None:
                entry = {"name": m_name}
                models_sr.append(entry)
            entry.update({"verdict": verd, "conditions": cond, "narrative": narr, "metrics": mets})
            rb = rubric_map.get(m_name)
            if rb:
                entry["option_specific"] = {
                    "type": "scoring_rubric",
                    "title": "AI Readiness Scoring Rubric",
                    "content": json.dumps({
                        k: {"grade": v["grade"], "value": v["value"]}
                        for k, v in rb["criteria"].items()
                    }),
                }
        _save_ref("model_safety_report.json", ref_safety)
        st.success("Saved — reference/omaib_pathway.json and reference/model_safety_report.json updated.")


# ── Streamlit main ────────────────────────────────────────────────────────────

def run_streamlit() -> None:
    import streamlit as st

    st.set_page_config(page_title="ICU Deterioration — Evidence Dashboard", layout="wide")
    st.title("ICU Deterioration Prediction — Evidence Dashboard")
    st.caption("UKOMAIN26 Hackathon  Clinical Strand  Challenge 1: AI Readiness Decision Support")

    if not _ensure_models() or not (PROC_DIR / "test.csv").exists():
        st.warning("Models not trained yet.")
        if st.button("Train models now (~2 min for Model A)"):
            import subprocess
            with st.spinner("Training... this takes ~2 minutes for Model A."):
                subprocess.run(
                    ["python", str(ROOT / "src" / "train.py"), "--model", "all"],
                    cwd=str(ROOT), check=True,
                )
            st.rerun()
        st.stop()

    if "result" not in st.session_state:
        with st.spinner("Loading models and evaluating on test set..."):
            st.session_state.result = _run_pipeline()

    result = st.session_state.result

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "Model Performance",
        "Subgroup Equity",
        "Explainability",
        "Failure Modes",
        "Clinical Deployment",
        "Submission",
    ])

    sg_a_df = sg_b_df = sg_c_df = None

    with t1:
        _tab_performance(st, result)
    with t2:
        sg_a_df, sg_b_df, sg_c_df = _tab_equity(st, result)
    with t3:
        _tab_explainability(st, result)
    with t4:
        _tab_failure(st, result)

    rubric_a = _rubric_score(result["ma"], sg_a_df)
    rubric_b = _rubric_score(result["mb"], sg_b_df)
    rubric_c = _rubric_score(result["mc"], sg_c_df)

    with t5:
        _tab_deployment(st, result, sg_a_df, sg_b_df, sg_c_df)
    with t6:
        _submission_form(st, result, rubric_a, rubric_b, rubric_c)


# ── entrypoint ────────────────────────────────────────────────────────────────

def _is_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return any(k.startswith("STREAMLIT_") for k in os.environ)


if __name__ == "__main__":
    if _is_streamlit():
        run_streamlit()
    else:
        run()
