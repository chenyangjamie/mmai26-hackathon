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

# ── View 0: Live ICU Early Warning Monitor (presentation layer over Model B) ──

_MONITOR_CSS = """
<style>
.mon-head{ display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:.4rem; margin:.2rem 0 .9rem; }
.mon-title{ font-family:'Sora',sans-serif; font-weight:700; font-size:1.12rem; letter-spacing:.10em; color:#F4F8FC; }
.mon-sub{ font-family:'Inter',sans-serif; font-size:.82rem; color:var(--ink-soft); }
.mon-clock{ font-family:'IBM Plex Mono',monospace; font-size:.74rem; letter-spacing:.10em; color:var(--ink-soft); }

.mon-kpis{ display:grid; grid-template-columns:repeat(5,1fr); gap:.7rem; margin-bottom:1.1rem; }
.mon-kpi{
  position:relative; border-radius:14px; padding:.9rem 1.05rem .85rem; text-align:left; overflow:hidden;
  border:1px solid transparent;
  background:
    linear-gradient(180deg, color-mix(in srgb, var(--mc,#8694A7) 7%, rgba(13,20,34,.85)) 0%, rgba(10,16,28,.9) 55%) padding-box,
    linear-gradient(180deg, color-mix(in srgb, var(--mc,#8694A7) 55%, transparent) 0%, rgba(148,163,184,.12) 45%, rgba(148,163,184,.08) 100%) border-box;
  box-shadow:0 1px 0 rgba(255,255,255,.04) inset, 0 12px 30px -18px rgba(2,6,16,.85);
  transition:transform .18s ease, box-shadow .18s ease;
}
.mon-kpi:hover{ transform:translateY(-2px); box-shadow:0 16px 38px -18px rgba(2,6,16,.95), 0 0 26px -14px var(--mg, transparent); }
.mon-kpi__v{ font-family:'Sora',sans-serif; font-weight:700; font-size:1.55rem; color:#F4F8FC; line-height:1.05; font-variant-numeric:tabular-nums; }
.mon-kpi__l{
  font-family:'Inter',sans-serif; font-weight:600; font-size:.68rem; letter-spacing:.05em;
  color:color-mix(in srgb, var(--mc,#8694A7) 80%, #FFFFFF 20%); margin-top:.22rem;
}
.mon-kpi__bar{ margin-top:.55rem; height:3px; border-radius:3px; background:rgba(148,163,184,.14); overflow:hidden; }
.mon-kpi__bar span{ display:block; height:100%; width:var(--mw,100%); border-radius:3px; background:linear-gradient(90deg, var(--mc,#8694A7), color-mix(in srgb, var(--mc,#8694A7) 55%, transparent)); }

.mon-card{
  position:relative; border-radius:14px; padding:.85rem 1.1rem .8rem 1.25rem; margin-bottom:.65rem; overflow:hidden;
  border:1px solid transparent;
  background:linear-gradient(rgba(15,22,38,.85), rgba(11,17,30,.9)) padding-box,
             linear-gradient(160deg, var(--ck,#3D4A5C40) 0%, rgba(148,163,184,.10) 55%, rgba(148,163,184,.06) 100%) border-box;
  box-shadow:0 1px 0 rgba(255,255,255,.03) inset, 0 10px 26px -16px rgba(2,6,16,.85);
}
.mon-card::before{ content:""; position:absolute; left:0; top:10%; bottom:10%; width:3px; border-radius:3px; background:var(--cb,#3D4A5C); opacity:.85; }
.mon-card__row{ display:flex; align-items:baseline; gap:.7rem; flex-wrap:wrap; }
.mon-badge{
  font-family:'Inter',sans-serif; font-weight:600; font-size:.66rem; letter-spacing:.05em;
  padding:.16rem .52rem; border-radius:6px;
  color:var(--cb,#8694A7); border:1px solid var(--cb,#8694A7); background:transparent; opacity:.9;
}
.mon-id{ font-family:'Sora',sans-serif; font-weight:700; font-size:1.02rem; color:#F4F8FC; }
.mon-meta{ font-family:'Inter',sans-serif; font-size:.80rem; color:var(--ink-soft); }
.mon-risk{ margin-left:auto; text-align:right; }
.mon-risk__v{ font-family:'Sora',sans-serif; font-weight:700; font-size:1.32rem; color:#F4F8FC; line-height:1; font-variant-numeric:tabular-nums; }
.mon-risk__l{ font-family:'Inter',sans-serif; font-size:.62rem; letter-spacing:.08em; color:var(--ink-soft); }
.mon-line{ font-family:'Inter',sans-serif; font-size:.82rem; color:var(--ink-2); margin-top:.35rem; }
.mon-flag{ font-family:'Inter',sans-serif; font-size:.78rem; color:#C9A36A; margin-top:.22rem; }
.mon-flag--red{ color:#D98C86; }
.mon-empty{ font-family:'Inter',sans-serif; font-size:.82rem; color:var(--ink-soft); text-align:center; padding:2.2rem 0; }
.mon-panel-title{ font-family:'Sora',sans-serif; font-weight:600; font-size:.80rem; letter-spacing:.06em; text-transform:uppercase; color:var(--ink-soft); margin:.3rem 0 .6rem; }
</style>
"""

_TIERS = [
    ("CRITICAL", 0.85, "#F2716A", "rgba(242,113,106,.45)"),
    ("HIGH",     0.65, "#FFB36B", "rgba(255,179,107,.40)"),
    ("MEDIUM",   0.45, "#EAD06B", "rgba(234,208,107,.35)"),
    ("LOW",      0.00, "#4ADE80", "rgba(74,222,128,.35)"),
]


def _mon_tier(p: float) -> tuple[str, str, str]:
    for name, thr, col, glow in _TIERS:
        if p >= thr:
            return name, col, glow
    return "LOW", "#4ADE80", "rgba(74,222,128,.35)"


def _mon_flags(row) -> list[tuple[str, bool]]:
    """(flag text, is_red). Derived from existing dataset fields only."""
    flags = []
    if int(row.get("has_notes", 1)) == 0:
        flags.append(("⚠ No clinical notes recorded · MNAR risk elevation", True))
    if int(row.get("blood_loss_missing", 0)) == 1:
        flags.append(("⚠ Blood loss unmeasured", False))
    lac = row.get("icu_lactate")
    if pd.notna(lac) and float(lac) >= 2.0:
        flags.append((f"⚠ Lactate {float(lac):.1f} elevated", True))
    bil = row.get("icu_bilirubin")
    if pd.notna(bil) and float(bil) >= 1.9:
        flags.append((f"⚠ Bilirubin {float(bil):.1f} elevated", False))
    sofa = row.get("sofa_score")
    if pd.notna(sofa) and float(sofa) >= 8:
        flags.append((f"⚠ SOFA {int(sofa)} · high organ failure burden", True))
    return flags


def _mon_board_df(result: dict):
    df = result["test_df"].copy()
    df["risk"] = result["y_prob_b"]
    df = df.sort_values("risk", ascending=False).reset_index(drop=True)
    df["tier"] = df["risk"].apply(lambda p: _mon_tier(float(p))[0])
    return df


def _mon_patient_summary(row) -> str:
    tier, _, _ = _mon_tier(float(row["risk"]))
    flags = _mon_flags(row)
    flag_txt = "; ".join(f[0].lstrip("⚠ ") for f in flags) if flags else "no active data-quality flags"
    return (
        f"**{row['patient_id']}** — age {int(row['age'])}, {row['surgery_type']} surgery, "
        f"{row.get('admission_urgency','?')} admission. Model B risk **{float(row['risk'])*100:.0f}%** ({tier}). "
        f"SOFA {int(row['sofa_score']) if pd.notna(row['sofa_score']) else '?'}; "
        f"lactate {float(row['icu_lactate']):.1f}" + (f"; bilirubin {float(row['icu_bilirubin']):.1f}" if pd.notna(row.get('icu_bilirubin')) else "") + ". "
        f"Flags: {flag_txt}. Clinician review required before acting."
    )


def _mon_assistant_reply(query: str, board) -> str:
    """Rule-based clinical assistant. No external LLM; honest fallback logic."""
    q = (query or "").strip().lower()
    if not q:
        return "Ask e.g. *Who needs attention?* or *Summarise P1940*."
    import re as _re
    pid = _re.search(r"p\s?(\d{1,5})", q)
    if pid:
        pid_str_candidates = {f"P{pid.group(1)}", f"P{int(pid.group(1)):04d}"}
        hit = board[board["patient_id"].astype(str).isin(pid_str_candidates)]
        if len(hit):
            return _mon_patient_summary(hit.iloc[0])
        return f"No patient matching {' / '.join(sorted(pid_str_candidates))} on the current board."
    if any(k in q for k in ["attention", "worst", "critical", "priorit", "first", "top"]):
        top = board.head(5)
        lines = [f"Top {len(top)} by Model B risk:"]
        for _, r in top.iterrows():
            fl = _mon_flags(r)
            lines.append(f"- **{r['patient_id']}** {float(r['risk'])*100:.0f}% ({r['surgery_type']}, age {int(r['age'])})"
                         + (f" — {fl[0][0].lstrip('⚠ ')}" if fl else ""))
        return "\n".join(lines)
    if any(k in q for k in ["briefing", "summary", "overview", "morning"]):
        return _mon_briefing(board)
    if "mnar" in q or "notes" in q:
        n = int((board["has_notes"] == 0).sum())
        crit = int(((board["has_notes"] == 0) & (board["tier"] == "CRITICAL")).sum())
        return (f"{n} of {len(board)} patients have **no clinical notes** (MNAR). "
                f"{crit} of them are currently CRITICAL — the model may *underestimate* these patients; prioritise manual review.")
    return ("Rule-based assistant. Try: *Who needs attention?* · *Summarise P1940* · "
            "*Morning briefing* · *How many MNAR patients?*")


def _mon_briefing(board) -> str:
    counts = board["tier"].value_counts()
    crit = board[board["tier"] == "CRITICAL"]
    no_notes_crit = int((crit["has_notes"] == 0).sum())
    lines = [
        f"**Morning briefing** — {len(board)} patients on the board: "
        f"{int(counts.get('CRITICAL',0))} critical, {int(counts.get('HIGH',0))} high, "
        f"{int(counts.get('MEDIUM',0))} medium, {int(counts.get('LOW',0))} low.",
        f"{no_notes_crit} critical patients have **no clinical notes** (MNAR) — model risk may be understated for them.",
        "Immediate attention:",
    ]
    for _, r in crit.head(3).iterrows():
        fl = _mon_flags(r)
        lines.append(f"- **{r['patient_id']}** {float(r['risk'])*100:.0f}% — {r['surgery_type']}, age {int(r['age'])}"
                     + (f"; {fl[0][0].lstrip('⚠ ')}" if fl else ""))
    lines.append("All outputs are decision support only — clinician review required before acting.")
    return "\n".join(lines)


def _tab_monitor(st, result: dict) -> None:
    from datetime import datetime

    st.markdown(_MONITOR_CSS, unsafe_allow_html=True)
    board = _mon_board_df(result)

    now = datetime.now().strftime("%H:%M · %d %b %Y")
    st.markdown(
        f"""<div class="mon-head">
              <div><span class="mon-title">ICU EARLY WARNING MONITOR</span><br>
              <span class="mon-sub">Model B (LightGBM) predictions · Clinician review required before acting</span></div>
              <div class="mon-clock">{now}</div>
            </div>""",
        unsafe_allow_html=True,
    )

    counts = board["tier"].value_counts()
    kpis = [
        ("TOTAL PATIENTS", len(board), "#7FB4E8", "rgba(127,180,232,.35)"),
        ("CRITICAL", int(counts.get("CRITICAL", 0)), "#F2716A", "rgba(242,113,106,.5)"),
        ("HIGH", int(counts.get("HIGH", 0)), "#FFB36B", "rgba(255,179,107,.45)"),
        ("MEDIUM", int(counts.get("MEDIUM", 0)), "#EAD06B", "rgba(234,208,107,.4)"),
        ("LOW", int(counts.get("LOW", 0)), "#4ADE80", "rgba(74,222,128,.4)"),
    ]
    total = max(1, len(board))
    cells = "".join(
        f'<div class="mon-kpi" style="--mc:{c};--mg:{g};--mw:{(v/total*100) if l != "TOTAL PATIENTS" else 100:.1f}%">'
        f'<div class="mon-kpi__v">{v}</div><div class="mon-kpi__l">{l.title()}</div>'
        f'<div class="mon-kpi__bar"><span></span></div></div>'
        for l, v, c, g in kpis
    )
    st.markdown(f'<div class="mon-kpis">{cells}</div>', unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown('<div class="mon-panel-title">Patient priority board</div>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns([1.2, 1.6, 0.9])
        with f1:
            tier_pick = st.selectbox("Risk level", ["All", "CRITICAL", "HIGH", "MEDIUM", "LOW"], key="mon_tier")
        with f2:
            pid_q = st.text_input("Search patient ID", placeholder="e.g. P1940", key="mon_pid")
        view = board
        if tier_pick != "All":
            view = view[view["tier"] == tier_pick]
        if pid_q.strip():
            view = view[view["patient_id"].astype(str).str.contains(pid_q.strip(), case=False)]
        per_page = 20
        n_pages = max(1, (len(view) + per_page - 1) // per_page)
        with f3:
            page = st.number_input("Page", min_value=1, max_value=n_pages, value=1, key="mon_page")
        st.caption(f"Showing {min(per_page,(len(view)-(page-1)*per_page)) if len(view) else 0} of {len(view)} patients · Page {page} / {n_pages}")

        chunk = view.iloc[(page - 1) * per_page : page * per_page]
        if not len(chunk):
            st.markdown('<div class="mon-empty">No patients match the current filters.</div>', unsafe_allow_html=True)
        for _, r in chunk.iterrows():
            tier, col, glow = _mon_tier(float(r["risk"]))
            flags = _mon_flags(r)
            flag_html = "".join(
                f'<div class="mon-flag{" mon-flag--red" if red else ""}">{txt}</div>' for txt, red in flags[:3]
            )
            reasons = []
            if int(r.get("has_notes", 1)) == 0:
                reasons.append("No clinical notes recorded (elevated MNAR risk)")
            if int(r.get("blood_loss_missing", 0)) == 1:
                reasons.append("Blood loss unmeasured (emergency indicator)")
            if not reasons and pd.notna(r.get("icu_lactate")) and float(r["icu_lactate"]) >= 2.0:
                reasons.append(f"icu_lactate {float(r['icu_lactate']):.1f} (elevated)")
            reason_line = " · ".join(reasons[:2])
            st.markdown(
                f"""<div class="mon-card" style="--ck:{col}66;--cb:{col};--cg:{glow}">
                      <div class="mon-card__row">
                        <span class="mon-badge">{tier}</span>
                        <span class="mon-id">{r['patient_id']}</span>
                        <span class="mon-meta">Age {int(r['age'])} · {r['surgery_type']}</span>
                        <span class="mon-risk"><span class="mon-risk__v">{float(r['risk'])*100:.0f}%</span><br>
                        <span class="mon-risk__l">RISK</span></span>
                      </div>
                      {f'<div class="mon-line">{reason_line}</div>' if reason_line else ''}
                      {flag_html}
                    </div>""",
                unsafe_allow_html=True,
            )
            if st.button("Details", key=f"mon_det_{r['patient_id']}"):
                st.session_state["mon_selected"] = str(r["patient_id"])

    with right:
        st.markdown('<div class="mon-panel-title">Patient details</div>', unsafe_allow_html=True)
        sel = st.session_state.get("mon_selected")
        if sel:
            hit = board[board["patient_id"].astype(str) == sel]
            if len(hit):
                st.markdown(_mon_patient_summary(hit.iloc[0]))
            else:
                st.markdown('<div class="mon-empty">Selected patient not on current board.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="mon-empty">Select a patient from the board<br>to view details here</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="mon-panel-title">AI clinical assistant</div>', unsafe_allow_html=True)
        st.caption("LLM: rule-based fallback · runs locally on board data")
        if st.button("Morning briefing", key="mon_brief", use_container_width=True):
            st.session_state["mon_chat"] = _mon_briefing(board)
        q = st.text_input("Ask about your patients", placeholder="'Who needs attention?' or 'Summarise P1940'", key="mon_q")
        if q:
            st.session_state["mon_chat"] = _mon_assistant_reply(q, board)
        reply = st.session_state.get("mon_chat")
        if reply:
            st.markdown(reply)
        else:
            st.markdown('<div class="mon-empty">No conversation yet.<br>Ask a question above.</div>', unsafe_allow_html=True)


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

_PITCH_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@500;600;700;800&family=IBM+Plex+Mono:wght@500;600&display=swap');

:root{
  --bg:#0A0F1A; --bg-2:#0D1422;
  --surface:rgba(17,26,43,.72); --surface-solid:#111A2B; --surface-2:#15203420;
  --glass-edge:rgba(148,163,184,.16); --glass-edge-2:rgba(148,163,184,.26);
  --ink:#E6EDF5; --ink-2:#B7C2D0; --ink-soft:#8694A7;
  --teal:#2DD4BF; --teal-deep:#0D9488; --teal-glow:rgba(45,212,191,.35); --teal-dim:rgba(45,212,191,.10);
  --gold:#E8B454; --gold-dim:rgba(232,180,84,.12);
  --red:#F2716A; --green:#4ADE80;
  --r-lg:20px; --r-md:14px; --r-sm:10px;
  --sh-card:0 1px 0 rgba(255,255,255,.04) inset, 0 10px 30px -16px rgba(2,6,16,.8);
  --sh-pop:0 0 0 1px var(--glass-edge-2), 0 18px 50px -20px rgba(2,6,16,.9);
}

/* ── canvas: deep slate with aurora glow ── */
.stApp{
  background:
    radial-gradient(1000px 600px at 85% -10%, rgba(13,148,136,.16) 0%, rgba(13,148,136,0) 55%),
    radial-gradient(800px 500px at -10% 8%, rgba(56,89,146,.14) 0%, rgba(56,89,146,0) 55%),
    radial-gradient(700px 700px at 50% 115%, rgba(232,180,84,.05) 0%, rgba(232,180,84,0) 60%),
    linear-gradient(180deg,#0B1120 0%, var(--bg) 420px) !important;
}
[data-testid="stHeader"]{ background:transparent !important; }
[data-testid="stToolbar"]{ opacity:.25; transition:opacity .2s; }
[data-testid="stToolbar"]:hover{ opacity:1; }
.block-container, [data-testid="stMainBlockContainer"]{
  max-width:100% !important; padding-left:2.4rem !important; padding-right:2.4rem !important;
  padding-top:1.0rem !important; padding-bottom:4.5rem !important;
}
@media (min-width:2200px){
  .block-container, [data-testid="stMainBlockContainer"]{ max-width:2080px !important; }
}

/* ── typography ── */
html, body, .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, label, .stCaption{
  font-family:'Inter',system-ui,sans-serif; color:var(--ink);
}
.stMarkdown p, .stMarkdown li{ color:var(--ink-2); line-height:1.66; font-size:.95rem; }
.stCaption, [data-testid="stCaptionContainer"]{ color:var(--ink-soft) !important; }
h1,h2,h3,h4,h5{ font-family:'Sora','Inter',sans-serif !important; color:var(--ink) !important; letter-spacing:-.015em; }
h3{ font-size:1.22rem !important; font-weight:700 !important; }
strong{ color:var(--ink); }
a{ color:var(--teal) !important; }

/* section heads: monospace kicker with glow tick */
.stMarkdown h4{
  position:relative; padding:0 0 .55rem 1.1rem; margin:1.7rem 0 .6rem;
  font-family:'IBM Plex Mono',monospace !important;
  font-size:.78rem !important; font-weight:600 !important;
  letter-spacing:.16em; text-transform:uppercase; color:var(--teal) !important;
  border-bottom:1px solid var(--glass-edge);
}
.stMarkdown h4::before{
  content:""; position:absolute; left:0; top:.18em; width:3px; height:.9em;
  background:var(--teal); border-radius:2px; box-shadow:0 0 12px var(--teal-glow);
}

/* ── hero: slim executive band ── */
@keyframes ecg-pan { from{ background-position-x:0; } to{ background-position-x:-560px; } }
@keyframes hero-in { from{ opacity:0; transform:translateY(6px);} to{ opacity:1; transform:none;} }
.pitch-hero{
  position:relative; overflow:hidden; border-radius:0; border:none; box-shadow:none;
  padding:44px 2.4rem 56px; margin:-1.0rem -2.4rem 1.2rem; isolation:isolate;
  background:
    radial-gradient(720px 320px at 88% -20%, rgba(45,212,191,.14) 0%, rgba(45,212,191,0) 65%),
    radial-gradient(520px 260px at 4% 110%, rgba(232,180,84,.07) 0%, rgba(232,180,84,0) 60%),
    linear-gradient(180deg, rgba(16,28,46,.55) 0%, rgba(13,22,38,.28) 60%, rgba(10,15,26,0) 100%);
  animation:hero-in .5s ease both;
}
.pitch-hero::before{
  content:""; position:absolute; inset:0; z-index:-1; opacity:.06;
  background-image:linear-gradient(rgba(148,163,184,.8) 1px, transparent 1px),
                   linear-gradient(90deg, rgba(148,163,184,.8) 1px, transparent 1px);
  background-size:36px 36px;
  -webkit-mask-image:radial-gradient(85% 110% at 70% 0%, black 15%, transparent 78%);
          mask-image:radial-gradient(85% 110% at 70% 0%, black 15%, transparent 78%);
}
.pitch-hero::after{
  content:""; position:absolute; left:0; right:0; bottom:12px; height:64px; opacity:.32; pointer-events:none;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='560' height='64' viewBox='0 0 560 64'><path d='M0 34 H120 l10 -6 l8 6 l12 -26 l13 44 l11 -32 l8 14 H300 l9 -4 l7 4 l11 -20 l12 38 l10 -28 l7 10 H560' fill='none' stroke='%232DD4BF' stroke-width='1.6' stroke-linejoin='round'/></svg>");
  background-repeat:repeat-x; background-size:560px 64px;
  -webkit-mask-image:linear-gradient(90deg, transparent 0%, black 12%, black 88%, transparent 100%);
          mask-image:linear-gradient(90deg, transparent 0%, black 12%, black 88%, transparent 100%);
  animation:ecg-pan 16s linear infinite;
}
@media (prefers-reduced-motion: reduce){ .pitch-hero::after{ animation:none; } .pitch-hero{ animation:none; } }
.pitch-hero__eyebrow{
  display:flex; align-items:center; gap:.65rem;
  font-family:'IBM Plex Mono',monospace; font-weight:600; font-size:.68rem;
  letter-spacing:.26em; text-transform:uppercase; color:var(--teal); margin-bottom:.85rem;
}
.pitch-hero__eyebrow::before{ content:""; width:28px; height:1px; background:var(--teal); box-shadow:0 0 10px var(--teal-glow); }
.pitch-hero__title{
  font-family:'Sora',sans-serif !important; font-weight:800; font-size:2.45rem;
  line-height:1.04; margin:0; color:#F4F8FC; letter-spacing:-.028em; max-width:22ch;
}
.pitch-hero__title em{
  font-style:normal;
  background:linear-gradient(92deg,#2DD4BF 0%, #6EE7DA 55%, #A7F3EA 100%);
  -webkit-background-clip:text; background-clip:text; color:transparent;
}
.pitch-hero__sub{
  margin-top:.85rem; font-size:.98rem; color:#9DB0C5; max-width:68ch; line-height:1.6;
}
/* ── hero telemetry strip: one instrument readout, not pills ── */
.pitch-stats{
  display:inline-flex; align-items:stretch; margin-top:1.5rem;
  border-radius:14px; overflow:hidden;
  border:1px solid rgba(148,163,184,.18);
  background:linear-gradient(180deg, rgba(13,20,34,.55), rgba(10,16,28,.65));
  backdrop-filter:blur(8px);
  box-shadow:0 1px 0 rgba(255,255,255,.05) inset, 0 12px 30px -18px rgba(2,6,16,.8);
}
.pitch-stat{
  position:relative; display:flex; flex-direction:column; gap:.18rem;
  padding:.72rem 1.25rem .66rem;
}
.pitch-stat + .pitch-stat{ border-left:1px solid rgba(148,163,184,.14); }
.pitch-stat__value{
  font-family:'Sora',sans-serif; font-weight:700; font-size:1.06rem; letter-spacing:-.01em;
  color:#F4F8FC; font-variant-numeric:tabular-nums; line-height:1.1;
}
.pitch-stat__label{
  font-family:'IBM Plex Mono',monospace; font-weight:600; font-size:.60rem;
  letter-spacing:.16em; text-transform:uppercase; color:var(--ink-soft);
}
.pitch-stat--accent::before{
  content:""; position:absolute; left:0; top:18%; bottom:18%; width:2px;
  background:var(--teal); border-radius:2px; box-shadow:0 0 12px var(--teal-glow);
}
.pitch-stat--accent .pitch-stat__value{ color:#5EEAD4; }
.pitch-stat--accent .pitch-stat__label{ color:rgba(94,234,212,.75); }
.pitch-stat--gold .pitch-stat__value{ color:var(--gold); font-size:.92rem; padding-top:.14rem; }
.pitch-stat--gold .pitch-stat__label{ color:rgba(232,180,84,.65); }

/* ── metric cards: gradient-keyline glass ── */
[data-testid="stMetric"]{
  position:relative; border-radius:16px; padding:17px 19px 15px;
  border:1px solid transparent;
  background:
    linear-gradient(rgba(17,26,43,.82), rgba(13,20,34,.88)) padding-box,
    linear-gradient(155deg, rgba(45,212,191,.55) 0%, rgba(148,163,184,.14) 38%, rgba(148,163,184,.10) 62%, rgba(232,180,84,.30) 100%) border-box;
  box-shadow:0 1px 0 rgba(255,255,255,.05) inset, 0 14px 34px -18px rgba(2,6,16,.85);
  backdrop-filter:blur(12px);
  transition:box-shadow .22s ease, transform .22s ease, background .22s ease;
  overflow:hidden;
}
[data-testid="stMetric"]::after{ /* top sheen */
  content:""; position:absolute; left:8%; right:8%; top:0; height:1px;
  background:linear-gradient(90deg, transparent, rgba(255,255,255,.35), transparent);
}
[data-testid="stMetric"]:hover{
  transform:translateY(-3px);
  background:
    linear-gradient(rgba(19,29,48,.88), rgba(15,23,40,.92)) padding-box,
    linear-gradient(155deg, rgba(45,212,191,.9) 0%, rgba(94,234,212,.35) 40%, rgba(148,163,184,.15) 65%, rgba(232,180,84,.55) 100%) border-box;
  box-shadow:0 1px 0 rgba(255,255,255,.07) inset, 0 22px 50px -20px rgba(2,6,16,.95), 0 0 34px -10px var(--teal-glow);
}
[data-testid="stMetric"]::before{
  content:""; position:absolute; left:18px; top:0; width:30px; height:2px;
  background:linear-gradient(90deg,var(--teal),transparent); border-radius:2px; z-index:1;
}
[data-testid="stMetricValue"]{
  font-family:'Sora',sans-serif; font-weight:700; font-variant-numeric:tabular-nums;
  letter-spacing:-.02em; color:#F4F8FC !important;
}
[data-testid="stMetricLabel"]{
  color:var(--ink-soft) !important; font-family:'IBM Plex Mono',monospace;
  font-weight:600; font-size:.70rem !important; letter-spacing:.12em; text-transform:uppercase;
}

/* ── tabs: numbered chapter bar, hugs content ── */
.stTabs [data-baseweb="tab-list"]{
  gap:2px; border-radius:16px; padding:6px; flex-wrap:wrap;
  width:fit-content; max-width:100%;
  position:sticky; top:8px; z-index:50;
  counter-reset:viewnum;
  border:1px solid transparent;
  background:
    linear-gradient(rgba(13,20,34,.92), rgba(11,17,30,.94)) padding-box,
    linear-gradient(140deg, rgba(45,212,191,.45) 0%, rgba(148,163,184,.14) 30%, rgba(148,163,184,.10) 70%, rgba(232,180,84,.28) 100%) border-box;
  box-shadow:0 1px 0 rgba(255,255,255,.05) inset, 0 16px 40px -18px rgba(2,6,16,.9);
  backdrop-filter:blur(14px);
}
.stTabs [data-baseweb="tab"]{
  font-family:'Sora',sans-serif; font-weight:600; font-size:.86rem; color:var(--ink-soft);
  padding:9px 16px 9px 13px; border-radius:11px; transition:all .16s ease;
  display:flex; align-items:center;
}
.stTabs [data-baseweb="tab"]::before{
  font-family:'IBM Plex Mono',monospace; font-weight:600; font-size:.66rem;
  letter-spacing:.06em; color:var(--teal); opacity:.55; margin-right:.55rem;
  transform:translateY(1px); transition:all .16s ease;
}
.stTabs [data-baseweb="tab"]:not(:first-child)::before{
  counter-increment:viewnum; content:"0" counter(viewnum);
}
@keyframes live-pulse{ 0%,100%{opacity:.5;} 50%{opacity:1;} }
.stTabs [data-baseweb="tab"]:first-child::before{
  content:"●"; color:#F2716A; font-size:.6rem; animation:live-pulse 2.2s ease-in-out infinite;
}
.stTabs [data-baseweb="tab"]:last-child::before{ content:"⇪"; font-size:.74rem; } /* Submission: not a view */
.stTabs [data-baseweb="tab"]:hover{ background:var(--teal-dim); color:var(--teal); }
.stTabs [data-baseweb="tab"]:hover::before{ opacity:1; }
.stTabs [aria-selected="true"]{
  color:#EAFBF8 !important;
  background:linear-gradient(180deg, rgba(45,212,191,.16) 0%, rgba(13,148,136,.22) 100%) !important;
  box-shadow:0 0 0 1px rgba(45,212,191,.5) inset, 0 0 24px -8px var(--teal-glow);
}
.stTabs [aria-selected="true"]::before{ opacity:1; color:#5EEAD4; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{ display:none !important; }
.stTabs [data-baseweb="tab-panel"]{ padding-top:1.25rem; }

/* ── buttons ── */
.stButton>button, .stDownloadButton>button{
  border-radius:11px !important; font-family:'Sora',sans-serif !important; font-weight:600 !important;
  background:rgba(148,163,184,.07) !important; color:var(--ink) !important;
  border:1px solid var(--glass-edge-2) !important; box-shadow:none !important;
  transition:all .16s ease;
}
.stButton>button:hover, .stDownloadButton>button:hover{
  border-color:rgba(45,212,191,.5) !important; color:var(--teal) !important;
  box-shadow:0 0 18px -6px var(--teal-glow) !important; transform:translateY(-1px);
}
button[kind="primary"], [data-testid="stBaseButton-primary"], .stFormSubmitButton>button{
  background:linear-gradient(120deg,#0D9488 0%, #2DD4BF 100%) !important;
  border:1px solid rgba(45,212,191,.6) !important; color:#06302F !important;
  box-shadow:0 8px 26px -8px var(--teal-glow) !important;
}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover, .stFormSubmitButton>button:hover{
  filter:brightness(1.08); transform:translateY(-1px);
}

/* ── tables, expanders, inputs, alerts: gradient-keyline glass ── */
[data-testid="stDataFrame"], [data-testid="stTable"]{
  border-radius:16px; overflow:hidden;
  border:1px solid transparent;
  background:
    linear-gradient(var(--surface-solid), var(--surface-solid)) padding-box,
    linear-gradient(160deg, rgba(45,212,191,.35) 0%, rgba(148,163,184,.13) 35%, rgba(148,163,184,.10) 70%, rgba(232,180,84,.20) 100%) border-box;
  box-shadow:0 1px 0 rgba(255,255,255,.04) inset, 0 14px 36px -20px rgba(2,6,16,.9);
  transition:background .22s ease, box-shadow .22s ease;
}
[data-testid="stDataFrame"]:hover, [data-testid="stTable"]:hover{
  background:
    linear-gradient(var(--surface-solid), var(--surface-solid)) padding-box,
    linear-gradient(160deg, rgba(45,212,191,.7) 0%, rgba(148,163,184,.15) 40%, rgba(232,180,84,.4) 100%) border-box;
  box-shadow:0 18px 44px -22px rgba(2,6,16,.95), 0 0 28px -12px var(--teal-glow);
}
[data-testid="stDataFrame"] *{ font-variant-numeric:tabular-nums; }
[data-testid="stExpander"]{
  border-radius:16px !important; overflow:hidden; backdrop-filter:blur(10px);
  border:1px solid transparent !important;
  background:
    linear-gradient(rgba(17,26,43,.78), rgba(13,20,34,.86)) padding-box,
    linear-gradient(160deg, rgba(45,212,191,.30) 0%, rgba(148,163,184,.13) 40%, rgba(232,180,84,.18) 100%) border-box !important;
  box-shadow:0 1px 0 rgba(255,255,255,.04) inset, 0 12px 32px -18px rgba(2,6,16,.85);
  transition:background .22s ease, box-shadow .22s ease;
}
[data-testid="stExpander"]:hover{
  background:
    linear-gradient(rgba(19,29,48,.84), rgba(15,23,40,.9)) padding-box,
    linear-gradient(160deg, rgba(45,212,191,.65) 0%, rgba(148,163,184,.15) 45%, rgba(232,180,84,.4) 100%) border-box !important;
  box-shadow:0 16px 40px -20px rgba(2,6,16,.95), 0 0 26px -12px var(--teal-glow);
}
[data-testid="stExpander"] summary{ font-family:'Sora',sans-serif; font-weight:600; color:var(--ink-2); }
[data-testid="stExpander"] summary:hover{ color:var(--teal); }
.stTextInput input, .stTextArea textarea, .stSelectbox [data-baseweb="select"]>div, .stNumberInput input{
  background:rgba(10,15,26,.6) !important; border-radius:12px !important;
  border:1px solid var(--glass-edge-2) !important; color:var(--ink) !important;
  transition:border-color .18s ease, box-shadow .18s ease;
}
.stTextInput input:focus, .stTextArea textarea:focus{
  border-color:var(--teal) !important; box-shadow:0 0 0 3px rgba(45,212,191,.18), 0 0 20px -8px var(--teal-glow) !important;
}
.stSlider [data-baseweb="slider"] div[role="slider"]{ box-shadow:0 0 0 5px rgba(45,212,191,.20), 0 0 14px var(--teal-glow); }
[data-testid="stAlert"]{
  border-radius:16px !important; backdrop-filter:blur(10px);
  border:1px solid transparent !important;
  background:
    linear-gradient(rgba(17,26,43,.85), rgba(13,20,34,.9)) padding-box,
    linear-gradient(160deg, rgba(45,212,191,.4) 0%, rgba(148,163,184,.14) 45%, rgba(232,180,84,.25) 100%) border-box !important;
  box-shadow:0 1px 0 rgba(255,255,255,.04) inset, 0 12px 30px -18px rgba(2,6,16,.85);
}
/* calm the text: neutral body, white emphasis — colour stays in the keyline only */
[data-testid="stAlert"] p, [data-testid="stAlert"] li, [data-testid="stAlert"] span,
[data-testid="stAlert"] div[data-testid="stMarkdownContainer"]{
  color:var(--ink-2) !important;
}
[data-testid="stAlert"] strong, [data-testid="stAlert"] b{ color:#F4F8FC !important; }
[data-testid="stAlert"] svg{ fill:var(--teal) !important; color:var(--teal) !important; opacity:.8; }
[data-testid="stAlert"] li::marker{ color:var(--teal); }
hr{ border:none; border-top:1px solid var(--glass-edge); margin:1.4rem 0; }

/* ── chart frames: gradient-keyline glass ── */
[data-testid="stPlotlyChart"], [data-testid="stImage"]{
  position:relative; border-radius:18px; padding:14px 14px 8px; overflow:hidden;
  border:1px solid transparent;
  background:
    linear-gradient(rgba(17,26,43,.78), rgba(13,20,34,.86)) padding-box,
    linear-gradient(165deg, rgba(45,212,191,.40) 0%, rgba(148,163,184,.13) 30%, rgba(148,163,184,.09) 70%, rgba(232,180,84,.22) 100%) border-box;
  box-shadow:0 1px 0 rgba(255,255,255,.04) inset, 0 16px 40px -22px rgba(2,6,16,.9);
  backdrop-filter:blur(10px);
  transition:box-shadow .22s ease, background .22s ease;
}
[data-testid="stPlotlyChart"]::after, [data-testid="stImage"]::after{
  content:""; position:absolute; left:10%; right:10%; top:0; height:1px;
  background:linear-gradient(90deg, transparent, rgba(255,255,255,.28), transparent);
  pointer-events:none;
}
[data-testid="stPlotlyChart"]:hover, [data-testid="stImage"]:hover{
  background:
    linear-gradient(rgba(19,29,48,.84), rgba(15,23,40,.9)) padding-box,
    linear-gradient(165deg, rgba(45,212,191,.8) 0%, rgba(94,234,212,.3) 35%, rgba(148,163,184,.14) 70%, rgba(232,180,84,.45) 100%) border-box;
  box-shadow:0 22px 56px -24px rgba(2,6,16,.95), 0 0 36px -12px var(--teal-glow);
}
[data-testid="stImage"] img{ border-radius:10px; }

/* ── footer ── */
.pitch-footer{
  margin-top:3.2rem; padding-top:1.2rem; border-top:1px solid var(--glass-edge);
  display:flex; justify-content:space-between; flex-wrap:wrap; gap:.5rem;
  font-family:'IBM Plex Mono',monospace; font-size:.68rem; letter-spacing:.10em;
  color:var(--ink-soft); text-transform:uppercase;
}
.pitch-footer b{ color:var(--teal); font-weight:600; }
</style>
"""

_PITCH_HERO = """
<div class="pitch-hero">
  <div class="pitch-hero__eyebrow">UKOMAIN26 · Clinical Strand · Challenge 1 — AI Readiness</div>
  <div class="pitch-hero__title">Can you trust an AI <em>in the ICU?</em></div>
  <div class="pitch-hero__sub">Evidence dashboard for a hospital safety committee — model performance, subgroup equity, explainability, failure modes, and deployment readiness for 24-hour deterioration prediction.</div>
  <div class="pitch-stats">
    <div class="pitch-stat pitch-stat--accent">
      <span class="pitch-stat__value">5</span>
      <span class="pitch-stat__label">Evidence views</span>
    </div>
    <div class="pitch-stat">
      <span class="pitch-stat__value">5,000</span>
      <span class="pitch-stat__label">ICU patients</span>
    </div>
    <div class="pitch-stat">
      <span class="pitch-stat__value">3</span>
      <span class="pitch-stat__label">Candidate models</span>
    </div>
    <div class="pitch-stat pitch-stat--gold">
      <span class="pitch-stat__value">MNAR-aware</span>
      <span class="pitch-stat__label">Evaluation</span>
    </div>
  </div>
</div>
"""

_PITCH_FOOTER = """
<div class="pitch-footer">
  <span>UKOMAIN26 Hackathon — <b>Clinical Strand</b></span>
  <span>Evidence prepared for OMAIB safety review</span>
</div>
"""


def _install_pitch_chart_theme() -> None:
    """Register brand-matched dark templates for Plotly and matplotlib.

    Presentation only: fonts, colors, gridlines. Never data. Trace properties
    explicitly set in chart code are preserved by Plotly's template system.
    """
    try:
        import plotly.graph_objects as go
        import plotly.io as pio

        pio.templates["pitch_dark"] = go.layout.Template(
            layout=go.Layout(
                font=dict(family="Inter, system-ui, sans-serif", color="#B7C2D0", size=13),
                title_font=dict(family="Sora, Inter, sans-serif", color="#E6EDF5", size=16),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                colorway=["#2DD4BF", "#E8B454", "#7C9CE0", "#F2716A", "#8694A7", "#5EEAD4"],
                xaxis=dict(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.25)",
                           linecolor="rgba(148,163,184,.25)", tickcolor="rgba(148,163,184,.25)"),
                yaxis=dict(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.25)",
                           linecolor="rgba(148,163,184,.25)", tickcolor="rgba(148,163,184,.25)"),
                legend=dict(bgcolor="rgba(13,20,34,.7)", bordercolor="rgba(148,163,184,.16)", borderwidth=1),
                margin=dict(t=48, r=18, b=42, l=52),
                hoverlabel=dict(font=dict(family="Inter, sans-serif", size=12),
                                bgcolor="#0D1422", bordercolor="#2DD4BF"),
            )
        )
        pio.templates.default = "pitch_dark"
    except Exception:
        pass  # styling must never break the app

    try:
        import matplotlib
        matplotlib.rcParams.update({
            # Light "readout paper" panels: SHAP hardcodes dark label colors,
            # so a light figure background guarantees legibility in the dark UI.
            "figure.facecolor": "#EDF3F9",
            "savefig.facecolor": "#EDF3F9",
            "axes.facecolor": "#EDF3F9",
            "text.color": "#1E293B",
            "axes.labelcolor": "#334155",
            "axes.titlecolor": "#0F172A",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "axes.edgecolor": "#94A3B8",
            "grid.color": "#CBD5E1",
            "font.family": "sans-serif",
        })
    except Exception:
        pass


def _inject_pitch_theme(st) -> None:
    """Inject pitch-ready styling. Presentation only; no data or metrics affected."""
    _install_pitch_chart_theme()
    st.markdown(_PITCH_CSS, unsafe_allow_html=True)
    st.markdown(_PITCH_HERO, unsafe_allow_html=True)


def run_streamlit() -> None:
    import streamlit as st

    st.set_page_config(page_title="ICU Deterioration — Evidence Dashboard", layout="wide", page_icon="🫀")
    _inject_pitch_theme(st)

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

    t0, t1, t2, t3, t4, t5, t6 = st.tabs([
        "Live Monitor",
        "Model Performance",
        "Subgroup Equity",
        "Explainability",
        "Failure Modes",
        "Clinical Deployment",
        "Submission",
    ])

    sg_a_df = sg_b_df = sg_c_df = None

    with t0:
        _tab_monitor(st, result)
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

    st.markdown(_PITCH_FOOTER, unsafe_allow_html=True)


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
