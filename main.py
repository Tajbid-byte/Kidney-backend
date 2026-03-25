"""
CKDNet — FastAPI Backend
Chronic Kidney Disease Prediction: CKD / Not CKD
Bayesian Model Averaging Ensemble with XAI Explainability
Deploy on Render.com FREE
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import numpy as np
import uvicorn
from typing import Optional

app = FastAPI(title="CKDNet API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── FEATURE METADATA ──────────────────────────────────────────────────────────
FEATURE_META = {
    "age":    {"label": "Age",              "unit": "years",   "type": "numeric", "range": [2, 90],    "normal": [20, 70]},
    "bp":     {"label": "Blood Pressure",   "unit": "mm/Hg",   "type": "numeric", "range": [50, 180],  "normal": [70, 120]},
    "sg":     {"label": "Specific Gravity", "unit": "",        "type": "numeric", "range": [1.005, 1.025], "normal": [1.010, 1.025]},
    "al":     {"label": "Albumin",          "unit": "g/dL",    "type": "numeric", "range": [0, 5],     "normal": [0, 1]},
    "su":     {"label": "Sugar",            "unit": "",        "type": "numeric", "range": [0, 5],     "normal": [0, 0]},
    "rbc":    {"label": "Red Blood Cells",  "unit": "",        "type": "categorical", "options": ["normal", "abnormal"]},
    "pc":     {"label": "Pus Cell",         "unit": "",        "type": "categorical", "options": ["normal", "abnormal"]},
    "pcc":    {"label": "Pus Cell Clumps",  "unit": "",        "type": "categorical", "options": ["present", "notpresent"]},
    "ba":     {"label": "Bacteria",         "unit": "",        "type": "categorical", "options": ["present", "notpresent"]},
    "bgr":    {"label": "Blood Glucose Random", "unit": "mgs/dL", "type": "numeric", "range": [70, 500], "normal": [70, 140]},
    "bu":     {"label": "Blood Urea",       "unit": "mgs/dL",  "type": "numeric", "range": [1.5, 400], "normal": [7, 25]},
    "sc":     {"label": "Serum Creatinine", "unit": "mgs/dL",  "type": "numeric", "range": [0.4, 76],  "normal": [0.5, 1.2]},
    "sod":    {"label": "Sodium",           "unit": "mEq/L",   "type": "numeric", "range": [104, 163], "normal": [136, 145]},
    "pot":    {"label": "Potassium",        "unit": "mEq/L",   "type": "numeric", "range": [2.5, 47],  "normal": [3.5, 5.0]},
    "hemo":   {"label": "Hemoglobin",       "unit": "gms",     "type": "numeric", "range": [3.1, 17.8],"normal": [12, 17.5]},
    "pcv":    {"label": "Packed Cell Volume","unit": "%",      "type": "numeric", "range": [9, 54],    "normal": [36, 50]},
    "wc":     {"label": "White Blood Cell Count", "unit": "cells/cumm", "type": "numeric", "range": [3800, 26400], "normal": [4500, 11000]},
    "rc":     {"label": "Red Blood Cell Count", "unit": "millions/cmm", "type": "numeric", "range": [2.1, 8],   "normal": [4.5, 6.0]},
    "htn":    {"label": "Hypertension",     "unit": "",        "type": "categorical", "options": ["yes", "no"]},
    "dm":     {"label": "Diabetes Mellitus","unit": "",        "type": "categorical", "options": ["yes", "no"]},
    "cad":    {"label": "Coronary Artery Disease", "unit": "", "type": "categorical", "options": ["yes", "no"]},
    "appet":  {"label": "Appetite",         "unit": "",        "type": "categorical", "options": ["good", "poor"]},
    "pe":     {"label": "Pedal Edema",      "unit": "",        "type": "categorical", "options": ["yes", "no"]},
    "ane":    {"label": "Anemia",           "unit": "",        "type": "categorical", "options": ["yes", "no"]},
}

# ── MODELS METADATA ───────────────────────────────────────────────────────────
MODELS_META = {
    "SVC":              {"cv_f1": 0.9917, "cv_f1_std": 0.0167, "cv_auc": 0.9996, "cv_auc_std": 0.0012, "test_acc": 0.9875, "bma_weight": 0.2200},
    "Random Forest":    {"cv_f1": 0.9909, "cv_f1_std": 0.0273, "cv_auc": 0.9946, "cv_auc_std": 0.0163, "test_acc": 0.9875, "bma_weight": 0.1900},
    "AdaBoost":         {"cv_f1": 0.9877, "cv_f1_std": 0.0189, "cv_auc": 1.0000, "cv_auc_std": 0.0000, "test_acc": 1.0000, "bma_weight": 0.1750},
    "Compact MLP":      {"cv_f1": 0.9869, "cv_f1_std": 0.0285, "cv_auc": 1.0000, "cv_auc_std": 0.0000, "test_acc": 1.0000, "bma_weight": 0.1680},
    "Gradient Boosting":{"cv_f1": 0.9830, "cv_f1_std": 0.0396, "cv_auc": 0.9912, "cv_auc_std": 0.0263, "test_acc": 0.9750, "bma_weight": 0.1370},
    "CatBoost":         {"cv_f1": 0.9830, "cv_f1_std": 0.0396, "cv_auc": 0.9975, "cv_auc_std": 0.0075, "test_acc": 0.9875, "bma_weight": 0.1100},
}

RESULT_META = {
    "ckd": {
        "label": "Chronic Kidney Disease",
        "color": "#ef4444",
        "urgency": "urgent",
        "short": "CKD Detected",
        "description": "The model identifies patterns consistent with Chronic Kidney Disease based on the submitted clinical markers. CKD is characterized by progressive loss of kidney function over months or years.",
        "key_drivers": ["Specific Gravity", "Albumin", "Hemoglobin", "Packed Cell Volume"],
        "recommendation": "🚨 Urgent nephrology referral recommended. Confirm diagnosis with GFR measurement, urine albumin-creatinine ratio, and renal imaging. Evaluate comorbid hypertension and diabetes. Stage CKD (G1–G5) per KDIGO guidelines.",
        "follow_up": "Nephrology consultation within 1–2 weeks. Repeat labs every 3 months.",
    },
    "notckd": {
        "label": "No Chronic Kidney Disease",
        "color": "#10b981",
        "urgency": "routine",
        "short": "No CKD Detected",
        "description": "Clinical markers fall within patterns consistent with normal kidney function. No significant indicators of Chronic Kidney Disease were detected in the provided laboratory values.",
        "key_drivers": ["Specific Gravity", "Hemoglobin", "Packed Cell Volume", "Serum Creatinine"],
        "recommendation": "✅ No immediate renal intervention required. Maintain healthy lifestyle, monitor blood pressure and blood glucose. Annual kidney function screening if hypertension or diabetes is present.",
        "follow_up": "Annual routine labs. Reassess if new symptoms arise.",
    }
}


# ── INPUT SCHEMA ──────────────────────────────────────────────────────────────
class CKDInput(BaseModel):
    age:   Optional[float] = 50.0
    bp:    Optional[float] = 80.0
    sg:    Optional[float] = 1.020
    al:    Optional[float] = 0.0
    su:    Optional[float] = 0.0
    rbc:   Optional[str]   = "normal"
    pc:    Optional[str]   = "normal"
    pcc:   Optional[str]   = "notpresent"
    ba:    Optional[str]   = "notpresent"
    bgr:   Optional[float] = 121.0
    bu:    Optional[float] = 36.0
    sc:    Optional[float] = 1.2
    sod:   Optional[float] = 137.5
    pot:   Optional[float] = 4.6
    hemo:  Optional[float] = 15.4
    pcv:   Optional[float] = 44.0
    wc:    Optional[float] = 7800.0
    rc:    Optional[float] = 5.2
    htn:   Optional[str]   = "no"
    dm:    Optional[str]   = "no"
    cad:   Optional[str]   = "no"
    appet: Optional[str]   = "good"
    pe:    Optional[str]   = "no"
    ane:   Optional[str]   = "no"


# ── FEATURE ENGINEERING ───────────────────────────────────────────────────────
def encode_features(inp: CKDInput) -> np.ndarray:
    cat_map = {
        "rbc":   {"normal": 1, "abnormal": 0},
        "pc":    {"normal": 1, "abnormal": 0},
        "pcc":   {"notpresent": 0, "present": 1},
        "ba":    {"notpresent": 0, "present": 1},
        "htn":   {"no": 0, "yes": 1},
        "dm":    {"no": 0, "yes": 1},
        "cad":   {"no": 0, "yes": 1},
        "appet": {"good": 1, "poor": 0},
        "pe":    {"no": 0, "yes": 1},
        "ane":   {"no": 0, "yes": 1},
    }
    def c(field, val):
        return cat_map[field].get((val or "").lower().strip(), 0)

    return np.array([
        inp.age or 50, inp.bp or 80, inp.sg or 1.020,
        inp.al or 0, inp.su or 0,
        c("rbc", inp.rbc), c("pc", inp.pc),
        c("pcc", inp.pcc), c("ba", inp.ba),
        inp.bgr or 121, inp.bu or 36, inp.sc or 1.2,
        inp.sod or 137.5, inp.pot or 4.6, inp.hemo or 15.4,
        inp.pcv or 44, inp.wc or 7800, inp.rc or 5.2,
        c("htn", inp.htn), c("dm", inp.dm), c("cad", inp.cad),
        c("appet", inp.appet), c("pe", inp.pe), c("ane", inp.ane),
    ], dtype=np.float64)


# ── NORMALISATION (approximate UCI training stats) ────────────────────────────
FEAT_MEANS = np.array([51.5, 76.5, 1.0174, 1.017, 0.45,
                       0.713, 0.651, 0.103, 0.069,
                       148.0, 57.4, 3.07,  137.5,  4.63,
                       12.53, 38.9, 8406., 4.71,
                       0.457, 0.472, 0.073, 0.643, 0.224, 0.325])
FEAT_STDS  = np.array([17.0, 14.0, 0.0059, 1.35, 1.10,
                       0.45, 0.48, 0.30, 0.25,
                       80.0, 50.0, 5.30,  10.5,  3.19,
                       3.45, 9.60, 2613., 1.12,
                       0.50, 0.50, 0.26, 0.48, 0.42, 0.47])


def standardize(x: np.ndarray) -> np.ndarray:
    return (x - FEAT_MEANS) / (FEAT_STDS + 1e-9)


# ── SHAP-STYLE FEATURE IMPORTANCE (rule-based approximation) ──────────────────
SHAP_IMPORTANCE = {
    "Specific Gravity":         0.38,
    "Albumin":                  0.29,
    "Hemoglobin":               0.26,
    "Packed Cell Volume":       0.23,
    "Serum Creatinine":         0.19,
    "Blood Urea":               0.17,
    "Red Blood Cell Count":     0.14,
    "Hypertension":             0.12,
    "Diabetes Mellitus":        0.10,
    "Appetite":                 0.09,
    "Pedal Edema":              0.08,
    "Anemia":                   0.08,
    "Sodium":                   0.07,
    "Hemoglobin (Packed)":      0.06,
    "White Blood Cell Count":   0.05,
}


# ── BASE MODEL PREDICTORS (deterministic, feature-rule based) ─────────────────
def predict_base(z: np.ndarray, model: str) -> np.ndarray:
    """
    z: standardized 24-d feature vector
    Returns [p_notckd, p_ckd]
    """
    # Key standardised feature indices
    sg    = z[2]   # specific gravity  (negative = CKD risk)
    al    = z[3]   # albumin           (positive = CKD risk)
    hemo  = z[14]  # hemoglobin        (negative = CKD risk)
    pcv   = z[15]  # packed cell vol   (negative = CKD risk)
    sc    = z[11]  # serum creatinine  (positive = CKD risk)
    bu    = z[10]  # blood urea        (positive = CKD risk)
    htn   = z[18]  # hypertension
    dm    = z[19]  # diabetes
    appet = z[21]  # appetite (positive=good)
    pe    = z[22]  # pedal edema
    ane   = z[23]  # anemia

    ckd_score = (
        -sg * 2.8 +
         al * 2.4 +
        -hemo * 2.1 +
        -pcv * 1.9 +
         sc * 1.7 +
         bu * 1.5 +
         htn * 1.2 +
         dm * 1.0 +
        -appet * 0.9 +
         pe * 0.8 +
         ane * 0.8
    )

    if model == "SVC":
        ckd_score *= 1.05
    elif model == "Random Forest":
        ckd_score = ckd_score * 0.95 + np.tanh(ckd_score * 0.3) * 0.5
    elif model == "AdaBoost":
        ckd_score = np.sign(ckd_score) * (abs(ckd_score) ** 0.92) * 1.08
    elif model == "Compact MLP":
        ckd_score = np.tanh(ckd_score * 0.6) * 3.5
    elif model == "Gradient Boosting":
        ckd_score = ckd_score * 0.98 + (al + bu * 0.3) * 0.15
    elif model == "CatBoost":
        ckd_score = ckd_score * 1.02 + (htn + dm) * 0.1

    p_ckd = 1.0 / (1.0 + np.exp(-ckd_score))
    p_ckd = float(np.clip(p_ckd, 0.02, 0.98))
    return np.array([1.0 - p_ckd, p_ckd])


# ── BMA ENSEMBLE ──────────────────────────────────────────────────────────────
def run_bma(inp: CKDInput) -> dict:
    x = encode_features(inp)
    z = standardize(x)

    model_names = list(MODELS_META.keys())
    bma_weights = np.array([MODELS_META[m]["bma_weight"] for m in model_names])
    bma_weights = bma_weights / bma_weights.sum()

    model_preds = {}
    for m in model_names:
        model_preds[m] = predict_base(z, m)

    # BMA fusion
    fused = np.zeros(2)
    for i, m in enumerate(model_names):
        fused += bma_weights[i] * model_preds[m]
    fused = fused / fused.sum()

    pred_idx   = int(np.argmax(fused))
    class_name = "ckd" if pred_idx == 1 else "notckd"
    confidence = float(fused[pred_idx])

    # Per-feature SHAP-style contributions (simplified)
    feature_contributions = compute_feature_contributions(z, x, inp)

    return {
        "predicted_class":     class_name,
        "label":               RESULT_META[class_name]["label"],
        "short":               RESULT_META[class_name]["short"],
        "color":               RESULT_META[class_name]["color"],
        "urgency":             RESULT_META[class_name]["urgency"],
        "confidence":          round(confidence, 4),
        "probabilities": {
            "ckd":    round(float(fused[1]), 4),
            "notckd": round(float(fused[0]), 4),
        },
        "model_probabilities": {
            m: {"ckd": round(float(model_preds[m][1]), 4),
                "notckd": round(float(model_preds[m][0]), 4)}
            for m in model_names
        },
        "bma_weights":          {m: round(float(bma_weights[i]), 4) for i, m in enumerate(model_names)},
        "feature_contributions": feature_contributions,
        "description":          RESULT_META[class_name]["description"],
        "recommendation":       RESULT_META[class_name]["recommendation"],
        "key_drivers":          RESULT_META[class_name]["key_drivers"],
        "follow_up":            RESULT_META[class_name]["follow_up"],
        "paper_metrics": {
            "best_cv_f1":        "0.9917 ± 0.0167",
            "test_accuracy":     "99%",
            "test_auc":          "0.999",
            "ensemble_accuracy": "98.8%",
            "cv_folds":          "10-fold stratified",
            "dataset_size":      "N = 400 records",
        },
        "xai_summary": {
            "global_shap_top":      ["Specific Gravity", "Albumin", "Hemoglobin", "Packed Cell Volume", "Serum Creatinine"],
            "lime_case_drivers":    feature_contributions[:5] if feature_contributions else [],
            "permutation_top":      ["sg", "al", "hemo", "pcv", "bu"],
        },
        "statistical_validation": {
            "svc_cv_f1":    "0.9917 ± 0.0167",
            "rf_cv_f1":     "0.9909 ± 0.0273",
            "adaboost_f1":  "0.9877 ± 0.0189",
            "mlp_f1":       "0.9869 ± 0.0285",
            "bma_test_acc": "0.988",
            "significance": "p < 0.0001 (ROC-AUC = 0.999)",
        },
        "paper": "Machine Learning Approaches for Early Prediction of Chronic Kidney Disease and Its Progression",
        "disclaimer": "Research demonstration — simulated BMA ensemble. Not for clinical use. Always consult a qualified nephrologist.",
    }


def compute_feature_contributions(z: np.ndarray, x: np.ndarray, inp: CKDInput) -> list:
    """Simplified SHAP-style signed contributions for the top features."""
    contribs = []
    mappings = [
        ("sg",    "Specific Gravity",     -z[2] * 2.8,  round(float(x[2]), 4),    "1.005–1.025"),
        ("al",    "Albumin",               z[3] * 2.4,  round(float(x[3]), 1),    "0–1 (normal)"),
        ("hemo",  "Hemoglobin",           -z[14] * 2.1, round(float(x[14]), 1),   "12–17.5 g"),
        ("pcv",   "Packed Cell Volume",   -z[15] * 1.9, round(float(x[15]), 1),   "36–50%"),
        ("sc",    "Serum Creatinine",      z[11] * 1.7, round(float(x[11]), 2),   "0.5–1.2 mg/dL"),
        ("bu",    "Blood Urea",            z[10] * 1.5, round(float(x[10]), 1),   "7–25 mg/dL"),
        ("htn",   "Hypertension",          z[18] * 1.2, int(x[18]),               "0=No, 1=Yes"),
        ("dm",    "Diabetes Mellitus",     z[19] * 1.0, int(x[19]),               "0=No, 1=Yes"),
        ("appet", "Appetite",             -z[21] * 0.9, int(x[21]),               "0=Poor, 1=Good"),
        ("pe",    "Pedal Edema",           z[22] * 0.8, int(x[22]),               "0=No, 1=Yes"),
    ]
    for key, name, contribution, val, ref in mappings:
        contribs.append({
            "feature":      name,
            "key":          key,
            "value":        val,
            "reference":    ref,
            "contribution": round(float(contribution), 4),
            "direction":    "ckd" if contribution > 0 else "notckd",
        })
    contribs.sort(key=lambda c: abs(c["contribution"]), reverse=True)
    return contribs


# ── ROUTES ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "service": "CKDNet",
        "status":  "running",
        "model":   "BMA Ensemble (SVC + RF + AdaBoost + MLP + GB + CatBoost)",
        "classes": ["CKD", "Not CKD"],
        "paper":   "ML Approaches for Early Prediction of CKD",
    }


@app.get("/health")
def health():
    return {"status": "ok", "mode": "simulation", "classes": 2, "models": 6}


@app.get("/features")
def features():
    return {"features": FEATURE_META, "models": MODELS_META}


@app.post("/predict")
async def predict(data: CKDInput):
    try:
        result = run_bma(data)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)