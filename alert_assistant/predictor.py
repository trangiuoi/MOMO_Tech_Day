from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "processed" / "models" / "model.joblib"

METRIC_NAMES = [
    "Flow Duration",
    "Flow Packets/s",
    "Fwd Packets Length Total",
    "Total Fwd Packets",
    "Packet Length Mean",
]


def load_model_bundle():
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    id_to_label = {int(k): v for k, v in bundle["id_to_label"].items()}
    explainer = shap.TreeExplainer(model)
    return model, feature_names, id_to_label, explainer


def prepare_features(df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    missing = [col for col in feature_names if col not in df.columns]
    if missing:
        raise ValueError(f"File CSV thiếu các cột đặc trưng bắt buộc: {missing}")

    clean_df = df[feature_names].copy()
    clean_df = clean_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return clean_df.astype(float)


def predict_batch(df: pd.DataFrame, model, feature_names: list, id_to_label: dict) -> pd.DataFrame:
    X = prepare_features(df, feature_names)
    pred_ids = model.predict(X)
    probas = model.predict_proba(X)

    classes_list = list(model.classes_)
    labels = [id_to_label[int(cid)] for cid in pred_ids]
    max_probs = [float(probas[i, classes_list.index(int(cid))]) for i, cid in enumerate(pred_ids)]

    result_df = df.copy()
    result_df["label"] = labels
    result_df["probability"] = max_probs
    return result_df


def build_prediction_payload(
    row: pd.Series, model, feature_names: list, id_to_label: dict, explainer
) -> dict:
    flow = prepare_features(pd.DataFrame([row]), feature_names)
    predicted_id = int(model.predict(flow)[0])
    class_position = list(model.classes_).index(predicted_id)
    probabilities = model.predict_proba(flow)[0]

    values = explainer(flow).values
    if isinstance(values, list):
        shap_values = np.asarray(values[class_position])[0]
    else:
        values = np.asarray(values)
        if values.ndim == 3 and values.shape[0] == 1:
            shap_values = values[0, :, class_position]
        elif values.ndim == 3 and values.shape[1] == 1:
            shap_values = values[class_position, 0, :]
        else:
            shap_values = values[0]

    top_indices = np.argsort(np.abs(shap_values))[::-1][:5]
    top_features = [
        {
            "feature": feature_names[idx],
            "value": float(flow.iloc[0][feature_names[idx]]),
            "shap_value": float(shap_values[idx]),
            "importance": float(abs(shap_values[idx])),
        }
        for idx in top_indices
    ]

    flow_metrics = {
        name: float(flow.iloc[0][name])
        for name in METRIC_NAMES
        if name in flow.columns
    }

    return {
        "label": id_to_label[predicted_id],
        "probability": float(probabilities[class_position]),
        "top_features": top_features,
        "flow_metrics": flow_metrics,
    }