"""Gọi LLM trên 10 mẫu dữ liệu thật để đội vận hành đọc soát thủ công."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from alert_assistant.explainer import explain_alert


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODEL_PATH = ROOT_DIR / "processed" / "models" / "model.joblib"
OUTPUT_PATH = Path(__file__).with_name("review_results.json")
SAMPLES_PER_LABEL = 2
EXPECTED_SAMPLE_COUNT = 10
RANDOM_STATE = 43
LABEL_MAP = {
    "benign": "BENIGN",
    "ddos": "DDoS",
    "dos slowhttptest": "DoS Slowhttptest",
    "portscan": "PortScan",
}
EXPECTED_LABELS = set(LABEL_MAP.values()) | {"Web Attack Brute Force"}
SECONDS_BETWEEN_CALLS = 15  # giãn nhịp để không chạm giới hạn request/phút


def load_reusable_results(path=OUTPUT_PATH):
    """Đọc kết quả cũ; chỉ dùng lại mẫu đã có phản hồi LLM thật."""
    if not path.exists():
        return {}
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    reusable = {}
    for item in previous if isinstance(previous, list) else []:
        explanation = item.get("giai_thich") if isinstance(item, dict) else None
        if isinstance(explanation, dict) and explanation.get("nguon") == "llm":
            reusable[item.get("sample")] = item
    return reusable


def select_review_samples(source_paths, feature_names, expected_labels):
    """Lấy đúng hai dòng khác nhau cho mỗi nhãn từ toàn bộ file nguồn."""
    candidates = []
    for path in source_paths:
        source = pd.read_parquet(path, columns=feature_names + ["Label"])
        raw_labels = source["Label"].astype("string").str.strip().str.casefold()
        labels = raw_labels.map(LABEL_MAP)
        labels.loc[raw_labels.str.contains("brute force", regex=False, na=False)] = (
            "Web Attack Brute Force"
        )
        source["Label_Name"] = labels
        source = source.loc[source["Label_Name"].notna()]
        # Giống bước làm sạch lúc train: bỏ inf/NaN để predict và float() không lỗi.
        source[feature_names] = source[feature_names].replace([np.inf, -np.inf], np.nan)
        candidates.append(source.dropna(subset=feature_names))

    if not candidates:
        raise ValueError("Không tìm thấy mẫu dữ liệu nguồn để đánh giá.")

    candidates = pd.concat(candidates, ignore_index=True)
    selected_frames = []
    for label in sorted(expected_labels):
        group = candidates.loc[candidates["Label_Name"] == label]
        group = group.drop_duplicates(subset=feature_names)
        if len(group) < SAMPLES_PER_LABEL:
            raise ValueError(
                f"Nhãn {label!r} chỉ có {len(group)} mẫu duy nhất; "
                f"cần ít nhất {SAMPLES_PER_LABEL}."
            )
        selected_frames.append(
            group.sample(n=SAMPLES_PER_LABEL, random_state=RANDOM_STATE)
        )

    selected = pd.concat(selected_frames, ignore_index=True)
    expected_count = SAMPLES_PER_LABEL * len(expected_labels)
    if len(selected) != expected_count:
        raise ValueError(f"Cần đúng {expected_count} mẫu, lấy được {len(selected)}.")
    counts = selected["Label_Name"].value_counts()
    if set(counts.index) != set(expected_labels) or not counts.eq(SAMPLES_PER_LABEL).all():
        raise ValueError("Mỗi nhãn phải có đúng hai mẫu đánh giá.")
    return selected


def save_review_results(results):
    """Ghi đè kết quả cũ bằng đúng mười mẫu; không để file dở dang nếu lỗi."""
    if len(results) != EXPECTED_SAMPLE_COUNT:
        raise ValueError(
            f"Chỉ lưu đúng {EXPECTED_SAMPLE_COUNT} mẫu; nhận được {len(results)}."
        )
    if [item.get("sample") for item in results] != list(
        range(1, EXPECTED_SAMPLE_COUNT + 1)
    ):
        raise ValueError("Số thứ tự mẫu phải liên tục từ 1 đến 10.")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=OUTPUT_PATH.parent,
            prefix=f"{OUTPUT_PATH.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            json.dump(results, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temp_path, OUTPUT_PATH)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _top_shap_values(explainer, model, flow):
    class_id = int(model.predict(flow)[0])
    class_position = list(model.classes_).index(class_id)
    values = explainer(flow).values
    if isinstance(values, list):
        contributions = np.asarray(values[class_position])[0]
    else:
        values = np.asarray(values)
        if values.ndim == 3 and values.shape[0] == 1:
            contributions = values[0, :, class_position]
        elif values.ndim == 3 and values.shape[1] == 1:
            contributions = values[class_position, 0, :]
        elif values.ndim == 2 and values.shape[0] == 1:
            contributions = values[0]
        else:
            raise ValueError(f"Định dạng SHAP không được hỗ trợ: {values.shape}")
    return class_id, contributions


def main():
    parser = argparse.ArgumentParser(description="Đánh giá giải thích LLM trên 10 mẫu.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Gọi lại LLM cho cả những mẫu đã có kết quả llm trong review_results.json.",
    )
    args = parser.parse_args()

    if not os.environ.get("LLM_BASE_URL") or not os.environ.get("LLM_MODEL"):
        raise RuntimeError("Cần cấu hình LLM_BASE_URL và LLM_MODEL để chạy đánh giá LLM thật.")
    if not os.environ.get("LLM_API_KEY"):
        print("Cảnh báo: chưa đặt LLM_API_KEY, API thường sẽ trả 401.")

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    id_to_label = bundle["id_to_label"]
    explainer = shap.TreeExplainer(model)

    expected_labels = set(bundle["label_to_id"])
    if expected_labels != EXPECTED_LABELS:
        raise ValueError(f"Nhãn model không khớp bộ 5 nhãn đánh giá: {expected_labels}")
    selected = select_review_samples(
        sorted(DATA_DIR.glob("*.parquet")),
        feature_names,
        expected_labels,
    )

    reusable = {} if args.force else load_reusable_results()
    results = []
    for sample_number, (_, row) in enumerate(selected.iterrows(), start=1):
        # Giữ đúng tên cột, ép về số để model/SHAP không nhận dtype object.
        flow = pd.DataFrame([row[feature_names].astype(float)])
        predicted_id, shap_values = _top_shap_values(explainer, model, flow)
        probabilities = model.predict_proba(flow)[0]
        class_position = list(model.classes_).index(predicted_id)
        top_indices = np.argsort(np.abs(shap_values))[::-1][:5]
        top_features = [
            {
                "feature": feature_names[index],
                "value": float(flow.iloc[0][feature_names[index]]),
                "shap_value": float(shap_values[index]),
                "importance": float(abs(shap_values[index])),
            }
            for index in top_indices
        ]
        metric_names = [
            "Flow Duration",
            "Flow Packets/s",
            "Fwd Packets Length Total",
            "Total Fwd Packets",
            "Packet Length Mean",
        ]
        prediction = {
            "label": id_to_label[predicted_id],
            "probability": float(probabilities[class_position]),
            "top_features": top_features,
            "flow_metrics": {
                name: float(flow.iloc[0][name])
                for name in metric_names
                if name in flow.columns
            },
        }
        old = reusable.get(sample_number)
        # Chỉ dùng lại khi đúng cùng mẫu và cùng dự đoán (tránh dùng kết quả cũ của model khác).
        if (
            old is not None
            and old.get("nhan_thuc_te") == row["Label_Name"]
            and old.get("du_doan") == prediction
        ):
            explanation = old["giai_thich"]
            called_llm = False
        else:
            explanation = explain_alert(prediction)
            called_llm = True
        results.append(
            {
                "sample": sample_number,
                "nhan_thuc_te": row["Label_Name"],
                "du_doan": prediction,
                "giai_thich": explanation,
            }
        )
        print(
            f"{sample_number}/10: actual={row['Label_Name']}, "
            f"predicted={prediction['label']}, source={explanation['nguon']}"
            f"{'' if called_llm else ' (giữ kết quả cũ)'}"
        )
        if called_llm and sample_number < len(selected):
            time.sleep(SECONDS_BETWEEN_CALLS)

    save_review_results(results)
    print(f"Đã cập nhật đúng {len(results)} mẫu tại: {OUTPUT_PATH}")
    failed = [item for item in results if item["giai_thich"]["nguon"] != "llm"]
    if failed:
        print(f"Còn {len(failed)} mẫu dùng playbook dự phòng, chạy lại lệnh để gọi lại các mẫu này:")
        for item in failed:
            print(f"  mẫu {item['sample']}: {item['giai_thich'].get('ghi_chu', '')}")
    else:
        print("Cả 10 mẫu đều có giải thích từ LLM.")


if __name__ == "__main__":
    main()
