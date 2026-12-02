"""Tạo 8 kịch bản kiểm thử (CSV) từ dữ liệu CIC-IDS2017 đã làm sạch.

Chạy từ thư mục gốc dự án:
    python scripts/make_demo_data.py --raw-dir data --seed 42
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alert_assistant.predictor import load_model_bundle, predict_batch  # noqa: E402

ATTACKS = ["DDoS", "DoS Slowhttptest", "PortScan", "Web Attack Brute Force"]


def find_label_column(df: pd.DataFrame) -> str:
    for name in ("label", "Label", "class", "Class"):
        if name in df.columns:
            return name
    raise SystemExit("Không tìm thấy cột nhãn (label) trong file dữ liệu.")


def normalize_label_text(raw_val) -> str | None:
    s = str(raw_val).strip().lower()
    if s == "benign":
        return "BENIGN"
    if s == "ddos":
        return "DDoS"
    if "slowhttptest" in s:
        return "DoS Slowhttptest"
    if s == "portscan":
        return "PortScan"
    if "brute force" in s and "web" in s:
        return "Web Attack Brute Force"
    return None


def label_names(series: pd.Series, labels_path: Path) -> pd.Series:
    """Trả về nhãn chuẩn hóa dạng tên (BENIGN, DDoS, DoS Slowhttptest, PortScan, Web Attack Brute Force)."""
    if not (
        series.dtype == object
        or str(series.dtype).startswith("string")
        or str(series.dtype) == "category"
    ):
        if not labels_path.exists():
            raise SystemExit(f"Nhãn dạng số nhưng không thấy {labels_path}.")
        mapping = json.loads(labels_path.read_text(encoding="utf-8"))
        for value in mapping.values():
            if isinstance(value, dict):
                mapping = value
                break
        if all(str(k).lstrip("-").isdigit() for k in mapping):
            id_to_name = {int(k): v for k, v in mapping.items()}
        else:
            id_to_name = {int(v): k for k, v in mapping.items()}
        series = series.map(id_to_name)
    return series.map(normalize_label_text)


def load_source_dataframe(clean_path: Path, raw_dir: Path, labels_path: Path, feature_names: list) -> pd.DataFrame:
    if clean_path.exists():
        parquet_files = [clean_path]
    elif raw_dir.exists():
        parquet_files = sorted(raw_dir.glob("*.parquet"))
    else:
        parquet_files = []

    if not parquet_files:
        raise SystemExit(
            f"Không tìm thấy dữ liệu tại {clean_path} hoặc thư mục {raw_dir}. "
            "Hãy copy các tệp .parquet vào thư mục data/ trước khi chạy."
        )

    frames = []
    for pf in parquet_files:
        print(f"Đang đọc {pf.name}...")
        part = pd.read_parquet(pf)
        part.columns = part.columns.str.strip()
        label_col = find_label_column(part)
        part["true_label"] = label_names(part[label_col], labels_path)
        part = part.dropna(subset=["true_label"])
        if part.empty:
            continue
        part = (
            part[list(feature_names) + ["true_label"]]
            .replace([float("inf"), float("-inf")], pd.NA)
            .dropna()
        )
        frames.append(part)

    if not frames:
        raise SystemExit("Không có dòng dữ liệu hợp lệ nào khớp với 5 nhóm lưu lượng của mô hình.")
    return pd.concat(frames, ignore_index=True)


def take(df: pd.DataFrame, label: str, n: int, rng_seed: int) -> pd.DataFrame:
    pool = df[df["true_label"] == label]
    return pool.sample(n=min(n, len(pool)), random_state=rng_seed)


def build(parts: list[pd.DataFrame], seed: int) -> pd.DataFrame:
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", default="processed/clean.parquet")
    parser.add_argument("--raw-dir", default="data", help="Thư mục chứa các file .parquet rời nếu chưa có clean.parquet")
    parser.add_argument("--labels", default="processed/metadata/labels.json")
    parser.add_argument("--out", default="sample_data")
    parser.add_argument("--seed", type=int, default=42, help="random_state của lần chia train/test")
    parser.add_argument("--no-split", action="store_true", help="Không tái tạo tập test, lấy mẫu từ toàn bộ dữ liệu")
    args = parser.parse_args()

    model, feature_names, id_to_label, _explainer = load_model_bundle()

    df = load_source_dataframe(
        ROOT / args.clean,
        ROOT / args.raw_dir,
        ROOT / args.labels,
        feature_names,
    )

    if args.no_split:
        pool = df
    else:
        _, pool = train_test_split(
            df, test_size=0.2, stratify=df["true_label"], random_state=args.seed
        )
    pool = pool.drop_duplicates(subset=list(feature_names)).reset_index(drop=True)
    print(f"\nTập test để lấy mẫu: {len(pool):,} dòng duy nhất (đã bỏ dòng trùng)")

    s = args.seed
    out_dir = ROOT / args.out
    out_dir.mkdir(exist_ok=True)
    scenarios = {}

    scenarios["01_tong_hop"] = build(
        [take(pool, "BENIGN", 150, s)] + [take(pool, a, 40, s) for a in ATTACKS], s
    )
    for i, attack in enumerate(ATTACKS, start=2):
        scenarios[f"0{i}_{attack.lower().replace(' ', '_')}"] = build(
            [take(pool, "BENIGN", 20, s), take(pool, attack, 40, s)], s
        )
    scenarios["06_binh_thuong"] = build([take(pool, "BENIGN", 300, s)], s)
    scenarios["07_ti_le_thuc_te"] = build(
        [take(pool, "BENIGN", 1980, s)] + [take(pool, a, 5, s) for a in ATTACKS], s
    )

    # Tìm trường hợp khó từ tập test thật (giới hạn tối đa 80.000 dòng để chạy nhanh)
    print("Đang chạy mô hình thật để tìm trường hợp khó...")
    score_pool = pool if len(pool) <= 80000 else pool.sample(n=80000, random_state=s).reset_index(drop=True)
    scored = predict_batch(score_pool[list(feature_names)], model, feature_names, id_to_label)
    score_pool = score_pool.assign(pred=scored["label"].values, prob=scored["probability"].values)

    wrong = score_pool[score_pool["pred"] != score_pool["true_label"]]
    unsure = score_pool[(score_pool["pred"] == score_pool["true_label"]) & (score_pool["prob"] < 0.9)]
    hard = pd.concat(
        [
            wrong.sample(n=min(40, len(wrong)), random_state=s),
            unsure.sample(n=min(20, len(unsure)), random_state=s),
        ]
    )
    if len(hard) < 30:
        extra = score_pool[score_pool["pred"] == score_pool["true_label"]].nsmallest(30, "prob")
        hard = pd.concat([hard, extra]).drop_duplicates(subset=list(feature_names))
    scenarios["08_truong_hop_kho"] = build(
        [hard.drop(columns=["pred", "prob"]), take(pool, "BENIGN", 20, s)], s
    )
    print(f"Ca mô hình đoán sai: {len(wrong):,}; ca kém tự tin (<90%): {len(unsure):,}")

    for name, frame in scenarios.items():
        frame = frame[list(feature_names) + ["true_label"]]
        frame.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"  {name}.csv: {len(frame):,} dòng · {frame['true_label'].value_counts().to_dict()}")

    # Xuất thêm mốc trung vị BENIGN để giao diện luôn có mốc so sánh ổn định
    benign_pool = pool[pool["true_label"] == "BENIGN"]
    if not benign_pool.empty:
        median_path = ROOT / "processed" / "models" / "benign_median.json"
        median_path.parent.mkdir(parents=True, exist_ok=True)
        medians = {col: round(float(benign_pool[col].median()), 6) for col in feature_names}
        median_path.write_text(json.dumps(medians, indent=2), encoding="utf-8")
        print(f"Đã cập nhật mốc chuẩn bình thường tại {median_path}")

    print(f"\nHOÀN TẤT! Đã xuất 8 kịch bản vào {out_dir}")


if __name__ == "__main__":
    main()
