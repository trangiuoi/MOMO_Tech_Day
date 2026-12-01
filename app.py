import json
import os
from pathlib import Path
import pandas as pd
import streamlit as st

from alert_assistant.explainer import explain_alert
from alert_assistant.predictor import (
    build_prediction_payload,
    load_model_bundle,
    predict_batch,
)

st.set_page_config(
    page_title="AI SOC Assistant - MoMo Tech Day",
    page_icon="🛡️",
    layout="wide",
)
st.markdown(
    """
    <style>
    /* Đóng khung 4 thẻ thống kê KPI */
    div[data-testid="stMetric"] {
        background-color: rgba(216, 45, 139, 0.06);
        border: 1px solid rgba(216, 45, 139, 0.25);
        padding: 16px 20px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }
    /* Bo tròn nút bấm chính và tạo hiệu ứng chuyển màu */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #A50064 0%, #D82D8B 100%);
        border: none;
        border-radius: 8px;
        padding: 0.55rem 1.2rem;
        font-weight: 600;
        transition: transform 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(216, 45, 139, 0.35);
    }
    /* Bo tròn khung thông báo và bảng dữ liệu */
    div[data-testid="stAlert"], div[data-testid="stDataFrame"] {
        border-radius: 10px;
    }
    /* Ẩn menu hamburger và footer mặc định của Streamlit cho gọn */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)
# Nạp API Key từ Streamlit Secrets (khi deploy) vào biến môi trường cho explainer.py
try:
    for env_key in ["LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_REASONING_EFFORT"]:
        if env_key in st.secrets and st.secrets[env_key]:
            os.environ[env_key] = str(st.secrets[env_key])
except Exception:
    pass


@st.cache_resource
def get_cached_model():
    return load_model_bundle()


@st.cache_data
def get_default_sample_df(feature_names: list) -> pd.DataFrame:
    """Tạo bộ dữ liệu mẫu 10 luồng mạng từ review_results.json để demo ngay khi mở web."""
    sample_csv = Path("sample_data/demo_flows.csv")
    if sample_csv.exists():
        return pd.read_csv(sample_csv)

    review_path = Path("alert_assistant/review_results.json")
    rows = []
    if review_path.exists():
        samples = json.loads(review_path.read_text(encoding="utf-8"))
        for item in samples:
            row_dict = {col: 0.0 for col in feature_names}
            du_doan = item.get("du_doan", {})
            for feat in du_doan.get("top_features", []):
                if feat["feature"] in row_dict:
                    row_dict[feat["feature"]] = feat["value"]
            for m_name, m_val in du_doan.get("flow_metrics", {}).items():
                if m_name in row_dict:
                    row_dict[m_name] = m_val
            rows.append(row_dict)
    return pd.DataFrame(rows, columns=feature_names)


model, feature_names, id_to_label, explainer = get_cached_model()

# --- GIAO DIỆN CHÍNH ---
st.title("🛡️ Trợ lý AI Phát hiện & Giải thích Xâm nhập Mạng")
st.caption("Giải pháp hỗ trợ đội vận hành SOC Fintech phân loại lưu lượng mạng (Random Forest + SHAP) và đề xuất quy trình ứng phó tiếng Việt.")

# --- THANH BÊN (SIDEBAR) ---
st.sidebar.header("📂 Dữ liệu lưu lượng (Network Flows)")
uploaded_file = st.sidebar.file_uploader(
    "Tải lên file CSV lưu lượng mạng để phân tích", type=["csv"]
)

default_df = get_default_sample_df(feature_names)
st.sidebar.download_button(
    label="⬇️ Tải file CSV mẫu để dùng thử",
    data=default_df.to_csv(index=False).encode("utf-8"),
    file_name="momo_soc_sample_flows.csv",
    mime="text/csv",
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**5 nhóm lưu lượng hỗ trợ:**\n"
    "- `BENIGN` (Bình thường)\n"
    "- `DDoS`\n"
    "- `DoS Slowhttptest`\n"
    "- `PortScan`\n"
    "- `Web Attack Brute Force`"
)

# Đọc dữ liệu đầu vào
if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        st.success(f"Đã tải lên thành công file `{uploaded_file.name}` ({len(raw_df):,} dòng).")
    except Exception as e:
        st.error(f"Không thể đọc file CSV: {e}")
        st.stop()
else:
    raw_df = default_df
    st.info("Đang hiển thị dữ liệu mẫu mặc định (10 luồng đại diện). Bạn có thể tải file CSV mẫu ở thanh bên trái và upload lại để kiểm thử.")

# --- CHẠY PHÂN LOẠI ---
try:
    results_df = predict_batch(raw_df, model, feature_names, id_to_label)
except ValueError as err:
    st.error(str(err))
    st.stop()

alerts_df = results_df[results_df["label"] != "BENIGN"].copy()

# --- 1. THỐNG KÊ TỔNG QUAN ---
st.subheader("📊 Thống kê Lưu lượng & Cảnh báo")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Tổng số luồng mạng", f"{len(results_df):,}")
c2.metric("Luồng bình thường (BENIGN)", f"{(len(results_df) - len(alerts_df)):,}")
c3.metric("Cảnh báo xâm nhập", f"{len(alerts_df):,}")
ratio = (len(alerts_df) / len(results_df) * 100) if len(results_df) > 0 else 0
c4.metric("Tỷ lệ tấn công", f"{ratio:.1f}%")

if not alerts_df.empty:
    st.markdown("**Phân bố cảnh báo theo loại tấn công:**")
    st.bar_chart(alerts_df["label"].value_counts())

# --- 2. BẢNG DANH SÁCH CẢNH BÁO ---
st.subheader("🚨 Danh sách Cảnh báo Phát hiện được")
if alerts_df.empty:
    st.success("Hệ thống an toàn: Không phát hiện luồng lưu lượng tấn công nào.")
else:
    filter_labels = st.multiselect(
        "Lọc theo loại tấn công:",
        options=sorted(alerts_df["label"].unique()),
        default=sorted(alerts_df["label"].unique()),
    )
    filtered_alerts = alerts_df[alerts_df["label"].isin(filter_labels)]
    display_cols = ["label", "probability"] + [c for c in feature_names[:5] if c in filtered_alerts.columns]
    st.dataframe(
        filtered_alerts[display_cols].style.format({"probability": "{:.2%}"}),
        use_container_width=True,
    )

    # --- 3. CHI TIẾT CẢNH BÁO & GIẢI THÍCH BẰNG AI ---
    st.markdown("---")
    st.subheader("🔍 Điều tra Chi tiết & Gợi ý Xử lý từ Trợ lý AI")

    alert_options = {
        idx: f"Dòng #{idx} — {row['label']} (Độ tin cậy: {row['probability']:.1%})"
        for idx, row in filtered_alerts.iterrows()
    }

    if alert_options:
        selected_idx = st.selectbox(
            "Chọn một cảnh báo bên dưới để xem giải thích SHAP và Playbook ứng phó:",
            options=list(alert_options.keys()),
            format_func=lambda x: alert_options[x],
        )

        if "ai_explanations" not in st.session_state:
            st.session_state.ai_explanations = {}

        if st.button("🤖 Phân tích & Giải thích bằng AI", type="primary"):
            if selected_idx not in st.session_state.ai_explanations:
                with st.spinner("Đang tính toán đặc trưng SHAP và tổng hợp khuyến nghị xử lý..."):
                    payload = build_prediction_payload(
                        raw_df.loc[selected_idx], model, feature_names, id_to_label, explainer
                    )
                    explanation = explain_alert(payload)
                    st.session_state.ai_explanations[selected_idx] = (payload, explanation)

        if selected_idx in st.session_state.ai_explanations:
            payload, explanation = st.session_state.ai_explanations[selected_idx]

            col_left, col_right = st.columns([1, 1.6])
            with col_left:
                st.markdown("#### 📌 Chỉ số kỹ thuật & SHAP")
                st.write(f"**Loại tấn công:** `{payload['label']}`")
                st.write(f"**Xác suất dự đoán:** `{payload['probability']:.2%}`")
                st.write(f"**Mức độ nghiêm trọng:** `{explanation.get('muc_do', 'Cao')}`")

                st.markdown("**Top 5 đặc trưng tác động mạnh nhất (SHAP):**")
                shap_df = pd.DataFrame(payload["top_features"])[
                    ["feature", "value", "shap_value"]
                ]
                st.dataframe(shap_df, use_container_width=True, hide_index=True)

            with col_right:
                st.markdown("#### 🧠 Diễn giải & Khuyến nghị hành động")
                st.info(f"**Giải thích tình huống:**\n\n{explanation.get('giai_thich', '')}")

                steps = explanation.get("goi_y_xu_ly", [])
                steps_md = "\n".join([f"{i}. {step}" for i, step in enumerate(steps, start=1)])
                st.warning(f"**Quy trình xử lý đề xuất (Playbook):**\n\n{steps_md}")

                nguon = explanation.get("nguon", "")
                if nguon == "llm":
                    st.caption("✅ Nguồn giải thích: Trợ lý AI (LLM) kết hợp Playbook chuẩn.")
                else:
                    st.caption("ℹ️ Nguồn giải thích: Playbook chuẩn dự phòng (chưa cấu hình hoặc hết hạn mức API LLM).")
