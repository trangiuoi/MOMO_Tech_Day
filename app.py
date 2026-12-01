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

# --- GIAO DIỆN & NHẬN DIỆN THƯƠNG HIỆU MOMO ---
st.markdown(
"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

:root {
    --momo-pink: #D82D8B;
    --momo-dark: #A50064;
    --momo-soft: #FFF0F6;
    --momo-border: #F5C2DF;
    --momo-text: #1F2937;
    --momo-muted: #6B7280;
}

/* Font chữ chuẩn MoMo cho toàn bộ giao diện */
html, body, [class*="css"], .stApp, p, div, span, label, input, select, textarea, button, table {
    font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--momo-text);
}

code, pre {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
}
span[data-testid="stIconMaterial"], .material-symbols-rounded {
    font-family: 'Material Symbols Rounded' !important;
}
/* Nền tổng thể trắng hồng nhẹ */
.stApp {
    background: linear-gradient(180deg, #FFF5F9 0%, #FAFAFC 28%, #FAFAFC 100%);
}

/* Thanh bên (Sidebar) */
section[data-testid="stSidebar"] {
    background-color: #FFF0F6;
    border-right: 1px solid var(--momo-border);
}

/* Tiêu đề các mục */
h1, h2, h3 {
    color: var(--momo-dark) !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em;
}

/* Banner Header chính có Logo MoMo */
.momo-hero {
    background: linear-gradient(135deg, #FFFFFF 0%, #FFF0F6 65%, #FCE4F1 100%);
    border: 1px solid var(--momo-border);
    border-radius: 18px;
    padding: 22px 28px;
    margin-bottom: 20px;
    box-shadow: 0 6px 20px rgba(165, 0, 100, 0.07);
    display: flex;
    align-items: center;
    gap: 20px;
}

.momo-hero-title {
    font-size: 1.65rem;
    font-weight: 800;
    color: #A50064;
    margin: 0 0 6px 0;
    line-height: 1.25;
}

.momo-hero-sub {
    font-size: 0.95rem;
    color: #4B5563;
    margin: 0;
    line-height: 1.5;
}

.momo-badge {
    display: inline-block;
    background: #D82D8B;
    color: #FFFFFF !important;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* Khối Logo ở Sidebar */
.momo-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    background: #FFFFFF;
    padding: 12px 14px;
    border-radius: 14px;
    border: 1px solid var(--momo-border);
    margin-bottom: 16px;
    box-shadow: 0 2px 8px rgba(165, 0, 100, 0.05);
}

/* 4 thẻ KPI thống kê */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid var(--momo-border);
    border-top: 4px solid var(--momo-pink);
    padding: 16px 20px;
    border-radius: 14px;
    box-shadow: 0 4px 14px rgba(165, 0, 100, 0.05);
}

div[data-testid="stMetricLabel"] p {
    color: var(--momo-muted) !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
}

div[data-testid="stMetricValue"] div {
    color: var(--momo-dark) !important;
    font-weight: 800 !important;
}

/* Nút bấm chính phong cách MoMo */
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #A50064 0%, #D82D8B 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.55rem 1.4rem !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 12px rgba(216, 45, 139, 0.28);
    transition: all 0.18s ease;
}

div.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(216, 45, 139, 0.4);
}

div.stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
}

/* Nút tải file mẫu */
div.stDownloadButton > button {
    border: 1.5px solid var(--momo-pink) !important;
    color: var(--momo-dark) !important;
    background-color: #FFFFFF !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    width: 100%;
}

div.stDownloadButton > button:hover {
    background-color: #FCE4F1 !important;
}

/* Bo tròn khung thông báo & bảng dữ liệu */
div[data-testid="stAlert"], div[data-testid="stDataFrame"] {
    border-radius: 14px !important;
}

/* Ẩn menu mặc định cho gọn giao diện */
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

# --- BANNER HEADER CHÍNH VỚI LOGO MOMO ---
st.markdown(
"""
<div class="momo-hero">
<svg width="68" height="68" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">
<defs>
<linearGradient id="momoGradMain" x1="0%" y1="0%" x2="100%" y2="100%">
<stop offset="0%" stop-color="#D82D8B"/>
<stop offset="100%" stop-color="#A50064"/>
</linearGradient>
</defs>
<rect width="100" height="100" rx="24" fill="url(#momoGradMain)"/>
<text x="50" y="44" text-anchor="middle" fill="#FFFFFF" font-family="Be Vietnam Pro, Arial, sans-serif" font-weight="800" font-size="33" letter-spacing="-1">mo</text>
<text x="50" y="81" text-anchor="middle" fill="#FFFFFF" font-family="Be Vietnam Pro, Arial, sans-serif" font-weight="800" font-size="33" letter-spacing="-1">mo</text>
</svg>
<div>
<span class="momo-badge">MoMo Tech Day • Fintech Security Operations</span>
<div class="momo-hero-title">Trợ lý AI Phát hiện &amp; Giải thích Xâm nhập Mạng</div>
<p class="momo-hero-sub">Giải pháp hỗ trợ đội vận hành SOC Fintech phân loại lưu lượng mạng (Random Forest + SHAP) và đề xuất quy trình ứng phó tiếng Việt.</p>
</div>
</div>
""",
unsafe_allow_html=True,
)

# --- THANH BÊN (SIDEBAR) ---
st.sidebar.markdown(
"""
<div class="momo-sidebar-brand">
<svg width="40" height="40" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">
<rect width="100" height="100" rx="24" fill="#D82D8B"/>
<text x="50" y="44" text-anchor="middle" fill="#FFFFFF" font-family="Be Vietnam Pro, Arial, sans-serif" font-weight="800" font-size="33" letter-spacing="-1">mo</text>
<text x="50" y="81" text-anchor="middle" fill="#FFFFFF" font-family="Be Vietnam Pro, Arial, sans-serif" font-weight="800" font-size="33" letter-spacing="-1">mo</text>
</svg>
<div>
<div style="font-weight:800; color:#A50064; font-size:0.98rem; line-height:1.2;">MoMo AI SOC</div>
<div style="font-size:0.76rem; color:#6B7280;">Hệ thống Giám sát An ninh</div>
</div>
</div>
""",
unsafe_allow_html=True,
)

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
    st.info("Đang hiển thị dữ liệu mẫu mặc định (100 luồng đại diện). Bạn có thể tải file CSV mẫu ở thanh bên trái và upload lại để kiểm thử.")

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
    st.bar_chart(
        alerts_df["label"].value_counts(),
        horizontal=True,
        color="#D82D8B",
    )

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
    top_feat_cols = [c for c in feature_names[:5] if c in filtered_alerts.columns]
    display_cols = ["label", "probability"] + top_feat_cols

    table_df = filtered_alerts[display_cols].copy()
    table_df["probability"] = table_df["probability"] * 100

    col_cfg = {
        "label": st.column_config.TextColumn("Loại tấn công"),
        "probability": st.column_config.ProgressColumn(
            "Độ tin cậy",
            format="%.1f%%",
            min_value=0.0,
            max_value=100.0,
        ),
    }
    for col in top_feat_cols:
        col_cfg[col] = st.column_config.NumberColumn(col, format="%.2f")

    st.dataframe(
        table_df,
        column_config=col_cfg,
        width="stretch",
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
                st.dataframe(shap_df, width="stretch", hide_index=True)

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
