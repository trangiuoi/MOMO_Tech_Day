import json
import os
from html import escape as esc
from pathlib import Path

import pandas as pd
import streamlit as st

from alert_assistant.explainer import PLAYBOOKS, explain_alert
from alert_assistant.feature_info import (
    LABEL_VI,
    LAY_DESCRIPTIONS,
    build_reasons,
    load_benign_baseline,
)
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

ATTACK_COLORS = {
    "DDoS": "#D82D8B",
    "DoS Slowhttptest": "#A50064",
    "PortScan": "#E879B9",
    "Web Attack Brute Force": "#7C3AED",
}

# --- GIAO DIỆN & NHẬN DIỆN THƯƠNG HIỆU MOMO ---
# Thang chữ: tiêu đề trang 1.7 / tiêu đề mục 1.3 / tiêu đề thẻ 1.05 / nội dung 0.95 / chú thích 0.82
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap');

:root {
    --momo-pink: #D82D8B;
    --momo-dark: #A50064;
    --momo-soft: #FFF0F6;
    --momo-border: #F5C2DF;
    --momo-text: #1F2937;
    --momo-muted: #6B7280;
    --ok: #15803D;   --ok-bg: #DCFCE7;
    --warn: #B45309; --warn-bg: #FEF3C7;
    --bad: #B91C1C;  --bad-bg: #FEE2E2;
}

html, body, [class*="css"], .stApp, p, div, span, label, input, select, textarea, button, table {
    font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
pre { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important; }
code {
    font-family: inherit !important; font-size: 0.88em !important;
    background: #FCE4F1 !important; color: var(--momo-dark) !important;
    padding: 1px 8px !important; border-radius: 999px !important;
}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] li, section[data-testid="stSidebar"] label {
    font-size: 0.9rem !important; color: var(--momo-text) !important;
}
span[data-testid="stIconMaterial"], .material-symbols-rounded {
    font-family: 'Material Symbols Rounded' !important;
}

.stApp {
    color: var(--momo-text);
    background: linear-gradient(180deg, #FFF5F9 0%, #FAFAFC 26%, #FAFAFC 100%);
}
.stApp p, .stApp li, .stApp label { font-size: 0.95rem; line-height: 1.6; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }

section[data-testid="stSidebar"] {
    background-color: #FFF0F6;
    border-right: 1px solid var(--momo-border);
}
section[data-testid="stSidebar"] h2 { font-size: 1.05rem !important; }

h1, h2, h3 { color: var(--momo-dark) !important; font-weight: 700 !important; letter-spacing: -0.01em; }

/* ---------- Banner đầu trang ---------- */
.momo-hero {
    background: linear-gradient(135deg, #FFFFFF 0%, #FFF0F6 65%, #FCE4F1 100%);
    border: 1px solid var(--momo-border);
    border-radius: 20px;
    padding: 24px 30px;
    box-shadow: 0 8px 24px rgba(165, 0, 100, 0.07);
    display: flex; align-items: center; gap: 22px;
}
.momo-hero-title { font-size: 1.7rem; font-weight: 700; color: var(--momo-dark); margin: 0 0 6px 0; line-height: 1.25; }
.momo-hero-sub { font-size: 0.95rem; color: #4B5563; margin: 0; line-height: 1.6; max-width: 62ch; }
.momo-badge {
    display: inline-block; background: var(--momo-pink); color: #FFFFFF;
    font-size: 0.78rem; font-weight: 600; padding: 3px 12px; border-radius: 999px; margin-bottom: 10px;
}

/* ---------- Hướng dẫn 3 bước (thật sự là một chuỗi thao tác) ---------- */
.howto { display: flex; gap: 12px; margin: 14px 0 6px 0; }
.howto-step {
    flex: 1; display: flex; gap: 12px; align-items: flex-start;
    background: #FFFFFF; border: 1px solid var(--momo-border); border-radius: 14px; padding: 12px 14px;
}
.howto-num {
    flex: 0 0 26px; height: 26px; border-radius: 50%;
    background: var(--momo-pink); color: #fff; font-weight: 700; font-size: 0.85rem;
    display: flex; align-items: center; justify-content: center;
}
.howto-title { font-weight: 600; font-size: 0.92rem; color: var(--momo-text); }
.howto-desc { font-size: 0.82rem; color: var(--momo-muted); line-height: 1.45; }

.momo-sidebar-brand {
    display: flex; align-items: center; gap: 12px; background: #FFFFFF;
    padding: 12px 14px; border-radius: 14px; border: 1px solid var(--momo-border);
    margin-bottom: 16px; box-shadow: 0 2px 8px rgba(165, 0, 100, 0.05);
}

/* ---------- Tiêu đề mục ---------- */
.sec { margin: 30px 0 4px 0; }
.sec-title { font-size: 1.3rem; font-weight: 700; color: var(--momo-dark); line-height: 1.3; }
.sec-sub { font-size: 0.9rem; color: var(--momo-muted); margin-top: 2px; }

/* ---------- Thẻ số liệu ---------- */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 14px 0 6px 0; }
.kpi {
    background: #FFFFFF; border: 1px solid var(--momo-border); border-top: 4px solid var(--momo-pink);
    border-radius: 14px; padding: 14px 18px;
}
.kpi.ok { border-top-color: #22C55E; }
.kpi.warn { border-top-color: #F59E0B; }
.kpi-label { font-size: 0.84rem; color: var(--momo-muted); font-weight: 500; }
.kpi-value { font-size: 1.9rem; font-weight: 700; color: var(--momo-dark); line-height: 1.2; margin: 2px 0; }
.kpi-sub { font-size: 0.8rem; color: var(--momo-muted); }

/* ---------- Biểu đồ phân bố ---------- */
.bars { background: #FFFFFF; border: 1px solid var(--momo-border); border-radius: 14px; padding: 16px 20px; margin-top: 8px; }
.bar-row { display: grid; grid-template-columns: 300px 1fr 90px; gap: 14px; align-items: center; padding: 6px 0; }
.bar-label { font-size: 0.9rem; font-weight: 500; }
.bar-track { background: #F3F4F6; border-radius: 999px; height: 12px; overflow: hidden; }
.bar-fill { height: 12px; border-radius: 999px; }
.bar-val { font-size: 0.9rem; font-weight: 600; text-align: right; }
.bar-val span { color: var(--momo-muted); font-weight: 400; }

/* ---------- Nhãn mức độ ---------- */
.sev { display: inline-block; padding: 2px 12px; border-radius: 999px; font-size: 0.82rem; font-weight: 600; }
.sev.high { background: var(--bad-bg); color: var(--bad); }
.sev.mid { background: var(--warn-bg); color: var(--warn); }
.sev.low { background: var(--ok-bg); color: var(--ok); }

/* ---------- Thẻ điều tra ---------- */
.case-head {
    background: #FFFFFF; border: 1px solid var(--momo-border); border-left: 6px solid var(--momo-pink);
    border-radius: 14px; padding: 16px 22px; margin: 16px 0 14px 0;
}
.case-title { font-size: 1.15rem; font-weight: 700; color: var(--momo-dark); margin: 6px 0 2px 0; }
.case-meta { font-size: 0.88rem; color: var(--momo-muted); }

.panel-title { font-size: 1.05rem; font-weight: 600; color: var(--momo-dark); margin: 4px 0 2px 0; }
.panel-sub { font-size: 0.84rem; color: var(--momo-muted); margin-bottom: 12px; }

.reason { background: #FFFFFF; border: 1px solid var(--momo-border); border-radius: 12px; padding: 12px 16px; margin-bottom: 10px; }
.reason-top { display: flex; justify-content: space-between; gap: 10px; align-items: baseline; }
.reason-name { font-weight: 600; font-size: 0.95rem; }
.reason-pct { font-weight: 600; font-size: 0.88rem; color: var(--momo-dark); white-space: nowrap; }
.reason-track { background: #F3F4F6; border-radius: 999px; height: 8px; margin: 6px 0 8px 0; overflow: hidden; }
.reason-fill { height: 8px; border-radius: 999px; background: linear-gradient(90deg, #A50064, #D82D8B); }
.reason-cmp { font-size: 0.9rem; }
.reason-why { font-size: 0.84rem; color: var(--momo-muted); margin-top: 2px; line-height: 1.5; }

.ai-hero {
    background: linear-gradient(135deg, #FFFFFF 0%, #FFF0F6 100%); border: 1px solid var(--momo-border);
    border-radius: 14px; padding: 18px 22px; margin-bottom: 12px;
}
.ai-headline { font-size: 1.2rem; font-weight: 700; color: var(--momo-dark); line-height: 1.4; }
.ai-analogy { font-size: 0.95rem; color: #4B5563; margin-top: 8px; line-height: 1.6; }
.ai-block { background: #FFFFFF; border: 1px solid var(--momo-border); border-radius: 12px; padding: 14px 18px; margin-bottom: 12px; }
.ai-block-title { font-weight: 600; font-size: 0.95rem; color: var(--momo-dark); margin-bottom: 6px; }
.ai-block ul { margin: 0; padding-left: 1.2rem; }
.ai-block li { margin-bottom: 4px; }
.ai-impact { background: #FFFBEB; border-color: #FDE68A; }
.todo { display: flex; gap: 12px; align-items: flex-start; padding: 8px 0; border-top: 1px solid #F3F4F6; }
.todo:first-of-type { border-top: none; }
.todo-num {
    flex: 0 0 24px; height: 24px; border-radius: 50%; background: var(--momo-soft); color: var(--momo-dark);
    border: 1px solid var(--momo-border); font-weight: 700; font-size: 0.8rem;
    display: flex; align-items: center; justify-content: center;
}
.todo-text { font-size: 0.95rem; line-height: 1.55; }

.disclaimer { font-size: 0.82rem; color: var(--momo-muted); margin-top: 4px; line-height: 1.5; }
.footer-note {
    margin-top: 40px; padding-top: 14px; border-top: 1px solid var(--momo-border);
    font-size: 0.8rem; color: var(--momo-muted); line-height: 1.6;
}

/* ---------- Nút ---------- */
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #A50064 0%, #D82D8B 100%) !important;
    color: #FFFFFF !important; border: none !important; border-radius: 999px !important;
    padding: 0.55rem 1.4rem !important; font-weight: 600 !important;
    box-shadow: 0 4px 12px rgba(216, 45, 139, 0.28); transition: all 0.18s ease;
}
div.stButton > button[kind="primary"]:hover { transform: translateY(-1px); box-shadow: 0 6px 16px rgba(216, 45, 139, 0.4); }
div.stButton > button[kind="primary"] p { color: #FFFFFF !important; }
div.stDownloadButton > button {
    border: 1.5px solid var(--momo-pink) !important; color: var(--momo-dark) !important;
    background-color: #FFFFFF !important; border-radius: 999px !important; font-weight: 600 !important; width: 100%;
}
div.stDownloadButton > button:hover { background-color: #FCE4F1 !important; }
button:focus-visible { outline: 3px solid #F5C2DF !important; outline-offset: 2px; }

div[data-testid="stAlert"], div[data-testid="stDataFrame"] { border-radius: 14px !important; }
div[data-testid="stAlert"] { margin-top: 12px; }
div[data-testid="stExpander"] { border-radius: 12px; border-color: var(--momo-border); background: #FFFFFF; }

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    .howto { flex-direction: column; }
    .bar-row { grid-template-columns: 1fr; gap: 4px; }
    .bar-val { text-align: left; }
    .momo-hero { flex-direction: column; align-items: flex-start; }
}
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


def md(markup: str):
    """Hiển thị HTML. Bỏ thụt đầu dòng để Markdown không biến khối HTML thành code."""
    cleaned = "\n".join(line.strip() for line in markup.strip().splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def section(title: str, sub: str = ""):
    sub_html = f'<div class="sec-sub">{esc(sub)}</div>' if sub else ""
    md(f'<div class="sec"><div class="sec-title">{esc(title)}</div>{sub_html}</div>')


def severity_html(level: str) -> str:
    text = (level or "").casefold()
    if "thấp" in text:
        css = "low"
    elif "trung" in text:
        css = "mid"
    else:
        css = "high"
    return f'<span class="sev {css}">Mức độ {esc(level or "Cao")}</span>'


@st.cache_resource
def get_cached_model():
    return load_model_bundle()


@st.cache_data
def get_default_sample_df(feature_names: list) -> pd.DataFrame:
    """Tạo bộ dữ liệu mẫu từ review_results.json để demo ngay khi mở web."""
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


SCENARIO_DIR = Path("sample_data")
SCENARIO_NAMES = {
    "01_tong_hop": "Tổng hợp đại diện (đủ 5 loại lưu lượng)",
    "02_ddos": "Chỉ DDoS (kèm luồng bình thường)",
    "03_dos_slowhttptest": "Chỉ DoS Slowhttptest",
    "04_portscan": "Chỉ PortScan",
    "05_web_attack_brute_force": "Chỉ Web Brute Force",
    "06_binh_thuong": "Toàn lưu lượng bình thường (kiểm tra báo động nhầm)",
    "07_ti_le_thuc_te": "Tỷ lệ thực tế (tấn công rất hiếm)",
    "08_truong_hop_kho": "Trường hợp khó (mô hình dễ nhầm)",
}


def list_scenarios():
    files = sorted(SCENARIO_DIR.glob("*.csv")) if SCENARIO_DIR.exists() else []
    return {SCENARIO_NAMES.get(f.stem, f.stem.replace("_", " ")): f for f in files}


@st.cache_data
def read_scenario(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


model, feature_names, id_to_label, explainer = get_cached_model()

# --- BANNER ĐẦU TRANG ---
LOGO_SVG = """
<svg width="{size}" height="{size}" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">
<defs><linearGradient id="g{uid}" x1="0%" y1="0%" x2="100%" y2="100%">
<stop offset="0%" stop-color="#D82D8B"/><stop offset="100%" stop-color="#A50064"/></linearGradient></defs>
<rect width="100" height="100" rx="24" fill="url(#g{uid})"/>
<text x="50" y="44" text-anchor="middle" fill="#FFFFFF" font-family="Be Vietnam Pro, Arial, sans-serif" font-weight="800" font-size="33" letter-spacing="-1">mo</text>
<text x="50" y="81" text-anchor="middle" fill="#FFFFFF" font-family="Be Vietnam Pro, Arial, sans-serif" font-weight="800" font-size="33" letter-spacing="-1">mo</text>
</svg>
"""

md(
    f"""
<div class="momo-hero">
{LOGO_SVG.format(size=68, uid="main")}
<div>
<span class="momo-badge">MoMo Tech Day · Vận hành an ninh Fintech</span>
<div class="momo-hero-title">Trợ lý AI phát hiện và giải thích xâm nhập mạng</div>
<p class="momo-hero-sub">Tự động nhận diện lưu lượng mạng đáng ngờ, giải thích bằng tiếng Việt dễ hiểu và gợi ý việc cần làm, để cả người không chuyên IT cũng nắm được tình hình.</p>
</div>
</div>
<div class="howto">
<div class="howto-step"><div class="howto-num">1</div><div><div class="howto-title">Chọn dữ liệu</div><div class="howto-desc">Dùng dữ liệu mẫu có sẵn hoặc tải file CSV ở thanh bên trái.</div></div></div>
<div class="howto-step"><div class="howto-num">2</div><div><div class="howto-title">Chọn một cảnh báo</div><div class="howto-desc">Xem danh sách cảnh báo và chọn dòng muốn điều tra.</div></div></div>
<div class="howto-step"><div class="howto-num">3</div><div><div class="howto-title">Nhờ AI giải thích</div><div class="howto-desc">Bấm nút phân tích để biết chuyện gì xảy ra và nên làm gì.</div></div></div>
</div>
"""
)

# --- THANH BÊN ---
st.sidebar.markdown(
    f"""
<div class="momo-sidebar-brand">
{LOGO_SVG.format(size=40, uid="side")}
<div>
<div style="font-weight:700; color:#A50064; font-size:0.98rem; line-height:1.2;">MoMo AI SOC</div>
<div style="font-size:0.78rem; color:#6B7280;">Hệ thống giám sát an ninh</div>
</div>
</div>
""".replace("\n", " "),
    unsafe_allow_html=True,
)

st.sidebar.header("📂 Dữ liệu lưu lượng")

scenarios = list_scenarios()
if scenarios:
    scenario_name = st.sidebar.selectbox("Chọn kịch bản mẫu", list(scenarios))
    default_df = read_scenario(str(scenarios[scenario_name]))
else:
    scenario_name = "Dữ liệu mẫu"
    default_df = get_default_sample_df(feature_names)

uploaded_file = st.sidebar.file_uploader(
    "Hoặc tải lên file CSV của bạn (sẽ thay thế kịch bản mẫu)", type=["csv"]
)
st.sidebar.download_button(
    label="⬇️ Tải CSV mẫu để thử",
    data=default_df.to_csv(index=False).encode("utf-8"),
    file_name="momo_soc_sample_flows.csv",
    mime="text/csv",
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**5 nhóm lưu lượng hỗ trợ:**\n"
    "- `BENIGN` – bình thường\n"
    "- `DDoS` – dội yêu cầu giả\n"
    "- `DoS Slowhttptest` – làm nghẽn bằng kết nối chậm\n"
    "- `PortScan` – dò quét cổng\n"
    "- `Web Attack Brute Force` – dò mật khẩu web"
)

# --- ĐỌC DỮ LIỆU ---
if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        st.success(f"Đã tải lên `{uploaded_file.name}` ({len(raw_df):,} dòng).")
    except Exception as e:
        st.error(f"Không đọc được file CSV: {e}. Hãy kiểm tra định dạng hoặc dùng file mẫu ở thanh bên trái.")
        st.stop()
    source_id = f"{uploaded_file.name}:{uploaded_file.size}"
else:
    raw_df = default_df
    source_id = f"scenario:{scenario_name}"
    st.info(
        f"Đang xem kịch bản: **{scenario_name}** ({len(raw_df):,} luồng). "
        "Bạn có thể đổi kịch bản hoặc tải file CSV của mình ở thanh bên trái."
    )

# Nếu file có cột true_label (nhãn thật), tách ra để đối chiếu sau khi dự đoán
truth = None
if "true_label" in raw_df.columns:
    truth = raw_df["true_label"].astype(str)
    raw_df = raw_df.drop(columns=["true_label"])

# --- PHÂN LOẠI ---
try:
    results_df = predict_batch(raw_df, model, feature_names, id_to_label)
except ValueError as err:
    st.error(str(err))
    st.stop()

alerts_df = results_df[results_df["label"] != "BENIGN"].copy()
baseline = load_benign_baseline(results_df, raw_df, feature_names)

# --- 1. THỐNG KÊ TỔNG QUAN ---
section("Tổng quan lưu lượng và cảnh báo", "Hệ thống đã kiểm tra từng luồng mạng và gắn nhãn bình thường hoặc đáng ngờ.")
total = len(results_df)
n_alerts = len(alerts_df)
ratio = (n_alerts / total * 100) if total > 0 else 0
md(
    f"""
<div class="kpi-grid">
<div class="kpi"><div class="kpi-label">Tổng số luồng mạng</div><div class="kpi-value">{total:,}</div><div class="kpi-sub">đã được kiểm tra</div></div>
<div class="kpi ok"><div class="kpi-label">Luồng bình thường</div><div class="kpi-value">{total - n_alerts:,}</div><div class="kpi-sub">không có dấu hiệu bất thường</div></div>
<div class="kpi warn"><div class="kpi-label">Cảnh báo xâm nhập</div><div class="kpi-value">{n_alerts:,}</div><div class="kpi-sub">cần người vận hành xem xét</div></div>
<div class="kpi"><div class="kpi-label">Tỷ lệ tấn công</div><div class="kpi-value">{ratio:.1f}%</div><div class="kpi-sub">trên tổng số luồng</div></div>
</div>
"""
)

if truth is not None:
    pred = results_df["label"]
    truth = truth.loc[pred.index]
    is_attack = truth != "BENIGN"
    missed = int((is_attack & (pred == "BENIGN")).sum())
    false_alarm = int((~is_attack & (pred != "BENIGN")).sum())
    wrong_type = int((is_attack & (pred != "BENIGN") & (pred != truth)).sum())
    match = float((pred == truth).mean() * 100)
    section(
        "Đối chiếu với nhãn thật",
        "File này có nhãn thật nên hệ thống so kết quả dự đoán với đáp án.",
    )
    md(
        f"""
<div class="kpi-grid">
<div class="kpi ok"><div class="kpi-label">Dự đoán khớp nhãn thật</div><div class="kpi-value">{match:.1f}%</div><div class="kpi-sub">{int((pred == truth).sum()):,} / {len(pred):,} luồng</div></div>
<div class="kpi warn"><div class="kpi-label">Bỏ sót tấn công</div><div class="kpi-value">{missed:,}</div><div class="kpi-sub">tấn công bị gọi là bình thường</div></div>
<div class="kpi warn"><div class="kpi-label">Báo động nhầm</div><div class="kpi-value">{false_alarm:,}</div><div class="kpi-sub">bình thường bị gọi là tấn công</div></div>
<div class="kpi"><div class="kpi-label">Nhầm loại tấn công</div><div class="kpi-value">{wrong_type:,}</div><div class="kpi-sub">đúng là tấn công nhưng sai loại</div></div>
</div>
"""
    )
    with st.expander("Xem bảng đối chiếu chi tiết (hàng: nhãn thật, cột: dự đoán)"):
        st.dataframe(pd.crosstab(truth, pred, rownames=["Nhãn thật"], colnames=["Dự đoán"]), width="stretch")
        st.caption(
            "Tỷ lệ khớp chỉ để tham khảo nhanh. Báo cáo chính thức dùng macro-F1 và recall từng loại "
            "trên tập test đầy đủ, vì lưu lượng bình thường chiếm đa số trong dữ liệu thật."
        )

if not alerts_df.empty:
    counts = alerts_df["label"].value_counts()
    top = counts.max()
    bar_rows = ""
    for name, count in counts.items():
        color = ATTACK_COLORS.get(name, "#D82D8B")
        bar_rows += (
            f'<div class="bar-row"><div class="bar-label">{esc(LABEL_VI.get(name, name))}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{count / top * 100:.1f}%;background:{color}"></div></div>'
            f'<div class="bar-val">{count:,} <span>({count / n_alerts * 100:.0f}%)</span></div></div>'
        )
    md(f'<div class="bars">{bar_rows}</div>')

# --- 2. DANH SÁCH CẢNH BÁO ---
section("Danh sách cảnh báo", "Lọc theo loại tấn công, sau đó chọn một dòng ở phần điều tra bên dưới.")
if alerts_df.empty:
    st.success("Hệ thống an toàn: không phát hiện luồng lưu lượng tấn công nào.")
else:
    filter_labels = st.multiselect(
        "Lọc theo loại tấn công:",
        options=sorted(alerts_df["label"].unique()),
        default=sorted(alerts_df["label"].unique()),
    )
    filtered_alerts = alerts_df[alerts_df["label"].isin(filter_labels)]
    top_feat_cols = [c for c in feature_names[:5] if c in filtered_alerts.columns]

    table_df = filtered_alerts[["label", "probability"] + top_feat_cols].copy()
    table_df.insert(
        1,
        "muc_do",
        table_df["label"].map(lambda x: PLAYBOOKS.get(x, {}).get("muc_do_nghiem_trong", "Cao")),
    )
    table_df["probability"] = table_df["probability"] * 100

    col_cfg = {
        "label": st.column_config.TextColumn("Loại tấn công"),
        "muc_do": st.column_config.TextColumn("Mức độ"),
        "probability": st.column_config.ProgressColumn(
            "Độ tin cậy", format="%.1f%%", min_value=0.0, max_value=100.0
        ),
    }
    for col in top_feat_cols:
        col_cfg[col] = st.column_config.NumberColumn(col, format="%.2f")

    st.dataframe(table_df, column_config=col_cfg, width="stretch")

    # --- 3. ĐIỀU TRA CHI TIẾT ---
    section("Điều tra chi tiết và gợi ý xử lý", "Chọn một cảnh báo, rồi để trợ lý AI giải thích bằng ngôn ngữ dễ hiểu.")

    def _mark(idx, label):
        if truth is None:
            return ""
        return " · ✓ đúng" if truth.get(idx) == label else f" · ✗ thật là {truth.get(idx)}"

    alert_options = {
        idx: f"Dòng #{idx} · {LABEL_VI.get(row['label'], row['label'])} · tin cậy {row['probability']:.0%}{_mark(idx, row['label'])}"
        for idx, row in filtered_alerts.iterrows()
    }

    if alert_options:
        pick_col, mode_col = st.columns([2.2, 1])
        with pick_col:
            selected_idx = st.selectbox(
                "Chọn cảnh báo cần điều tra:",
                options=list(alert_options.keys()),
                format_func=lambda x: alert_options[x],
            )
        with mode_col:
            expert = st.toggle(
                "Chế độ chuyên sâu",
                value=False,
                help="Bật nếu bạn là kỹ sư an ninh mạng: giải thích sẽ dùng thuật ngữ và số liệu kỹ thuật.",
            )
        mode = "chuyen_sau" if expert else "de_hieu"

        if "ai_explanations" not in st.session_state:
            st.session_state.ai_explanations = {}
        cache_key = (source_id, selected_idx, mode)

        if st.button("🤖 Phân tích và giải thích bằng AI", type="primary"):
            if cache_key not in st.session_state.ai_explanations:
                with st.spinner("Đang phân tích luồng mạng và soạn giải thích..."):
                    payload = build_prediction_payload(
                        raw_df.loc[selected_idx], model, feature_names, id_to_label, explainer
                    )
                    reasons = build_reasons(payload["top_features"], baseline)
                    explanation = explain_alert(
                        {**payload, "reasons": reasons, "mode": mode}
                    )
                    st.session_state.ai_explanations[cache_key] = (payload, reasons, explanation)

        if cache_key in st.session_state.ai_explanations:
            payload, reasons, explanation = st.session_state.ai_explanations[cache_key]
            label = payload["label"]
            level = explanation.get("muc_do", "Cao")

            md(
                f"""
<div class="case-head">
{severity_html(level)}
<div class="case-title">{esc(LABEL_VI.get(label, label))}</div>
<div class="case-meta">Dòng #{esc(str(selected_idx))} · độ tin cậy {payload['probability']:.1%}</div>
</div>
"""
            )

            col_left, col_right = st.columns([1, 1.35], gap="large")

            with col_left:
                md(
                    """
<div class="panel-title">Bằng chứng từ dữ liệu</div>
<div class="panel-sub">Những dấu hiệu khiến hệ thống nghi ngờ, xếp theo mức ảnh hưởng.</div>
"""
                )
                cards = ""
                for r in reasons:
                    cmp_html = (
                        f'<div class="reason-cmp">Luồng này <b>{esc(r["so_sanh"])}</b>.</div>'
                        if r["so_sanh"]
                        else ""
                    )
                    cards += (
                        f'<div class="reason"><div class="reason-top">'
                        f'<span class="reason-name">{esc(r["ten"])}</span>'
                        f'<span class="reason-pct">{r["ty_le"]}% ảnh hưởng</span></div>'
                        f'<div class="reason-track"><div class="reason-fill" style="width:{r["ty_le"]}%"></div></div>'
                        f'{cmp_html}<div class="reason-why">{esc(r["y_nghia"])}</div></div>'
                    )
                md(cards)

                with st.expander("Xem số liệu kỹ thuật (SHAP)"):
                    st.caption(
                        "SHAP đo mức mỗi đặc trưng đẩy mô hình về phía kết luận này. "
                        "Số càng lớn, đặc trưng càng quan trọng với cảnh báo."
                    )
                    shap_df = pd.DataFrame(payload["top_features"])[
                        ["feature", "value", "shap_value"]
                    ]
                    st.dataframe(shap_df, width="stretch", hide_index=True)

            with col_right:
                if explanation.get("tom_tat"):
                    vi_du = explanation.get("vi_du_doi_thuong") or LAY_DESCRIPTIONS.get(label, "")
                    md(
                        f"""
<div class="ai-hero">
<div class="ai-headline">{esc(explanation["tom_tat"])}</div>
<div class="ai-analogy">💡 {esc(vi_du)}</div>
</div>
"""
                    )
                else:
                    md(
                        f'<div class="ai-block"><div class="ai-block-title">Giải thích</div>'
                        f'<div class="todo-text">{esc(explanation.get("giai_thich", ""))}</div></div>'
                    )

                vi_sao = explanation.get("vi_sao_nghi_ngo", [])
                if vi_sao:
                    items = "".join(f"<li>{esc(x)}</li>" for x in vi_sao)
                    md(
                        f'<div class="ai-block"><div class="ai-block-title">Vì sao hệ thống nghi ngờ?</div><ul>{items}</ul></div>'
                    )

                if explanation.get("anh_huong"):
                    md(
                        f'<div class="ai-block ai-impact"><div class="ai-block-title">Nếu không xử lý</div>'
                        f'<div class="todo-text">{esc(explanation["anh_huong"])}</div></div>'
                    )

                steps = explanation.get("viec_can_lam") or explanation.get("goi_y_xu_ly", [])
                if steps:
                    todo = "".join(
                        f'<div class="todo"><div class="todo-num">{i}</div><div class="todo-text">{esc(step)}</div></div>'
                        for i, step in enumerate(steps, start=1)
                    )
                    md(
                        f'<div class="ai-block"><div class="ai-block-title">Việc cần làm</div>{todo}</div>'
                    )

                if explanation.get("nguon") == "llm":
                    note = "✅ Giải thích do trợ lý AI soạn dựa trên playbook chuẩn của đội SOC."
                else:
                    note = "ℹ️ Đang dùng playbook chuẩn dự phòng (chưa kết nối được trợ lý AI hoặc hết hạn mức)."
                md(
                    f'<div class="disclaimer">{note}<br>AI chỉ giải thích, loại tấn công do mô hình Random Forest quyết định. '
                    "Mọi gợi ý cần người vận hành xác minh trước khi thực hiện.</div>"
                )

md(
    """
<div class="footer-note">
Dữ liệu huấn luyện: CIC-IDS2017 (Canadian Institute for Cybersecurity, University of New Brunswick), là dữ liệu mô phỏng trong phòng thí nghiệm nên kết quả trên mạng thực tế có thể khác.<br>
Hệ thống không thu thập hay gửi địa chỉ IP và thời gian tuyệt đối cho AI.
</div>
"""
)
