"""Dịch tên đặc trưng, giá trị SHAP và nhãn tấn công sang ngôn ngữ dễ hiểu.

Module này chỉ xử lý cách trình bày; nhãn dự đoán vẫn do mô hình Random Forest quyết định.
Muốn thêm đặc trưng mới: thêm một dòng vào FEATURE_INFO (khóa là tên cột trong feature_order.json).
"""

import json
import math
from pathlib import Path

# Tên gọi ngắn gọn bằng tiếng Việt cho từng nhãn
LABEL_VI = {
    "BENIGN": "Lưu lượng bình thường",
    "DDoS": "Dội yêu cầu giả hàng loạt (DDoS)",
    "DoS Slowhttptest": "Làm nghẽn bằng kết nối chậm (Slowhttptest)",
    "PortScan": "Dò quét cổng hệ thống (PortScan)",
    "Web Attack Brute Force": "Dò mật khẩu trang web (Brute Force)",
}

# Ví dụ đời thường cho từng loại tấn công
LAY_DESCRIPTIONS = {
    "BENIGN": "giống khách hàng bình thường đang dùng dịch vụ",
    "DDoS": "như hàng nghìn người cùng chen vào một quầy giao dịch khiến khách thật không vào được",
    "DoS Slowhttptest": "như vài người đứng giữ quầy giao dịch thật lâu, cố tình nói chậm để khách khác không được phục vụ",
    "PortScan": "như kẻ gian đi dọc dãy phố, thử từng cánh cửa xem cửa nào quên khóa",
    "Web Attack Brute Force": "như kẻ gian thử hàng loạt mật khẩu cho tới khi mở được tài khoản",
}

_GENERIC_MEANING = (
    "Chỉ số kỹ thuật của luồng mạng mà mô hình dùng để phân biệt tấn công với lưu lượng bình thường."
)

# khóa -> (tên dễ hiểu, ý nghĩa một câu)
FEATURE_INFO = {
    "Fwd Packet Length Mean": (
        "Kích thước trung bình mỗi gói tin gửi đi",
        "Tấn công hàng loạt thường dùng các gói tin rất nhỏ và giống nhau.",
    ),
    "Fwd Packet Length Max": (
        "Kích thước gói tin gửi đi lớn nhất",
        "Nếu gói lớn nhất cũng rất nhỏ, luồng này có thể chỉ để 'gõ cửa' chứ không phải trao đổi thật.",
    ),
    "Fwd Packet Length Min": (
        "Kích thước gói tin gửi đi nhỏ nhất",
        "Gói tin quá nhỏ hoặc rỗng thường gặp khi dò quét hệ thống.",
    ),
    "Fwd IAT Std": (
        "Độ thất thường của nhịp gửi gói tin đi",
        "Cho biết nhịp gửi gói tin đều hay thất thường.",
    ),
    "Packet Length Max": (
        "Kích thước gói tin lớn nhất trong toàn luồng",
        "Cho biết luồng này có gói tin lớn hay chỉ toàn gói nhỏ.",
    ),
    "Fwd Packet Length Std": (
        "Độ chênh lệch kích thước giữa các gói tin gửi đi",
        "Công cụ tấn công tự động thường gửi các gói rất đồng đều.",
    ),
    "Fwd Packets Length Total": (
        "Tổng dung lượng dữ liệu gửi đi",
        "Dung lượng rất ít cho thấy luồng này chưa trao đổi nội dung thật.",
    ),
    "Fwd Seg Size Min": (
        "Kích thước đoạn dữ liệu gửi đi nhỏ nhất",
        "Là dấu vân tay của phần mềm gửi gói tin; kẻ tấn công thường dùng công cụ có giá trị đặc trưng.",
    ),
    "Bwd Packet Length Max": (
        "Kích thước gói tin phản hồi lớn nhất",
        "Hệ thống bị tấn công thường chỉ trả lời rất ít hoặc không trả lời.",
    ),
    "Bwd Packet Length Mean": (
        "Kích thước trung bình gói tin phản hồi",
        "Phản hồi nhỏ bất thường nghĩa là phía bên kia không nhận được yêu cầu hợp lệ.",
    ),
    "Bwd Packets Length Total": (
        "Tổng dung lượng dữ liệu phản hồi",
        "Phản hồi quá ít so với yêu cầu gửi đến là dấu hiệu đáng ngờ.",
    ),
    "Packet Length Mean": (
        "Kích thước trung bình mọi gói tin trong luồng",
        "Kích thước gói lệch khỏi mức quen thuộc có thể là dấu hiệu công cụ tấn công.",
    ),
    "Packet Length Std": (
        "Độ chênh lệch kích thước giữa các gói tin",
        "Rất đồng đều hoặc rất thất thường đều có thể là do phần mềm tự động.",
    ),
    "Packet Length Variance": (
        "Mức dao động kích thước gói tin",
        "Mức dao động bất thường cho thấy lưu lượng không giống người dùng thật.",
    ),
    "Packet Length Min": (
        "Kích thước gói tin nhỏ nhất",
        "Gói tin quá nhỏ thường gặp khi dò quét hoặc gửi yêu cầu giả.",
    ),
    "Avg Packet Size": (
        "Kích thước gói tin trung bình",
        "Khác xa mức thường thấy là dấu hiệu lưu lượng không tự nhiên.",
    ),
    "Avg Fwd Segment Size": (
        "Kích thước trung bình đoạn dữ liệu gửi đi",
        "Giá trị bất thường gợi ý lưu lượng do công cụ tự động tạo ra.",
    ),
    "Avg Bwd Segment Size": (
        "Kích thước trung bình đoạn dữ liệu phản hồi",
        "Giá trị bất thường gợi ý phía nhận không xử lý yêu cầu như bình thường.",
    ),
    "Flow Packets/s": (
        "Tốc độ gửi gói tin",
        "Tốc độ quá cao nghĩa là hệ thống có thể đang bị 'dội bom' yêu cầu.",
    ),
    "Flow Bytes/s": (
        "Lượng dữ liệu truyền mỗi giây",
        "Lượng dữ liệu tăng vọt trong thời gian ngắn là dấu hiệu tấn công làm quá tải.",
    ),
    "Fwd Packets/s": (
        "Tốc độ gửi gói tin đi",
        "Gửi quá nhanh vượt xa nhịp của người dùng thật.",
    ),
    "Bwd Packets/s": (
        "Tốc độ nhận gói tin phản hồi",
        "Phản hồi quá chậm so với lượng yêu cầu cho thấy hệ thống đang bị dồn ép.",
    ),
    "Flow Duration": (
        "Thời gian kéo dài của kết nối",
        "Kết nối kéo dài hoặc quá ngắn bất thường đều có thể là cách chiếm tài nguyên hay dò quét.",
    ),
    "Total Fwd Packets": (
        "Tổng số gói tin gửi đi",
        "Số gói quá nhiều hoặc quá ít so với bình thường đều đáng ngờ.",
    ),
    "Total Backward Packets": (
        "Tổng số gói tin phản hồi",
        "Phản hồi ít bất thường cho thấy yêu cầu không được xử lý như thường.",
    ),
    "Flow IAT Mean": (
        "Khoảng cách trung bình giữa hai gói tin",
        "Khoảng cách quá đều và quá ngắn là dấu hiệu máy tự động gửi liên tục.",
    ),
    "Flow IAT Max": (
        "Khoảng nghỉ dài nhất giữa hai gói tin",
        "Khoảng nghỉ rất dài xen giữa các gói nhỏ là cách làm nghẽn dịch vụ chậm.",
    ),
    "Flow IAT Std": (
        "Độ thất thường của nhịp gửi gói tin",
        "Nhịp gửi quá đều thường là do phần mềm tự động.",
    ),
    "Fwd IAT Total": (
        "Tổng thời gian giữa các gói tin gửi đi",
        "Phản ánh nhịp độ gửi yêu cầu của phía bên ngoài.",
    ),
    "Fwd IAT Mean": (
        "Khoảng cách trung bình giữa các gói gửi đi",
        "Khoảng cách bất thường cho thấy nhịp gửi không giống người dùng thật.",
    ),
    "Fwd IAT Max": (
        "Khoảng nghỉ dài nhất giữa các gói gửi đi",
        "Kết nối giữ lâu nhưng gửi rất chậm là dấu hiệu làm nghẽn dịch vụ.",
    ),
    "Init Fwd Win Bytes": (
        "Dung lượng bộ đệm bên gửi khi bắt đầu kết nối",
        "Mỗi công cụ tấn công thường đặt giá trị này cố định, nên đây là dấu vân tay rất rõ.",
    ),
    "Init Bwd Win Bytes": (
        "Dung lượng bộ đệm bên nhận khi bắt đầu kết nối",
        "Giá trị này tiết lộ cách hệ thống đích phản ứng với yêu cầu.",
    ),
    "Fwd Header Length": (
        "Tổng dung lượng phần đầu gói tin gửi đi",
        "Phần đầu lớn so với nội dung cho thấy gói tin gần như rỗng.",
    ),
    "Bwd Header Length": (
        "Tổng dung lượng phần đầu gói tin phản hồi",
        "Phản ánh mức độ phản hồi của hệ thống đích.",
    ),
    "Fwd Act Data Packets": (
        "Số gói tin gửi đi có mang nội dung thật",
        "Rất ít gói có nội dung nghĩa là phần lớn chỉ để 'gõ cửa'.",
    ),
    "Subflow Fwd Bytes": (
        "Dung lượng gửi đi trong một đoạn kết nối",
        "Dung lượng nhỏ bất thường trong mỗi đoạn gợi ý hành vi tự động.",
    ),
    "Down/Up Ratio": (
        "Tỷ lệ dữ liệu tải xuống so với tải lên",
        "Tỷ lệ lệch hẳn một phía là dấu hiệu lưu lượng không tự nhiên.",
    ),
    "Idle Mean": (
        "Thời gian nghỉ trung bình giữa các đợt hoạt động",
        "Nghỉ rất lâu rồi gửi dồn là cách tấn công chậm để tránh bị phát hiện.",
    ),
    "Idle Max": (
        "Khoảng nghỉ dài nhất của kết nối",
        "Giữ kết nối lâu mà không làm gì là dấu hiệu chiếm tài nguyên.",
    ),
    "Active Mean": (
        "Thời gian hoạt động trung bình mỗi đợt",
        "Đợt hoạt động quá ngắn hoặc quá đều là dấu hiệu máy tự động.",
    ),
    "SYN Flag Count": (
        "Số lần mở kết nối mới",
        "Mở rất nhiều kết nối mới trong thời gian ngắn thường gặp khi dò quét hoặc dội yêu cầu.",
    ),
    "ACK Flag Count": (
        "Số lần xác nhận đã nhận gói tin",
        "Thiếu xác nhận cho thấy kết nối không hoàn tất như bình thường.",
    ),
    "PSH Flag Count": (
        "Số lần yêu cầu xử lý dữ liệu ngay",
        "Giá trị bất thường phản ánh cách công cụ gửi dữ liệu.",
    ),
    "RST Flag Count": (
        "Số lần kết nối bị ngắt đột ngột",
        "Nhiều kết nối bị ngắt đột ngột thường gặp khi dò quét cổng.",
    ),
    "FIN Flag Count": (
        "Số lần kết thúc kết nối đúng cách",
        "Thiếu bước kết thúc cho thấy kết nối không diễn ra tự nhiên.",
    ),
}

# Giải nghĩa phụ thuộc hướng lệch so với mức bình thường (cao/thap).
# Nhờ vậy câu giải nghĩa không bao giờ mâu thuẫn với dòng "cao gấp/thấp hơn X lần".
DIRECTIONAL = {
    "flow packets/s": {
        "cao": "Tốc độ gửi gói tin rất nhanh, thường gặp khi hệ thống bị dội yêu cầu hàng loạt.",
        "thap": "Tốc độ rất chậm so với bình thường, có thể gặp ở kiểu tấn công giữ kết nối chậm hoặc thử từng lượt.",
    },
    "fwd packets/s": {
        "cao": "Bên ngoài gửi gói tin nhanh hơn hẳn người dùng thật.",
        "thap": "Bên ngoài gửi gói tin rất chậm, có thể là kiểu tấn công cố tình gửi chậm.",
    },
    "bwd packets/s": {
        "cao": "Hệ thống đích phản hồi dồn dập hơn bình thường vì phải xử lý nhiều yêu cầu.",
        "thap": "Hệ thống đích phản hồi rất ít, gần như không trả lời hoặc trả lời chậm.",
    },
    "flow bytes/s": {
        "cao": "Lượng dữ liệu mỗi giây tăng vọt, thường gặp khi hệ thống bị làm quá tải.",
        "thap": "Lượng dữ liệu mỗi giây rất thấp, thường gặp ở kiểu tấn công gửi ít nhưng giữ kết nối.",
    },
    "flow iat mean": {
        "cao": "Các gói tin cách nhau rất lâu, thường gặp ở kiểu tấn công cố tình gửi chậm để giữ kết nối.",
        "thap": "Các gói tin dồn dập, cách nhau rất ngắn, là dấu hiệu máy tự động gửi liên tục.",
    },
    "flow iat max": {
        "cao": "Có khoảng nghỉ rất dài giữa các gói tin, thường gặp khi kẻ tấn công giữ kết nối mở.",
        "thap": "Không có khoảng nghỉ dài, luồng diễn ra liên tục.",
    },
    "fwd iat std": {
        "cao": "Nhịp gửi gói tin rất thất thường: lúc dồn dập, lúc nghỉ rất lâu.",
        "thap": "Nhịp gửi gói tin rất đều, giống phần mềm tự động.",
    },
    "packet length mean": {
        "cao": "Gói tin lớn hơn bình thường, luồng này truyền nhiều dữ liệu hơn mức thường thấy.",
        "thap": "Gói tin rất nhỏ so với bình thường, nhiều khi chỉ để 'gõ cửa' chứ không trao đổi nội dung thật.",
    },
    "packet length max": {
        "cao": "Có gói tin rất lớn so với bình thường.",
        "thap": "Ngay cả gói lớn nhất cũng nhỏ, luồng này gần như không mang nội dung thật.",
    },
    "fwd packet length mean": {
        "cao": "Mỗi gói gửi đi lớn hơn bình thường, có thể đang đẩy nhiều dữ liệu.",
        "thap": "Gói gửi đi rất nhỏ, kiểu thường dùng khi gửi hàng loạt yêu cầu hoặc dò quét.",
    },
    "fwd packet length max": {
        "cao": "Có gói gửi đi rất lớn so với bình thường.",
        "thap": "Ngay cả gói gửi đi lớn nhất cũng nhỏ, luồng này chủ yếu để 'gõ cửa'.",
    },
    "fwd packets length total": {
        "cao": "Tổng dữ liệu gửi đi nhiều hơn hẳn bình thường.",
        "thap": "Tổng dữ liệu gửi đi rất ít, luồng này chưa trao đổi nội dung thật.",
    },
    "total fwd packets": {
        "cao": "Số gói tin gửi đi nhiều hơn hẳn bình thường.",
        "thap": "Số gói tin gửi đi rất ít, thường gặp khi chỉ dò thử.",
    },
    "flow duration": {
        "cao": "Kết nối kéo dài hơn bình thường, có thể là cách chiếm giữ tài nguyên.",
        "thap": "Kết nối rất ngắn, thường gặp khi dò quét nhanh.",
    },
    "init fwd win bytes": {
        "cao": "Mỗi công cụ thường đặt giá trị này cố định, nên giá trị lệch là dấu vân tay của công cụ tấn công.",
        "thap": "Mỗi công cụ thường đặt giá trị này cố định, nên giá trị lệch là dấu vân tay của công cụ tấn công.",
    },
    "fwd seg size min": {
        "cao": "Là dấu vân tay của phần mềm gửi gói tin, và giá trị này khác với lưu lượng bình thường.",
        "thap": "Là dấu vân tay của phần mềm gửi gói tin, và giá trị này khác với lưu lượng bình thường.",
    },
}

_FEATURE_LOOKUP = {name.casefold().strip(): value for name, value in FEATURE_INFO.items()}


def friendly_name(feature):
    info = _FEATURE_LOOKUP.get(str(feature).casefold().strip())
    return info[0] if info else str(feature)


def feature_meaning(feature, direction=None):
    """Câu giải nghĩa phù hợp với hướng lệch (cao/thap/gan) so với mức bình thường."""
    variants = DIRECTIONAL.get(str(feature).casefold().strip())
    if direction in ("cao", "thap"):
        if variants and direction in variants:
            return variants[direction]
        return "Chỉ số này lệch khỏi mức bình thường và là một trong những tín hiệu mô hình dựa vào."
    if direction == "gan":
        return "Chỉ số này gần mức bình thường nhưng vẫn góp phần vào kết luận của mô hình."
    return _GENERIC_MEANING


def confidence_words(probability):
    """Đổi xác suất thành lời để người không chuyên không phải đọc số thập phân."""
    if probability >= 0.95:
        return "rất chắc chắn"
    if probability >= 0.8:
        return "khá chắc chắn"
    return "cần kiểm tra thêm"


def _fmt_ratio(ratio):
    return f"{ratio:.0f}" if ratio >= 10 else f"{ratio:.1f}".replace(".", ",")


def compare_to_baseline(value, baseline):
    """So sánh giá trị của luồng với mức bình thường (trung vị của luồng BENIGN)."""
    if baseline is None:
        return ""
    try:
        value = float(value)
        baseline = float(baseline)
    except (TypeError, ValueError):
        return ""
    if not (math.isfinite(value) and math.isfinite(baseline)):
        return ""
    if baseline == 0:
        return "cao hơn hẳn mức bình thường" if value > 0 else "gần với mức bình thường"
    ratio = value / baseline
    if ratio >= 1.5:
        return f"cao gấp {_fmt_ratio(ratio)} lần mức bình thường"
    if 0 <= ratio <= 0.67:
        if ratio == 0:
            return "gần như bằng 0, thấp hơn hẳn mức bình thường"
        return f"thấp hơn {_fmt_ratio(1 / ratio)} lần mức bình thường"
    return "gần với mức bình thường"


def direction_of(value, baseline):
    """'cao' / 'thap' / 'gan' so với mức bình thường; None nếu không có mốc."""
    try:
        value, baseline = float(value), float(baseline)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(value) and math.isfinite(baseline)):
        return None
    if baseline == 0:
        return "cao" if value > 0 else "gan"
    ratio = value / baseline
    if ratio >= 1.5:
        return "cao"
    if 0 <= ratio <= 0.67:
        return "thap"
    return "gan"


def load_benign_baseline(results_df, raw_df, feature_names):
    """Mức 'bình thường' lấy từ các luồng BENIGN trong dữ liệu đang xem.

    Nếu có quá ít luồng BENIGN thì dùng processed/models/benign_median.json (nếu có).
    """
    columns = [c for c in feature_names if c in raw_df.columns]
    benign_index = results_df.index[results_df["label"] == "BENIGN"]
    if len(benign_index) >= 5 and columns:
        return raw_df.loc[benign_index, columns].median().to_dict()
    fallback = Path("processed/models/benign_median.json")
    if fallback.exists():
        try:
            return json.loads(fallback.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    return None


def build_reasons(top_features, baseline=None):
    """Biến top-5 SHAP thành các 'lý do' dễ hiểu kèm tỷ lệ đóng góp (%)."""
    weights = []
    for item in top_features:
        raw = item.get("shap_value", item.get("importance", 0))
        try:
            weights.append(abs(float(raw)))
        except (TypeError, ValueError):
            weights.append(0.0)
    total = sum(weights) or 1.0
    reasons = []
    for item, weight in zip(top_features, weights):
        name = item["feature"]
        base = baseline.get(name) if isinstance(baseline, dict) else None
        reasons.append(
            {
                "ten": friendly_name(name),
                "so_sanh": compare_to_baseline(item.get("value"), base),
                "y_nghia": feature_meaning(name, direction_of(item.get("value"), base) if base is not None else None),
                "ty_le": round(100 * weight / total),
            }
        )
    return reasons
