"""Gọi LLM để giải thích cảnh báo bằng ngôn ngữ dễ hiểu; luôn có playbook dự phòng."""

import copy
import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from alert_assistant.feature_info import (
    LAY_DESCRIPTIONS,
    LABEL_VI,
    confidence_words,
    feature_meaning,
    friendly_name,
)


LOGGER = logging.getLogger(__name__)
PLAYBOOK_PATH = Path(__file__).with_name("playbooks.json")
with PLAYBOOK_PATH.open(encoding="utf-8") as file:
    PLAYBOOKS = json.load(file)

_CACHE = {}
_REQUIRED_OUTPUT_KEYS = {
    "tom_tat",
    "vi_du_doi_thuong",
    "vi_sao_nghi_ngo",
    "anh_huong",
    "viec_can_lam",
}
MODES = {"de_hieu", "chuyen_sau"}
DEFAULT_MODE = "de_hieu"

MAX_ATTEMPTS = 4  # 1 lần gọi + tối đa 3 lần thử lại
BASE_WAIT_SECONDS = 10  # chờ 10s, 20s, 40s (tối đa MAX_WAIT_SECONDS)
MAX_WAIT_SECONDS = 60
RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


class LLMConfigurationError(RuntimeError):
    """Thiếu cấu hình endpoint hoặc tên model."""


class LLMResponseError(ValueError):
    """Phản hồi LLM không đúng JSON/schema mong đợi."""


def clear_cache():
    """Xóa cache trong tiến trình hiện tại (hữu ích cho kiểm thử)."""
    _CACHE.clear()


def _json_scalar(value, field_name):
    if hasattr(value, "item"):
        value = value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field_name} phải là số hữu hạn.")
        return value
    raise TypeError(f"{field_name} phải là giá trị JSON đơn giản.")


def _numeric_value(value, field_name):
    value = _json_scalar(value, field_name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} phải là số.")
    return value


def _normalize_reasons(raw_reasons):
    """Chỉ giữ các trường chữ/số đơn giản, cắt ngắn để không phình prompt."""
    if not isinstance(raw_reasons, list):
        return []
    reasons = []
    for item in raw_reasons[:5]:
        if not isinstance(item, dict):
            continue
        reason = {}
        for key in ("ten", "so_sanh", "y_nghia"):
            value = item.get(key, "")
            reason[key] = value[:200] if isinstance(value, str) else ""
        try:
            reason["ty_le"] = int(item.get("ty_le", 0))
        except (TypeError, ValueError):
            reason["ty_le"] = 0
        reasons.append(reason)
    return reasons


def _normalize_prediction(prediction):
    if not isinstance(prediction, dict):
        raise TypeError("prediction phải là dict.")

    label = prediction.get("label")
    if not isinstance(label, str) or label not in PLAYBOOKS:
        raise ValueError(f"Nhãn không có playbook: {label!r}")

    try:
        probability = float(prediction["probability"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("prediction cần probability dạng số từ 0 đến 1.") from error
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("probability phải nằm trong khoảng 0 đến 1.")

    raw_features = prediction.get("top_features")
    if not isinstance(raw_features, list) or not 3 <= len(raw_features) <= 5:
        raise ValueError("top_features phải có từ 3 đến 5 phần tử.")
    top_features = []
    for item in raw_features[:5]:
        if not isinstance(item, dict) or not isinstance(item.get("feature"), str):
            raise ValueError("Mỗi top_feature cần có tên feature.")
        if "value" not in item:
            raise ValueError(f"Thiếu giá trị cho feature {item['feature']!r}.")
        feature = {
            "feature": item["feature"],
            "value": _numeric_value(item["value"], "top_features.value"),
        }
        for key in ("shap_value", "importance"):
            if key in item:
                feature[key] = _numeric_value(item[key], key)
        top_features.append(feature)

    metrics = prediction.get("flow_metrics", {})
    if not isinstance(metrics, dict):
        raise ValueError("flow_metrics phải là dict.")
    flow_metrics = {}
    for key, value in metrics.items():
        name = str(key)
        normalized_name = name.casefold().replace("_", " ").replace("-", " ")
        sensitive_fields = {"ip", "ipv4", "ipv6", "timestamp", "datetime", "date"}
        if (
            sensitive_fields.intersection(normalized_name.split())
            or "source address" in normalized_name
            or "destination address" in normalized_name
        ):
            raise ValueError(f"Không gửi trường định danh/thời gian tuyệt đối: {name!r}.")
        flow_metrics[name] = _numeric_value(value, f"flow_metrics[{name!r}]")

    mode = prediction.get("mode", DEFAULT_MODE)
    if mode not in MODES:
        mode = DEFAULT_MODE

    return {
        "label": label,
        "probability": probability,
        "top_features": top_features,
        "flow_metrics": flow_metrics,
        "reasons": _normalize_reasons(prediction.get("reasons")),
        "mode": mode,
    }


def _cache_key(prediction):
    cache_data = {
        "prediction": prediction,
        "endpoint": os.environ.get("LLM_BASE_URL", ""),
        "model": os.environ.get("LLM_MODEL", ""),
    }
    canonical = json.dumps(
        cache_data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _reasons_or_default(prediction):
    """Nếu app chưa dịch SHAP thì tự dịch tạm, không đưa tên cột thô cho chế độ dễ hiểu."""
    if prediction["reasons"]:
        return prediction["reasons"]
    return [
        {
            "ten": friendly_name(item["feature"]),
            "so_sanh": "",
            "y_nghia": feature_meaning(item["feature"]),
            "ty_le": 0,
        }
        for item in prediction["top_features"]
    ]


def _build_prompt(prediction, playbook):
    label = prediction["label"]
    data = {
        "che_do": prediction["mode"],
        "loai_tan_cong": LABEL_VI.get(label, label),
        "vi_du_doi_thuong_goi_y": LAY_DESCRIPTIONS.get(label, ""),
        "do_chac_chan": confidence_words(prediction["probability"]),
        "dau_hieu_chinh": _reasons_or_default(prediction),
        "mo_ta_playbook": playbook.get("mo_ta_ngan", ""),
        "buoc_xu_ly_playbook": playbook.get("buoc_xu_ly", []),
        "output_contract": {
            "tom_tat": "1 câu, dưới 20 từ, nói chuyện gì đang xảy ra.",
            "vi_du_doi_thuong": "1 câu so sánh với đời thường.",
            "vi_sao_nghi_ngo": "mảng 2-3 câu ngắn, dựa trên dau_hieu_chinh.",
            "anh_huong": "1 câu về tác động tới khách hàng hoặc dịch vụ nếu không xử lý.",
            "viec_can_lam": "mảng 3-5 bước, mỗi bước bắt đầu bằng động từ và ghi rõ ai làm.",
        },
    }
    if prediction["mode"] == "chuyen_sau":
        data["chi_so_ky_thuat"] = {
            "probability": round(prediction["probability"], 4),
            "top_features": prediction["top_features"],
            "flow_metrics": prediction["flow_metrics"],
        }
    return data


def _reasoning_effort(endpoint):
    """Giảm token "suy nghĩ" của model. Đặt LLM_REASONING_EFFORT=off để tắt tham số này.

    Mặc định chỉ bật "low" cho endpoint Gemini; các nhà cung cấp khác có thể báo lỗi 400
    với tham số lạ, nên muốn dùng thì đặt LLM_REASONING_EFFORT (low/medium/high).
    """
    value = os.environ.get("LLM_REASONING_EFFORT", "").strip().lower()
    if value in {"off", "none", "false", "0"}:
        return None
    if value:
        return value
    return "low" if "generativelanguage.googleapis.com" in endpoint else None


_SYSTEM_COMMON = (
    "Bạn là trợ lý an ninh mạng của một công ty fintech, giúp đội vận hành hiểu cảnh báo. "
    "Chỉ dùng thông tin được cung cấp; không bịa IP, thời gian, nguyên nhân hay bằng chứng. "
    "Không đổi loại tấn công đã dự đoán. Nếu bằng chứng chưa đủ, hãy nói rõ. "
    "Mọi gợi ý chỉ là đề xuất, cần con người xác minh trước khi làm. "
    "Chỉ nêu những gì có trong dau_hieu_chinh. Trường y_nghia chỉ là giải thích chung, "
    "không phải số liệu đo được của luồng này: không tự thêm số kết nối, lưu lượng tăng, "
    "hay bất kỳ con số hoặc chi tiết nào không có trong dữ liệu. "
    "Nội dung phải khớp với dấu hiệu chính: không nói 'nhanh', 'dồn dập' nếu dấu hiệu cho thấy "
    "tốc độ thấp hơn bình thường, và ngược lại. Không khẳng định đã quan sát hành vi cụ thể "
    "(như 'đăng nhập thất bại') nếu không có trong dữ liệu; hãy nói 'kiểu tấn công này thường...'. "
    "Dùng cách nói thận trọng như 'có dấu hiệu', 'nhiều khả năng'; không khẳng định chắc chắn "
    "hệ thống đang bị tấn công. "
    "Trường anh_huong không lặp lại cụm 'Nếu không xử lý' vì giao diện đã có tiêu đề này, "
    "hãy bắt đầu thẳng bằng hậu quả. "
    "Chỉ trả về duy nhất một JSON hợp lệ, không bọc trong ```, với đúng năm khóa: "
    "tom_tat (string), vi_du_doi_thuong (string), vi_sao_nghi_ngo (mảng 2-3 string), "
    "anh_huong (string), viec_can_lam (mảng 3-5 string)."
)

_SYSTEM_DE_HIEU = (
    _SYSTEM_COMMON
    + " Người đọc có thể là nhân viên vận hành, quản lý hoặc người không chuyên IT. "
    "Viết tiếng Việt đơn giản, câu ngắn dưới 25 từ, như đang giải thích cho đồng nghiệp ở phòng ban khác. "
    "Không nhắc tên cột dữ liệu, không nói về SHAP hay mô hình, không dùng số thập phân. "
    "Nói độ chắc chắn bằng lời, đúng theo do_chac_chan. "
    "Nếu buộc phải dùng thuật ngữ, giải thích ngay bằng ví dụ đời thường. "
    "Mỗi bước trong viec_can_lam bắt đầu bằng động từ và ghi rõ ai làm "
    "(đội vận hành, đội mạng hoặc quản lý), ví dụ: 'Đội mạng: bật giới hạn số yêu cầu...'."
)

_SYSTEM_CHUYEN_SAU = (
    _SYSTEM_COMMON
    + " Người đọc là kỹ sư an ninh mạng. Được dùng thuật ngữ chuyên ngành và dẫn chứng số liệu "
    "trong chi_so_ky_thuat, nhưng vẫn viết ngắn gọn, mỗi ý một câu. "
    "Với vi_sao_nghi_ngo, nêu tên đặc trưng kỹ thuật cùng giá trị cụ thể. "
    "Với viec_can_lam, nêu thao tác kỹ thuật cụ thể và ai thực hiện."
)


def _request_llm(prompt_data):
    endpoint = os.environ.get("LLM_BASE_URL", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not endpoint or not model:
        raise LLMConfigurationError("Cần cấu hình LLM_BASE_URL và LLM_MODEL.")

    system_prompt = (
        _SYSTEM_CHUYEN_SAU if prompt_data.get("che_do") == "chuyen_sau" else _SYSTEM_DE_HIEU
    )
    payload = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(prompt_data, ensure_ascii=False, allow_nan=False),
            },
        ],
    }
    reasoning_effort = _reasoning_effort(endpoint)
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(endpoint, data=body, headers=headers, method="POST")

    with urlopen(request, timeout=60) as response:
        api_response = json.loads(response.read().decode("utf-8"))
    try:
        content = api_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise LLMResponseError("API không trả về nội dung chat completion.") from error
    if not isinstance(content, str):
        raise LLMResponseError("Nội dung trả về từ LLM không phải chuỗi.")
    return content


def _extract_json_text(content):
    """Bóc JSON ra khỏi phản hồi nếu model lỡ bọc trong ```json ... ``` hoặc thêm lời dẫn."""
    text = content.strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def _clean_list(value, low, high, field_name):
    if not isinstance(value, list):
        raise LLMResponseError(f"{field_name} phải là mảng.")
    items = [item.strip() for item in value if isinstance(item, str) and item.strip()]
    if not low <= len(items) <= high:
        raise LLMResponseError(f"{field_name} cần có từ {low} đến {high} ý dạng chuỗi.")
    return items


def _clean_text(value, field_name):
    if not isinstance(value, str) or not value.strip():
        raise LLMResponseError(f"{field_name} phải là chuỗi không rỗng.")
    return value.strip()


def _validate_response(content, playbook):
    try:
        result = json.loads(_extract_json_text(content))
    except json.JSONDecodeError as error:
        raise LLMResponseError("LLM trả về JSON không hợp lệ.") from error
    if not isinstance(result, dict) or not _REQUIRED_OUTPUT_KEYS <= set(result):
        raise LLMResponseError(
            "JSON phải có đủ năm khóa tom_tat, vi_du_doi_thuong, vi_sao_nghi_ngo, "
            "anh_huong, viec_can_lam."
        )
    tom_tat = _clean_text(result["tom_tat"], "tom_tat")
    vi_du = _clean_text(result["vi_du_doi_thuong"], "vi_du_doi_thuong")
    vi_sao = _clean_list(result["vi_sao_nghi_ngo"], 1, 4, "vi_sao_nghi_ngo")
    anh_huong = _clean_text(result["anh_huong"], "anh_huong")
    viec_can_lam = _clean_list(result["viec_can_lam"], 3, 5, "viec_can_lam")
    return {
        "tom_tat": tom_tat,
        "vi_du_doi_thuong": vi_du,
        "vi_sao_nghi_ngo": vi_sao,
        "anh_huong": anh_huong,
        "viec_can_lam": viec_can_lam,
        # Mức độ luôn lấy từ playbook, LLM không được đổi
        "muc_do": playbook["muc_do_nghiem_trong"],
        # Giữ hai khóa cũ để các phần khác của hệ thống vẫn dùng được
        "giai_thich": f"{tom_tat} {vi_du}",
        "goi_y_xu_ly": viec_can_lam,
    }


def _playbook_fallback(prediction, playbook, error):
    label = prediction["label"]
    lay = LAY_DESCRIPTIONS.get(label, "")
    tom_tat = (
        f"Hệ thống phát hiện dấu hiệu {LABEL_VI.get(label, label)} "
        f"và đánh giá là {confidence_words(prediction['probability'])}."
    )
    vi_du = f"Hiểu đơn giản: {lay}." if lay else playbook.get("mo_ta_ngan", "")
    vi_sao = []
    for reason in _reasons_or_default(prediction)[:3]:
        line = reason["ten"]
        if reason["so_sanh"]:
            line += f" {reason['so_sanh']}"
        vi_sao.append(line + ".")
    steps = list(playbook["buoc_xu_ly"])
    return {
        "label": label,
        "tom_tat": tom_tat,
        "vi_du_doi_thuong": vi_du,
        "vi_sao_nghi_ngo": vi_sao,
        "anh_huong": (
            "Nếu không xử lý kịp thời, dịch vụ hoặc dữ liệu có thể bị ảnh hưởng. "
            "Đây là cảnh báo cần người vận hành xác minh."
        ),
        "viec_can_lam": steps,
        "giai_thich": f"{tom_tat} {vi_du}".strip(),
        "muc_do": playbook["muc_do_nghiem_trong"],
        "goi_y_xu_ly": steps,
        "nguon": "playbook_fallback",
        "ghi_chu": (
            f"Không dùng được phản hồi LLM ({type(error).__name__}: {error}); "
            "dùng playbook tĩnh."
        ),
    }


def _is_retryable(error):
    """Chỉ thử lại lỗi tạm thời; lỗi cấu hình/key/tham số thử lại cũng vô ích."""
    if isinstance(error, HTTPError):
        return error.code in RETRYABLE_HTTP_CODES
    if isinstance(error, (URLError, TimeoutError, OSError)):
        return True
    # JSON/schema sai có thể do LLM sinh ngẫu nhiên, thử lại có cơ hội đúng.
    return isinstance(error, LLMResponseError)


def _retry_wait_seconds(error, attempt):
    wait = BASE_WAIT_SECONDS * 2**attempt
    if isinstance(error, HTTPError) and error.headers is not None:
        retry_after = (error.headers.get("Retry-After") or "").strip()
        if retry_after.isdigit():
            wait = max(wait, int(retry_after))
    return min(wait, MAX_WAIT_SECONDS)


def explain_alert(prediction):
    """Giải thích cảnh báo qua LLM; thử lại có chờ rồi dùng playbook dự phòng.

    prediction nhận thêm hai trường tùy chọn:
      - mode: "de_hieu" (mặc định) hoặc "chuyen_sau"
      - reasons: danh sách lý do đã dịch từ SHAP (xem feature_info.build_reasons)
    """
    normalized = _normalize_prediction(prediction)
    key = _cache_key(normalized)
    if key in _CACHE:
        return copy.deepcopy(_CACHE[key])

    playbook = PLAYBOOKS[normalized["label"]]
    prompt_data = _build_prompt(normalized, playbook)
    last_error = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            result = _validate_response(_request_llm(prompt_data), playbook)
            response = {"label": normalized["label"], **result, "nguon": "llm"}
            _CACHE[key] = response
            return copy.deepcopy(response)
        except LLMConfigurationError as error:
            last_error = error
            break
        except (
            HTTPError,
            URLError,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ) as error:
            last_error = error
            if not _is_retryable(error) or attempt == MAX_ATTEMPTS - 1:
                LOGGER.warning(
                    "LLM explanation failed, using fallback (%s: %s).",
                    type(error).__name__,
                    error,
                )
                break
            wait = _retry_wait_seconds(error, attempt)
            LOGGER.warning(
                "LLM explanation failed (%s: %s); retry %d/%d in %ss.",
                type(error).__name__,
                error,
                attempt + 1,
                MAX_ATTEMPTS - 1,
                wait,
            )
            time.sleep(wait)

    return _playbook_fallback(normalized, playbook, last_error)
