"""Gọi LLM để giải thích cảnh báo; luôn có playbook dự phòng."""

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


LOGGER = logging.getLogger(__name__)
PLAYBOOK_PATH = Path(__file__).with_name("playbooks.json")
with PLAYBOOK_PATH.open(encoding="utf-8") as file:
    PLAYBOOKS = json.load(file)

_CACHE = {}
_REQUIRED_OUTPUT_KEYS = {"giai_thich", "muc_do", "goi_y_xu_ly"}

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

    return {
        "label": label,
        "probability": probability,
        "top_features": top_features,
        "flow_metrics": flow_metrics,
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


def _build_prompt(prediction, playbook):
    return {
        "prediction": prediction,
        "playbook": playbook,
        "output_contract": {
            "giai_thich": "Giải thích ngắn bằng tiếng Việt, chỉ dựa trên dữ liệu đã cho.",
            "muc_do": "Phải khớp chính xác muc_do_nghiem_trong của playbook.",
            "goi_y_xu_ly": "Danh sách 3 đến 5 bước phòng thủ, cần người vận hành xác minh.",
        },
    }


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


def _request_llm(prompt_data):
    endpoint = os.environ.get("LLM_BASE_URL", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not endpoint or not model:
        raise LLMConfigurationError("Cần cấu hình LLM_BASE_URL và LLM_MODEL.")

    system_prompt = (
        "Bạn là trợ lý giải thích cảnh báo an ninh mạng cho đội vận hành. "
        "Chỉ giải thích dựa trên prediction, flow_metrics và playbook được cung cấp; "
        "không bịa IP, thời gian, nguyên nhân, sự kiện hay bằng chứng không có trong dữ liệu. "
        "Không tự đổi hoặc suy diễn lại label dự đoán. Nếu bằng chứng chưa đủ, hãy nói rõ "
        "điều đó trong giai_thich. Mức độ phải giữ đúng playbook. Chỉ đưa gợi ý phòng thủ "
        "cần con người xác minh; không tự thực thi hành động. Trả về duy nhất JSON hợp lệ "
        "với đúng ba khóa: giai_thich (string), muc_do (string), goi_y_xu_ly (mảng 3-5 string)."
    )
    payload = {
        "model": model,
        "temperature": 0,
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
    "Authorization": f"Bearer {api_key}",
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


def _validate_response(content, playbook):
    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:
        raise LLMResponseError("LLM trả về JSON không hợp lệ.") from error
    if not isinstance(result, dict) or set(result) != _REQUIRED_OUTPUT_KEYS:
        raise LLMResponseError("JSON phải có đúng ba khóa giai_thich, muc_do, goi_y_xu_ly.")
    if not isinstance(result["giai_thich"], str) or not result["giai_thich"].strip():
        raise LLMResponseError("giai_thich phải là chuỗi không rỗng.")
    if result["muc_do"] != playbook["muc_do_nghiem_trong"]:
        raise LLMResponseError("LLM đã thay đổi mức độ so với playbook.")
    suggestions = result["goi_y_xu_ly"]
    if (
        not isinstance(suggestions, list)
        or not 3 <= len(suggestions) <= 5
        or not all(isinstance(item, str) and item.strip() for item in suggestions)
    ):
        raise LLMResponseError("goi_y_xu_ly cần có từ 3 đến 5 bước dạng chuỗi.")
    return result


def _playbook_fallback(prediction, playbook, error):
    evidence = ", ".join(
        f"{item['feature']}={item['value']}" for item in prediction["top_features"]
    )
    explanation = (
        f"Mô hình dự đoán {prediction['label']} với xác suất "
        f"{prediction['probability']:.1%}. Playbook mô tả: {playbook['mo_ta_ngan']} "
        f"Tín hiệu được cung cấp: {evidence or 'không có feature chi tiết'}. "
        "Đây là cảnh báo cần xác minh, không tự nó chứng minh đã xảy ra xâm nhập."
    )
    return {
        "label": prediction["label"],
        "giai_thich": explanation,
        "muc_do": playbook["muc_do_nghiem_trong"],
        "goi_y_xu_ly": list(playbook["buoc_xu_ly"]),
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
    """Giải thích cảnh báo qua LLM; thử lại có chờ rồi dùng playbook dự phòng."""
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
