# Trợ lý giải thích cảnh báo

Folder này chứa playbook phòng thủ và lớp gọi LLM để diễn giải cảnh báo bằng tiếng Việt.

## Cấu hình API

`explainer.py` dùng endpoint OpenAI-compatible Chat Completions. Cấu hình trong môi trường chạy, không ghi khóa vào code:

- `LLM_BASE_URL`: endpoint đầy đủ, ví dụ `https://api.example.com/v1/chat/completions`
- `LLM_MODEL`: model name do nhà cung cấp yêu cầu
- `LLM_API_KEY`: tùy chọn nếu endpoint cần Bearer token

Không gửi IP hay timestamp: dữ liệu hiện tại không có các trường này. Chỉ truyền nhãn, xác suất, top feature, một số metric số và playbook. Hệ thống không tự chặn lưu lượng; nhân viên vận hành phải xác minh khuyến nghị.

## Dùng

```python
from alert_assistant import explain_alert

result = explain_alert(prediction)
```

`prediction` cần có `label`, `probability`, `top_features` (mỗi phần tử có `feature` và `value`) và có thể có `flow_metrics`. Cache được giữ trong bộ nhớ của tiến trình; fallback trả playbook tĩnh nếu API lỗi hoặc trả sai JSON/schema.

## Kiểm thử

```powershell
python -m unittest discover -s alert_assistant\tests -v
```

Các test offline bao gồm 10 trường hợp mẫu (2 cho mỗi nhãn), retry/fallback, cache và kiểm tra input. Chúng không gọi LLM thật. Để đánh giá nội dung LLM bằng mắt, cấu hình API rồi chạy từ thư mục gốc:

```powershell
python -m alert_assistant.review_samples
```

Script lấy đúng 2 mẫu cho mỗi 5 nhãn (tổng cộng 10 mẫu), chỉ gửi feature số, không gửi nhãn thật. Mỗi lần chạy thành công, `alert_assistant\review_results.json` được thay thế nguyên tử bằng đúng 10 kết quả mới, không nối thêm vào kết quả cũ. Đối chiếu `nhan_thuc_te`, `du_doan` và `giai_thich` để kiểm tra nội dung.
