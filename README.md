# Trợ lý phát hiện và giải thích xâm nhập mạng

**Đọc kỹ phần này**

Chủ đề thi: **An ninh mạng** (Trợ lý AI). Người dùng mục tiêu: đội vận hành/SOC của một đơn vị fintech.
Sản phẩm nhận dữ liệu lưu lượng mạng (flow), phát hiện kiểu tấn công và dùng LLM giải thích bằng tiếng Việt kèm gợi ý xử lý.

## 1. Đã xong (bước 1-3)

| Phần | Trạng thái | Nằm ở đâu |
| --- | --- | --- |
| Khám phá, chọn nhãn, làm sạch dữ liệu | Xong | `notebooks/eda.ipynb`, `reports/` |
| Train và đánh giá model | Xong | `notebooks/train_model.ipynb`, `processed/evaluation/` |
| Lớp LLM giải thích + playbook | Xong, đã kiểm thử 10 mẫu bằng LLM thật | `alert_assistant/` |

## 2. Việc còn lại (bước 4, 5, 6)

| Bước | Việc | 
| --- | --- | 
| 4 | Giao diện Streamlit: bảng cảnh báo, trang chi tiết có giải thích AI, thống kê theo loại tấn công, upload CSV để chấm thử | 
| 5 | Deploy online (Streamlit Cloud, Hugging Face Spaces hoặc AWS), có link công khai |
| 6 | Tài liệu mô tả + video/slide demo |

## 3. Cấu trúc thư mục

| Thư mục/file | Nội dung |
| --- | --- |
| `data/` | 6 file Parquet gốc của CIC-IDS2017 (nặng, không đưa lên GitHub) |
| `notebooks/eda.ipynb` | Khám phá và làm sạch dữ liệu |
| `notebooks/train_model.ipynb` | Train, đánh giá, lưu model, hàm `predict()` và `explain()` |
| `processed/models/` | `model.joblib` (23 MB) và `feature_order.json` (thứ tự 20 feature) |
| `processed/evaluation/` | `model_results.csv`, `per_class_metrics.csv`, `confusion_matrix.csv` |
| `processed/metadata/labels.json` | Bảng ánh xạ nhãn và số |
| `reports/` | Phân bố nhãn trước và sau khi lọc |
| `alert_assistant/` | Lớp LLM: `explainer.py`, `playbooks.json`, `review_samples.py`, `review_results.json`, `tests/`, `README.md` |
| `scripts/read_data.py` | Script đọc dữ liệu |

## 4. Dữ liệu và model

- Dataset: **CIC-IDS2017** (bản Parquet của dhoogla trên Kaggle: https://www.kaggle.com/datasets/dhoogla/cicids2017). Nguồn gốc: CIC, University of New Brunswick. Khi viết tài liệu phải ghi nguồn này.
- Giữ 5 nhãn: BENIGN, DDoS, DoS Slowhttptest, PortScan, Web Attack Brute Force.
- Sau khi lọc nhãn, bỏ thiếu và bỏ trùng: **1.686.986 dòng**.

| Nhãn | Số dòng |
| --- | ---: |
| BENIGN | 1.550.318 |
| DDoS | 128.014 |
| DoS Slowhttptest | 5.228 |
| PortScan | 1.956 |
| Web Attack Brute Force | 1.470 |

- Chia train/test 80/20 có `stratify` (train 1.349.588 dòng, test 337.398 dòng). Việc chọn feature chỉ dùng dữ liệu train để tránh rò rỉ.
- 20 feature được chọn bằng Mutual Information (danh sách và thứ tự lưu trong `processed/models/feature_order.json`).
- **Model cuối: Random Forest** (100 cây, không giới hạn độ sâu, `class_weight="balanced"`). Giải thích dự đoán bằng SHAP (top 5 feature mỗi dự đoán). File model nặng 23 MB nên đưa lên GitHub được.
- Dữ liệu **không có** IP và timestamp, nên hệ thống không hiển thị hay gửi hai trường này.

## 5. Kết quả đánh giá (trên tập test)

Chỉ số chính là macro-F1 và recall từng loại, không dùng accuracy vì BENIGN chiếm 91,9%.

**macro-F1 của model cuối: 0,989.**

| Nhãn | Precision | Recall | Số mẫu test |
| --- | ---: | ---: | ---: |
| BENIGN | 1,00 | 1,00 | 310.064 |
| DDoS | 1,00 | 1,00 | 25.603 |
| DoS Slowhttptest | 0,96 | 1,00 | 1.046 |
| PortScan | 0,99 | 0,99 | 391 |
| Web Attack Brute Force | 0,97 | 0,99 | 294 |

Trong 310.064 luồng BENIGN, 65 luồng bị gọi nhầm là tấn công (khoảng 0,02%).

**Về việc chọn model:** đã thử thêm 4 cấu hình tinh chỉnh (số cây và độ sâu) trên tập validation nhỏ, cả 4 ra điểm giống nhau. Bản tuned có độ sâu tối đa 20 cho macro-F1 trên test chỉ **0,913** (precision Web Attack Brute Force chỉ 0,43), thấp hơn baseline **0,989**, nên giữ baseline làm model cuối.

## 6. Lớp LLM (`alert_assistant/`)

- `explain_alert(prediction)` nhận `{label, probability, top_features, flow_metrics}` và trả về `{giai_thich, muc_do, goi_y_xu_ly, nguon}`.
- `playbooks.json`: mô tả, mức độ nghiêm trọng, các bước xử lý cho từng loại tấn công. Mức độ luôn lấy từ playbook, LLM không được đổi.
- LLM **chỉ giải thích**, không quyết định phát hiện. Nhãn do model Random Forest quyết định.
- Nếu API lỗi hoặc trả sai định dạng, hệ thống tự dùng playbook tĩnh (`nguon = "playbook_fallback"`), giao diện không bao giờ trống.
- Không gửi IP hay timestamp cho LLM. Chỉ gửi nhãn, xác suất, top feature, vài chỉ số số học và playbook.
- Cấu hình bằng biến môi trường (không ghi vào code):
  - `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`
  - `LLM_REASONING_EFFORT` (tùy chọn; mặc định `low` cho Gemini, đặt `off` để tắt)
- Đang dùng **Gemini free tier** nên có giới hạn request mỗi phút và mỗi ngày. Khi gặp lỗi 429 hệ thống tự chờ rồi thử lại, hết lượt thì dùng playbook dự phòng. Xem hạn mức thật tại https://aistudio.google.com/rate-limit.
- Khi deploy nên chỉ gọi LLM khi người dùng mở chi tiết một cảnh báo, kèm cache.

## 7. Cách chạy trên máy mới

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Chạy kiểm thử lớp LLM bằng dữ liệu thật (cần `data/` và `processed/models/model.joblib`):

```powershell
$env:LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
$env:LLM_MODEL = "<mã model lấy từ AI Studio, nút Get code>"
$env:LLM_API_KEY = "<key Gemini của bạn>"
python -m alert_assistant.review_samples
```

Chạy từ thư mục gốc dự án. Kết quả nằm ở `alert_assistant/review_results.json`. Biến `$env:` chỉ sống trong cửa sổ PowerShell đó.

**Key:** mỗi người tự tạo key Gemini miễn phí tại https://aistudio.google.com/apikey. Không gửi key qua chat, không ghi vào code hay notebook, không đưa lên GitHub.

## 8. Hạn chế đã biết (phải ghi phần này)

- CIC-IDS2017 là dữ liệu mô phỏng trong phòng thí nghiệm; kết quả cao trên tập test chưa chứng minh hiệu quả trên mạng thật.
- Lớp Web Attack Brute Force và PortScan có ít mẫu (1.470 và 1.956 dòng), nên số liệu của hai lớp này kém ổn định hơn các lớp còn lại.
- Baseline được chọn sau khi so sánh với bản tuned trên chính tập test (chỉ 2 ứng viên), nên số liệu test có thể hơi lạc quan.
- `predict()` và `explain()` hiện nằm trong notebook, chưa thành module Python. Bước 4 cần tách ra module riêng để app gọi được.
- 10 mẫu trong `review_results.json` lấy từ toàn bộ dataset nên có thể trùng với dữ liệu train; chúng minh họa cách giải thích, không dùng để đo độ chính xác.
- LLM có thể diễn đạt chưa hoàn hảo; mọi gợi ý xử lý đều cần người vận hành xác minh.

## 9. Việc cần làm đầu tiên cho bước 6

1. Đối chiếu yêu cầu của đề: có người dùng mục tiêu rõ, thuộc chủ đề An ninh mạng/Trợ lý AI, là sản phẩm dùng được online (không chỉ bản trình diễn), có tài liệu mô tả đối tượng người dùng.
2. Viết tài liệu theo khung: vấn đề, người dùng, giải pháp, kiến trúc, cách dùng AI, kết quả, hạn chế, hướng dẫn dùng, link sản phẩm.
3. Lấy ví dụ minh họa từ `alert_assistant/review_results.json` (mỗi loại tấn công có 2 mẫu).
4. Viết kịch bản demo theo hành trình của một nhân viên vận hành: nhận cảnh báo, mở chi tiết, đọc giải thích, làm theo gợi ý xử lý.
