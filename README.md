# Predicting Credit Card Fraud (Kaggle Playground Series S6E11)

Dự án dự đoán xác suất một giao dịch thẻ tín dụng là gian lận (`is_fraud`), thực hiện cho cuộc thi [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11). Cuộc thi chấm điểm bằng **ROC-AUC**.

## Dữ liệu

| File | Số dòng | Số cột | Ghi chú |
|---|---:|---:|---|
| `data/raw/train.csv` | 699.960 | 26 | Có nhãn `is_fraud` |
| `data/raw/test.csv` | 299.984 | 25 | Không có nhãn |
| `data/processed/train_processed.csv` | 26.689 | 26 | Tập đã undersampling |

Dữ liệu gồm `id`, nhãn và các đặc trưng về:

- **Giao dịch:** số tiền, giờ, ngày trong tuần, loại merchant, kênh, thiết bị, phương thức xác thực.
- **Khách hàng và thẻ:** tuổi, số dư, loại thẻ, tuổi thẻ, số khiếu nại trước đó.
- **Hành vi và rủi ro:** `velocity_score`, số giao dịch trong 24 giờ, `merchant_risk_score`, số lần nhập lại CVV, khoảng cách từ nhà.
- **Cờ cảnh báo:** giao dịch nước ngoài, merchant mới, dùng VPN, lệch quốc gia IP, lệch địa chỉ thanh toán và giao hàng.

Tập train không có giá trị thiếu và mất cân bằng mạnh: 11.689 giao dịch gian lận trên 699.960 (khoảng **1,67%**).

## Phương pháp

### 1. Khám phá dữ liệu (EDA)

Thực hiện trong notebook: phân phối từng biến, so sánh nhóm gian lận với nhóm không gian lận, ma trận tương quan Spearman và Pearson.

### 2. Xử lý mất cân bằng bằng undersampling (`src/preprocess.py`)

- Giữ toàn bộ 11.689 giao dịch gian lận.
- Lấy **15.000 giao dịch không gian lận đầu tiên** theo thứ tự trong file (không lấy ngẫu nhiên).
- Gộp lại và xáo trộn với `random_state=42`.

Tập thu được có tỷ lệ gian lận khoảng 43,8%.

### 3. Tạo và chọn đặc trưng (`src/train_and_evaluate.py`)

Đặc trưng mới được dùng trong mô hình:

```
velocity_count_last_24h = velocity_score × txn_count_last_24h
```

Code cũng tạo `mean_velocity_score` và `ip_foreign` và mã hóa các cột chữ bằng `LabelEncoder`, nhưng các cột này **không** nằm trong bộ đặc trưng cuối.

10 đặc trưng được chọn:

| Loại | Đặc trưng |
|---|---|
| Số | `velocity_count_last_24h`, `velocity_score`, `customer_age`, `cvv_retry_count`, `merchant_risk_score` |
| Nhị phân | `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch` |

### 4. Mô hình

| Mô hình | Tham số chính |
|---|---|
| XGBoost | `n_estimators=500`, `learning_rate=0.1`, `max_depth=5` |
| LightGBM | `n_estimators=500`, `learning_rate=0.05`, `num_leaves=31`, `colsample_bytree=0.8`, `subsample=0.8`, `reg_lambda=1.0` |

LightGBM nhận 5 cột nhị phân ở dạng `category`. Vì không đặt `subsample_freq`, tham số `subsample=0.8` hiện chưa có tác dụng.

Notebook còn thử nghiệm **CatBoost** và **Random Forest**; hai mô hình này chưa được đưa vào `src/`.

### 5. Đánh giá

- `StratifiedKFold` 5 fold, `shuffle=True`, `random_state=42`.
- Chỉ số: Accuracy, F1-macro, ROC-AUC, Log Loss.
- Dự đoán out-of-fold (OOF), ngưỡng phân loại 0,5.
- Sau cross-validation, mỗi mô hình được huấn luyện lại trên toàn bộ tập đã xử lý rồi lưu vào `model/`.

## Kết quả

Trung bình ± độ lệch chuẩn trên 5 fold (nguồn: `model/cv_results_summary.csv`):

| Mô hình | Tập | Accuracy | F1-macro | ROC-AUC | Log Loss |
|---|---|---:|---:|---:|---:|
| LightGBM | Train | 0,8956 | 0,8934 | 0,9626 | 0,2507 |
| LightGBM | Validation | 0,8527 ± 0,0057 | 0,8498 ± 0,0057 | **0,9289 ± 0,0031** | **0,3358 ± 0,0084** |
| XGBoost | Train | 0,9043 | 0,9023 | 0,9684 | 0,2338 |
| XGBoost | Validation | 0,8514 ± 0,0041 | 0,8484 ± 0,0040 | 0,9263 ± 0,0028 | 0,3440 ± 0,0081 |

F1 của riêng lớp gian lận (OOF, nguồn: `model/metadata.json`): LightGBM 0,8288, XGBoost 0,8273.

**Nhận xét**

- LightGBM nhỉnh hơn về ROC-AUC và Log Loss, nhưng chênh lệch ROC-AUC (khoảng 0,003) tương đương độ dao động giữa các fold.
- Cả hai có khoảng cách train và validation khoảng 0,03–0,04 ROC-AUC, cho thấy có overfitting. XGBoost overfit nhiều hơn.

## Hạn chế

- **Điểm validation đo trên tập đã undersampling** (43,8% gian lận), không phải phân phối gốc (1,67%). Accuracy, F1 và Log Loss không phản ánh hiệu năng trên dữ liệu thực tế. Các số này cũng không phải điểm trên leaderboard Kaggle.
- **Xác suất dự đoán chưa được hiệu chỉnh**, nên có xu hướng cao hơn tỷ lệ gian lận thực. ROC-AUC chỉ phụ thuộc thứ hạng, nhưng nếu dùng xác suất để ra quyết định thì cần calibration.
- Phần lớn giao dịch không gian lận (hơn 670.000 dòng) không được dùng để huấn luyện.
- Chưa có script dự đoán trên `test.csv`; phần tạo file submission chỉ nằm trong notebook.

## Hướng cải thiện

- Đánh giá trên các fold giữ nguyên phân phối gốc, chỉ undersampling phần train của mỗi fold.
- Huấn luyện trên toàn bộ dữ liệu, so sánh với undersampling (hoặc dùng `scale_pos_weight`).
- Thử thêm các đặc trưng đang bị bỏ qua (số tiền, khoảng cách, loại merchant, phương thức xác thực...).
- Early stopping, tinh chỉnh tham số và ensemble các mô hình.

## Cấu trúc thư mục

```
├── data/
│   ├── raw/                  # train.csv, test.csv (không chỉnh sửa)
│   └── processed/            # train_processed.csv
├── model/
│   ├── xgboost_model.joblib
│   ├── lightgbm_model.joblib
│   ├── metadata.json         # đặc trưng, cột categorical, chỉ số
│   ├── cv_results_per_fold.csv
│   └── cv_results_summary.csv
├── notebooks/
│   └── predicting-credit-card-fraud.ipynb   # EDA và thử nghiệm
├── src/
│   ├── preprocess.py         # undersampling
│   └── train_and_evaluate.py # đặc trưng, huấn luyện, đánh giá, lưu mô hình
├── requirements.txt
└── LICENSE
```

## Cách chạy

Chạy từ thư mục gốc của repo (code dùng đường dẫn tương đối):

```bash
pip install -r requirements.txt
pip install xgboost lightgbm   # chưa có trong requirements.txt

python src/preprocess.py
python src/train_and_evaluate.py
```

### Về notebook

Notebook được viết để chạy trên Kaggle (đọc dữ liệu từ `/kaggle/input/...`), cần thêm `polars`, `seaborn`, `catboost`, `xgboost`, `lightgbm`.

Đây là bản thử nghiệm, cần lưu ý:

- Một số cell cuối tham chiếu biến không được định nghĩa trong notebook (`features_selection_2`, `results`, `result`), nên có thể lỗi khi chạy lại từ đầu.
- Notebook lấy 14.999 giao dịch không gian lận, còn `src/preprocess.py` lấy 15.000.
- Kết quả lưu trong notebook có thể đến từ các lần chạy khác nhau. Hãy dùng số liệu trong `model/` làm kết quả chính thức.

## License

[MIT](LICENSE) © 2026 Huu Nghia
