# Phân loại ảnh CIFAR-10: CNN truyền thống và Machine Learning trên đặc trưng CNN

Dự án tự học: xây một CNN cổ điển cho CIFAR-10, cải thiện từng bước dựa trên số liệu training, sau đó dùng phần trích xuất đặc trưng của CNN làm đầu vào cho các model Machine Learning cổ điển.

Mục tiêu không phải đạt độ chính xác cao nhất:
- Ôn lại Machine Learning và Deep Learning, tập trung vào phân loại đa lớp.
- Viết code dạng module trong VS Code thay vì notebook, tách rõ chức năng.
- Đọc diễn biến train/val/test, giải thích nguyên nhân và đề xuất cách cải thiện.

[Báo cáo CNN CIFAR-10](docs/bao-cao-cnn-cifar10.docx).

## Lộ trình

1. Dựng cấu trúc dự án và model CNN baseline.
2. Phân tích loss/metric, cải thiện CNN qua từng phiên bản (A → E).
3. Áp dụng các model Machine Learning lên đặc trưng 128 chiều lấy từ CNN (Logistic Regression đã xong, tiếp theo KNN, ...).

## Cấu trúc thư mục

```
cnn-cifar-10/
├── data/            # CIFAR-10 gốc + features/features.npz (không đưa lên git)
├── outputs/         # trọng số model .pth, model ML .joblib (không đưa lên git)
├── experiments/     # lịch sử training mỗi phiên bản: epoch, train_loss, val_loss, val_acc
├── scripts/         # các test script
│   └── testtime_ml_svmrbf.py  # Kiểm tra thời gian training và predict ứng với từng size data
├── src/
│   ├── config.py           # hằng số dùng chung: SEED, đường dẫn, BATCH_SIZE, LR, EPOCHS, PATIENCE
│   ├── data.py             # get_dataloadersV2: chia train/val 80/20 theo SEED, augmentation cho train
│   ├── model.py            # CifarCnn: khối features (Conv-BN-ReLU-MaxPool x3) + classifier
│   ├── engine.py            # train_one_epoch, evaluate_loader (accuracy, loss, confusion matrix, precision/recall/F1)
│   ├── train.py             # vòng training, early stopping theo val_loss, lưu trọng số tốt nhất, chạy test 1 lần
│   ├── evaluate.py         # nạp trọng số đã lưu và đánh giá
│   ├── extract_feature.py  # lấy đầu ra lớp Linear(·,128)+ReLU của CNN, lưu features.npz
│   ├── ml_logistic.py      # StandardScaler + LogisticRegression, chọn alpha theo val
│   ├── ml_knn.py           # chọn n_neighbors và weights theo val
│   ├── ml_svm_linear.py    # loss="squared_hinge", dual=False, multi_class='ovr', chọn C theo val
│   ├── ml_svm_rbf.py       # kernel='rbf', chọn C và gamma theo val
└── requirements.txt
```

## Cài đặt

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dữ liệu CIFAR-10 được `torchvision` tự tải về `data/` ở lần chạy đầu.

## Cách chạy

Chạy từ thư mục gốc dự án, dạng module:

```bash
python -m src.train             # train CNN, lưu outputs/<MODEL_NAME>
python -m src.evaluate          # đánh giá model đã lưu
python -m src.extract_feature   # tạo data/features/features.npz từ CNN đã train
python -m src.ml_logistic       # Logistic Regression trên đặc trưng CNN
python -m src.ml_knn            # KNN trên đặc trưng CNN
python -m src.ml_svm_linear     # SVM kernel LinearSVC trên đặc trưng CNN
python -m src.ml_svm_rbf        # SVM kernel RBF trên đặc trưng CNN
```

Cấu hình (tên model, augmentation, epochs, patience, ...) chỉnh trong `src/config.py`.

## Model CNN hiện tại

- `features`: 3 khối Conv2d(3×3, padding 1) → BatchNorm2d → ReLU → MaxPool2d(2), số kênh 32 → 64 → 128. Ảnh 32×32 còn 4×4.
- `classifier`: Flatten (2048) → Dropout(0.1) → Linear(2048, 128) → ReLU → Linear(128, 10).
- Tổng tham số: 357,258.
- Số đặc trưng sau Flatten được tính tự động bằng một tensor giả, nên model dùng lại được cho ảnh kích thước khác.
- Optimizer Adam, LR 0.001, batch 64, CrossEntropyLoss, early stopping theo val_loss.

## Kết quả thực nghiệm

Val/test tính trên model ở epoch có val_loss thấp nhất. Val là 10,000 ảnh tách từ tập train gốc; test là 10,000 ảnh test của CIFAR-10.

| Phiên bản | Thay đổi | Tham số | Patience | Best epoch | Val acc | Val loss | Test acc | Test loss |
|---|---|---|---|---|---|---|---|---|
| A | Baseline: 2 Conv, không augmentation | 545,098 | 6 | 7 | 69.4% | 0.895 | 69.7% | 0.913 |
| B | + Augmentation (flip ngang, random crop pad 4) | 545,098 | 6 | 50 | 78.5% | 0.637 | 77.8% | 0.657 |
| C | + Conv thứ 3 | 356,810 | 6 | 27 | 79.3% | 0.609 | 79.6% | 0.612 |
| D | + BatchNorm | 356,258 | 6 | 10 | 78.9% | 0.594 | 78.3% | 0.616 |
| D | BatchNorm, tăng patience | 356,258 | 10 | 28 | 82.6% | 0.511 | 81.7% | 0.532 |
| E | + Dropout(0.1) | 357,258 | 15 | 62 | 84.8% | 0.465 | 84.4% | 0.481 |

Nhận xét chính:
- A overfit nhanh: train_loss giảm mạnh, val_loss tăng lại sau epoch 7.
- Augmentation (B) là thay đổi hiệu quả nhất: test acc +8.1 điểm, không đổi kiến trúc. Đổi lại train_loss giảm chậm hơn.
- Thêm Conv thứ 3 (C) giảm 34% tham số nhưng tăng độ chính xác, vì phần lớn tham số nằm ở lớp Linear sau Flatten.
- BatchNorm (D) làm train_loss hội tụ nhanh gấp đôi; patience 6 dừng quá sớm, tăng lên 10 cho test acc 81.7%.
- Dropout (E) giảm overfit, cho phép train lâu hơn, val_loss tốt nhất 0.465.

Chi tiết từng epoch: `experiments/history_*.csv`.

## Machine Learning trên đặc trưng CNN

Đầu vào: vector 128 chiều sau `Linear(2048, 128) + ReLU` của model E, trích bằng `extract_feature.py` (không dùng augmentation khi trích).

| Model | Cấu hình chọn | Train acc | Val acc | Test acc |
|---|---|---|---|---|
| Logistic Regression | StandardScaler + LR, alpha = 1 (chọn theo val) | 92.8% | 85.5% | 84.8% |
| KNN | n_neighbor:31 + weights:distance + n_job = -1 (chọn theo val) | 100%(*) | 83.8% | 83.15% |
| SVM | LinearSVC + C: 100 + loss: 'squared_hinge' + dual: False + multiclass: 'ovr' | 92.29% | 85.3% | 84.48% |
| SVM | rbf + C: 10 + gamma: 0.001 | Không đo | 85.53% | 84.81% |

Ghi chú: model ML được train trên đặc trưng của chính ảnh mà CNN đã học, nên train acc cao hơn thực tế; chọn siêu tham số theo val, test chỉ dùng một lần cuối.
Ghi chú: Bộ param của KNN sử dụng với n_neighbors = [1, 3, 5, 7, 9, 11, 13, 15, 17, 31, 51], thời gian dò 22 tổ hợp của n_neighbors và weights cho bộ dữ liệu 40000 ảnh là 42.55s, predict 10000 ảnh test mất 0.39s
(*) : với weights = distance, mỗi ảnh train điểm gần nhất là chính nó, nên train_accuracy = 100%, thông số này không dùng để đánh giá mô hình
Ghi chú: SVM LinearSVC tổng thời gian training : 1.991s, n_iter_: 10
Ghi chú: SVM rbf tổng thời gian training : 13.2848, thời gian test: 8.3310, số lượng Support Vector : 9488 (trên tổng số 40000 dữ liệu training)

## Hướng tiếp theo

- Decision Tree, Random Forest, Gradient Boosting trên cùng `features.npz`; mỗi model một nhánh git và một pull request.
