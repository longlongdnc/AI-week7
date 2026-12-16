# Báo cáo bài tập Week 7 — AI hoạt động như thế nào?

**Nội dung:** hệ chuyên gia → học máy → mạng nơ-ron và học sâu.
**Cách chạy:** từ thư mục gốc, `python code/01_linreg.py` (v.v.). Yêu cầu: Python 3, numpy, pandas, scikit-learn, matplotlib.
Toàn bộ 15 script đã chạy thành công; kết quả lưu trong `results/`. Kết quả 14 script đầu **khớp hoàn toàn** với slide.

## 1. Kết quả thực nghiệm

| # | Script | Phương pháp | Dữ liệu | Kết quả chính |
|---|---|---|---|---|
| 01 | `01_linreg.py` | Hồi quy tuyến tính (2 đặc trưng) | diem_thi | RMSE 0.71, R² 0.897; dự đoán 6 giờ học, vắng 1 buổi → 6.6 điểm |
| 02 | `02_gradient_descent.py` | Hạ gradient (tự cài) | diem_thi | w = 0.873, b = 0.915; MSE 30.05 → 0.652 |
| 03 | `03_logistic.py` | Hồi quy logistic | diem_thi | Accuracy 0.867; P(đậu) = 0.492 tại 4 giờ học |
| 04 | `04_knn_scratch.py` | k-NN (NumPy, k=5) | iris | Accuracy 0.978 |
| 05 | `05_tree.py` | Cây quyết định (depth 3) | iris | Accuracy 0.933; trích được luật NẾU–THÌ |
| 06 | `06_kmeans_scratch.py` | k-means (k=3) | khach_hang | Hội tụ sau 8 vòng; kích thước cụm [50, 60, 40] |
| 07 | `07_qlearning.py` | Q-learning lưới 4×4 | — | Chính sách đi thẳng tới đích, tránh bẫy |
| 08 | `08_perceptron.py` | Perceptron | AND/OR/XOR | AND, OR = 1.00; XOR = 0.50 |
| 09 | `09_forward_backward.py` | Lan truyền tới/ngược | ví dụ 2–2–1 | p = 0.542, L = 0.210, dL/dW2 = (−0.147; −0.152) |
| 10 | `10_mlp_scratch.py` | Mạng 2–4–1 (NumPy) | XOR | Loss 0.2749 → 0.0006; dự đoán đúng XOR |
| 11 | `11_moons.py` | So sánh 4 mô hình | make_moons | test: Logistic 0.908, k-NN 0.950, Cây 0.908, MLP 0.942 |
| 12 | `12_digits.py` | MLP (64,32) | digits | Train 1.000, test 0.976 |
| 13 | `13_conv.py` | Tích chập Sobel | digits | Ảnh 8×8 → bản đồ đặc trưng 6×6 |
| 14 | `14_regularization.py` | Điều chuẩn | make_moons nhiễu | Không điều chuẩn 0.906/0.850; weight decay 0.883/0.858; early stopping 0.778/0.800 (train/test) |
| 15 | `15_iris_compare.py` | **Hoạt động cuối buổi**: k-NN vs MLP | iris | Xem mục 2 |

## 2. Hoạt động: so sánh k-NN và MLP trên Iris

Chia train/test 70/30 (`random_state=42`, `stratify`), chuẩn hóa chỉ fit trên tập train.

| Mô hình | Accuracy (tập test) | CV 5 phần |
|---|---|---|
| k-NN (k=5, có chuẩn hóa) | 0.911 | 0.960 ± 0.025 |
| MLP (16, 8) | 0.956 | 0.967 ± 0.030 |
| Cây quyết định (depth 3) | 0.933 | 0.960 ± 0.025 |

Ma trận nhầm lẫn của MLP: 43/45 đúng; 2 mẫu *virginica* bị nhầm sang *versicolor* (recall virginica = 0.87).

**Nhận xét**
- Trên một lần chia test (45 mẫu), MLP nhỉnh hơn k-NN; nhưng kiểm tra chéo 5 phần cho thấy ba mô hình gần như ngang nhau (0.960–0.967), chênh lệch nằm trong độ lệch chuẩn (~0.03). Không thể kết luận mô hình nào tốt hơn.
- Một mẫu test chỉ chênh ≈ 2,2% accuracy, nên kết quả một lần chia rất dễ dao động.
- k-NN tự cài ở script 04 đạt 0.978 (không chuẩn hóa), cao hơn 0.911 của k-NN sklearn có chuẩn hóa. Iris có 4 đặc trưng cùng đơn vị cm nên chuẩn hóa không bắt buộc, và chênh lệch này chủ yếu do một vài mẫu ở ranh giới versicolor/virginica.

## 3. Trả lời câu hỏi thảo luận

**Khi nào nên dùng hệ chuyên gia thay vì học máy?**
Khi tri thức rõ ràng, ổn định, phạm vi hẹp; có ít hoặc không có dữ liệu gán nhãn; cần giải thích được vì sao ra kết luận (chỉ ra luật đã dùng); và cần kiểm soát hành vi hệ thống vì hậu quả sai lớn. Ví dụ: tư vấn thuế, cấu hình máy tính, chẩn đoán lỗi thiết bị. Hạn chế: luật nhiều thì khó bảo trì, tri thức đổi thì phải sửa tay, và khó xử lý ảnh, tiếng nói, ngôn ngữ tự do.

**Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán?**
Mạng sâu có hàng triệu đến hàng tỷ tham số; ít dữ liệu thì dễ quá khớp (nhớ dữ liệu huấn luyện, kém trên dữ liệu mới). Việc tự học đặc trưng từ dữ liệu thô (ảnh, tiếng nói, văn bản) cần nhiều ví dụ đa dạng. Huấn luyện lặp lại lan truyền tới/ngược trên các phép nhân ma trận lớn nên cần GPU/TPU. Thí nghiệm 12 minh họa nhỏ: MLP đạt train 1.000 nhưng test 0.976; thí nghiệm 14 cho thấy mạng (100,100) trên 300 mẫu nhiễu cao có train 0.906 > test 0.850, tức bắt đầu quá khớp.

## 4. Phân biệt ba khái niệm (LLO15)

| Tiêu chí | Hệ chuyên gia | Học máy | Học sâu |
|---|---|---|---|
| Nguồn tri thức | Luật do chuyên gia viết | Học từ dữ liệu có cấu trúc | Tự học đặc trưng từ dữ liệu thô |
| Dữ liệu cần | Ít | Vừa phải | Rất nhiều |
| Giải thích | Rõ ràng | Trung bình | Khó |
| Cập nhật | Sửa luật thủ công | Huấn luyện lại | Huấn luyện lại, cần GPU |

Học sâu là một nhánh của học máy, học máy là một nhánh của AI; AI không chỉ gồm học sâu.

## 5. Kiến trúc mạng nơ-ron cơ bản (LLO16)

- Một nơ-ron: `y = f(w·x + b)`; ví dụ x = (2, 1, 3), w = (0.5, −1, 0.2), b = 0.3 → z = 0.9, ReLU = 0.9, sigmoid ≈ 0.711.
- Perceptron chỉ tách được dữ liệu tuyến tính (AND, OR đạt 1.00; XOR chỉ 0.50).
- Thêm lớp ẩn + hàm kích hoạt phi tuyến thì giải được XOR (script 10: dự đoán [0.02, 0.98, 0.98, 0.03]).
- Huấn luyện: lan truyền tới → tính mất mát → lan truyền ngược (quy tắc chuỗi) → hạ gradient `w ← w − η·∇L`, lặp qua nhiều epoch. Tốc độ học η quá nhỏ thì chậm, quá lớn thì phân kỳ.

## 6. Kết luận

- Phương pháp phức tạp hơn không mặc định tốt hơn: trên Iris nhỏ, cây quyết định, k-NN và MLP gần như ngang nhau (CV ≈ 0.96), nhưng cây giải thích được dưới dạng luật NẾU–THÌ.
- Nên đánh giá trên dữ liệu chưa dùng để huấn luyện, và dùng kiểm tra chéo khi tập test nhỏ.
- Chọn phương pháp theo: tri thức sẵn có, lượng dữ liệu, yêu cầu giải thích và hậu quả khi sai.
