# Bài tập Week 7: Phân loại hoa Iris bằng k-NN và MLP

**Họ tên:** Hoàng Ngọc Nhạ  **MSSV:** 26022959

## 1. Mục tiêu

Chạy hai mô hình học máy có giám sát là **k-NN** và **MLP (mạng nơ-ron nhiều lớp)** trên bộ dữ liệu hoa Iris, rồi so sánh độ chính xác trên tập kiểm tra.

## 2. Cách chạy

```bash
pip install numpy scikit-learn
python bai_tap_iris.py
```

## 3. Thiết lập thí nghiệm

| Mục | Giá trị |
|---|---|
| Dữ liệu | Iris (150 mẫu, 4 đặc trưng: dài/rộng đài hoa, dài/rộng cánh hoa, 3 loài) |
| Chia dữ liệu | 70% train (105 mẫu) / 30% test (45 mẫu), `random_state=42`, `stratify=y` |
| k-NN | k = 5, khoảng cách Euclid, bỏ phiếu đa số (cài đặt từ đầu bằng NumPy và bằng sklearn) |
| MLP | 2 lớp ẩn (16 và 8 nơ-ron), `max_iter=2000`, dữ liệu chuẩn hóa bằng `StandardScaler` (chỉ học tham số trên tập train) |

## 4. Kết quả

### Độ chính xác trên tập kiểm tra (45 mẫu)

| Mô hình | Accuracy | Số mẫu sai |
|---|---|---|
| k-NN (k=5) | **0,978** | 1 / 45 |
| MLP (16, 8) | 0,956 | 2 / 45 |

Cài đặt k-NN từ đầu bằng NumPy và bằng sklearn cho cùng kết quả 0,978.

### Ma trận nhầm lẫn (hàng = thực tế, cột = dự đoán)

k-NN:

| | setosa | versicolor | virginica |
|---|---|---|---|
| **setosa** | 15 | 0 | 0 |
| **versicolor** | 0 | 15 | 0 |
| **virginica** | 0 | 1 | 14 |

MLP:

| | setosa | versicolor | virginica |
|---|---|---|---|
| **setosa** | 15 | 0 | 0 |
| **versicolor** | 0 | 15 | 0 |
| **virginica** | 0 | 2 | 13 |

### Kiểm tra chéo 5 phần (toàn bộ 150 mẫu)

| Mô hình | Accuracy trung bình ± độ lệch chuẩn |
|---|---|
| k-NN (k=5) | 0,960 ± 0,025 |
| MLP (16, 8) | 0,967 ± 0,030 |

## 5. Nhận xét

- Cả hai mô hình đều đạt trên 95%. Lớp **setosa** được nhận ra hoàn hảo; lỗi chỉ xảy ra giữa **versicolor** và **virginica**, hai loài có kích thước cánh hoa gần nhau (xem biểu đồ k-NN ở slide 27).
- Trên một lần chia train/test, k-NN nhỉnh hơn MLP (0,978 so với 0,956), nhưng chênh lệch chỉ là **1 mẫu trên 45**, quá nhỏ để kết luận mô hình nào tốt hơn.
- Khi kiểm tra chéo 5 phần, hai mô hình gần như ngang nhau (0,960 và 0,967) và độ lệch chuẩn (khoảng 0,03) lớn hơn chênh lệch giữa chúng. Vì vậy kết quả của một lần chia dữ liệu chỉ mang tính tham khảo.
- Iris nhỏ và dễ, nên mô hình đơn giản như k-NN đã đủ tốt. MLP không có lợi thế rõ ràng ở bài toán này, và tốn thêm công huấn luyện và chọn siêu tham số.

## 6. Trả lời câu hỏi thảo luận

**Câu 1: Khi nào nên dùng hệ chuyên gia thay vì học máy?**

Nên dùng hệ chuyên gia khi:
- Tri thức đã **rõ ràng, ổn định** và viết được thành luật NẾU–THÌ (ví dụ tư vấn thuế, cấu hình máy tính, chẩn đoán lỗi thiết bị).
- **Phạm vi hẹp** và ít thay đổi.
- **Ít hoặc không có dữ liệu** để huấn luyện mô hình.
- Cần **giải thích được** vì sao ra kết luận (chỉ ra luật nào đã được áp dụng) và kiểm soát chặt hành vi của hệ thống, nhất là khi hậu quả sai lớn.

Ngược lại, khi quy luật khó viết thành luật và có nhiều dữ liệu gán nhãn thì học máy phù hợp hơn.

**Câu 2: Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?**

- **Dữ liệu:** mạng sâu có hàng triệu đến hàng tỷ tham số (trọng số) cần học. Nếu ít dữ liệu, mạng dễ **quá khớp**: nhớ thuộc dữ liệu huấn luyện nhưng kém trên dữ liệu mới. Ngoài ra, việc tự học đặc trưng từ dữ liệu thô (ảnh, tiếng nói, văn bản) đòi hỏi nhiều ví dụ đa dạng.
- **Tính toán:** huấn luyện phải lặp rất nhiều lần (lan truyền tới, lan truyền ngược, hạ gradient) trên lượng dữ liệu lớn với số tham số khổng lồ, chủ yếu là các phép nhân ma trận. GPU/TPU làm được song song các phép này nên rút ngắn đáng kể thời gian huấn luyện.
- Đổi lại, học sâu tốn chi phí, điện năng và khó giải thích hơn.

## 7. Sự khác biệt giữa ba phương pháp

| Tiêu chí | Hệ chuyên gia | Học máy | Học sâu |
|---|---|---|---|
| Nguồn tri thức | Luật do chuyên gia viết | Học từ dữ liệu có cấu trúc | Tự học đặc trưng từ dữ liệu thô |
| Dữ liệu cần | Ít | Vừa phải | Rất nhiều |
| Giải thích | Rõ ràng | Trung bình | Khó |
| Chi phí cập nhật | Sửa luật thủ công | Huấn luyện lại | Huấn luyện lại, cần GPU |
| Phù hợp với | Luật ổn định, phạm vi hẹp | Dữ liệu bảng, nhãn đủ | Ảnh, tiếng nói, ngôn ngữ |

Học sâu là một nhánh của học máy, và học máy là một nhánh của AI. Hệ chuyên gia cũng thuộc AI nhưng không phải học máy.
