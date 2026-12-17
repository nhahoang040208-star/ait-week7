"""
Bài tập Week 7: Phân loại hoa Iris bằng k-NN và MLP (scikit-learn)
So sánh độ chính xác của hai mô hình trên tập kiểm tra.

Chạy:  python bai_tap_iris.py
Yêu cầu: pip install numpy scikit-learn
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ------------------------------------------------------------
# 1. Nạp dữ liệu và chia train/test (70/30, giữ nguyên tỉ lệ lớp)
# ------------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
print(f"Số mẫu train: {len(X_tr)} | test: {len(X_te)} | đặc trưng: {X.shape[1]}")

# Chuẩn hóa: chỉ học tham số (trung bình, độ lệch chuẩn) trên tập train
sc = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

# ------------------------------------------------------------
# 2. k-NN viết từ đầu bằng NumPy (như slide 28)
# ------------------------------------------------------------
def knn_predict(x, k=5):
    d = np.sqrt(((X_tr - x) ** 2).sum(axis=1))   # khoảng cách Euclid tới mọi mẫu train
    idx = np.argsort(d)[:k]                      # k láng giềng gần nhất
    return np.bincount(y_tr[idx]).argmax()       # bỏ phiếu đa số

pred_scratch = np.array([knn_predict(x) for x in X_te])
acc_scratch = accuracy_score(y_te, pred_scratch)

# ------------------------------------------------------------
# 3. k-NN bằng scikit-learn
# ------------------------------------------------------------
knn = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
pred_knn = knn.predict(X_te)
acc_knn = accuracy_score(y_te, pred_knn)

# ------------------------------------------------------------
# 4. MLP: 2 lớp ẩn (16 và 8 nơ-ron), dữ liệu đã chuẩn hóa (như slide 62)
# ------------------------------------------------------------
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)
mlp.fit(X_tr_s, y_tr)
pred_mlp = mlp.predict(X_te_s)
acc_mlp = accuracy_score(y_te, pred_mlp)

# ------------------------------------------------------------
# 5. In kết quả so sánh
# ------------------------------------------------------------
print("\n=== ĐỘ CHÍNH XÁC TRÊN TẬP KIỂM TRA ===")
print(f"k-NN (viết từ đầu, k=5): {acc_scratch:.3f}")
print(f"k-NN (sklearn,    k=5): {acc_knn:.3f}")
print(f"MLP  (16, 8)          : {acc_mlp:.3f}")

names = list(iris.target_names)
for title, pred in [("k-NN", pred_knn), ("MLP", pred_mlp)]:
    print(f"\n=== {title}: MA TRẬN NHẦM LẪN (hàng = thực tế, cột = dự đoán) ===")
    print(confusion_matrix(y_te, pred))
    print(classification_report(y_te, pred, target_names=names, digits=3))

# ------------------------------------------------------------
# 6. Kiểm tra chéo 5 phần để so sánh công bằng hơn (chỉ 1 lần chia
#    train/test thì kết quả có thể may rủi)
# ------------------------------------------------------------
print("=== KIỂM TRA CHÉO 5 PHẦN (trên toàn bộ 150 mẫu) ===")
models = {
    "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "MLP (16, 8)": make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)),
}
for name, m in models.items():
    s = cross_val_score(m, X, y, cv=5)
    print(f"{name:12s} {s.mean():.3f} ± {s.std():.3f}")
