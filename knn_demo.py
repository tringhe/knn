from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import numpy as np

# Tải dữ liệu Iris
iris = load_iris()
X = iris.data
y = iris.target

# Chia dữ liệu thành tập huấn luyện và tập kiểm tra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Khởi tạo và huấn luyện mô hình kNN (sử dụng k=3)
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# Dự đoán trên tập kiểm tra để đánh giá
y_pred = knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Độ chính xác của mô hình trên tập kiểm tra: {accuracy * 100:.2f}%\n")

# Hàm hiển thị từng bước dự đoán cho kNN
def predict_with_steps(model, sample, train_data, train_labels, k=3):
    print("=== Bắt đầu phân tích từng bước (kNN) ===")
    
    # Bước 1: Tính khoảng cách từ mẫu mới đến tất cả điểm trong tập huấn luyện
    distances = np.sqrt(np.sum((train_data - sample) ** 2, axis=1))
    print("Bước 1: Khoảng cách từ mẫu mới đến các điểm huấn luyện:")
    for i, dist in enumerate(distances[:10]):  # Hiển thị 10 điểm đầu tiên để dễ theo dõi
        print(f"Điểm {i}: Khoảng cách = {dist:.4f}, Lớp = {iris.target_names[train_labels[i]]}")
    print("... (và các điểm khác)\n")
    
    # Bước 2: Lấy k điểm gần nhất
    k_indices = np.argsort(distances)[:k]
    k_distances = distances[k_indices]
    k_labels = train_labels[k_indices]
    print(f"Bước 2: {k} điểm gần nhất:")
    for i, (dist, label) in enumerate(zip(k_distances, k_labels)):
        print(f"Điểm {i+1}: Khoảng cách = {dist:.4f}, Lớp = {iris.target_names[label]}\n")
    
    # Bước 3: Bỏ phiếu để quyết định lớp
    votes = np.bincount(k_labels)
    predicted_class = np.argmax(votes)
    print(f"Bước 3: Kết quả bỏ phiếu - Số phiếu cho mỗi lớp:")
    for i, count in enumerate(votes):
        print(f"Lớp {iris.target_names[i]}: {count} phiếu")
    print(f"Lớp dự đoán: {iris.target_names[predicted_class]}\n")
    
    return predicted_class

# Hàm menu
def show_menu():
    print("=== Menu ===")
    print("a. KNN")
    print("b. SVM")
    print("c. Decision Tree")
    print("d. Random Forest")
    print("q. Thoát")
    choice = input("Chọn một tùy chọn (a, b, c, d, q): ")
    return choice

# Vòng lặp menu
while True:
    choice = show_menu()
    
    if choice == 'a':
        print("\nBạn đã chọn KNN\n")
        while True:
            sample_input = input("Nhập mẫu mới (4 giá trị cách nhau bằng dấu cách, hoặc 'back' để quay lại menu): ")
            if sample_input.lower() == 'back':
                break
            try:
                sample = np.array([[float(x) for x in sample_input.split()]])
                if len(sample[0]) != 4:
                    print("Vui lòng nhập đúng 4 giá trị!")
                    continue
                
                # Thực hiện dự đoán từng bước cho kNN
                predicted_class = predict_with_steps(knn, sample[0], X_train, y_train, k=3)
                print(f"Kết quả cuối cùng: Dự đoán lớp cho mẫu mới: {iris.target_names[predicted_class]}\n")
                
            except ValueError:
                print("Vui lòng nhập số hợp lệ!")
    
    elif choice == 'q':
        print("Thoát chương trình!")
        break
    
    else:
        print("Tùy chọn chưa được triển khai. Vui lòng chọn lại!\n")
