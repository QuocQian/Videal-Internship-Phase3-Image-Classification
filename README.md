# Videal-Internship-Phase3-Image-Classification
# Báo cáo Thực tập Phase 3: Nghiên cứu Mạng Neural trong Nhận dạng Ảnh

* **Sinh viên thực hiện:** Phạm Quốc Quân  
* **Mã sinh viên:** 22A1001D0274  
* **Đơn vị đào tạo:** Khoa Công nghệ Thông tin – Trường Đại học Mở Hà Nội  
* **Nội dung:** Thực hành xây dựng mạng CNN cơ bản trên tập dữ liệu CIFAR-10 và ứng dụng kiến trúc học sâu hiện đại Vision Transformer (ViT) trên tập dữ liệu CIFAR-100.

---

## 1. Cấu trúc Repository

* `notebooks/3_1_CNN_CIFAR10.ipynb`: Cài đặt mạng CNN cơ bản trên tập CIFAR-10.
* `notebooks/3_2_ViT_CIFAR100.ipynb`: Fine-tune Vision Transformer (ViT) trên tập CIFAR-100.
* `results/cifar10_learning_curve.png`: Biểu đồ Loss và Accuracy của mô hình CNN.
* `results/cifar100_eval_results.png`: Biểu đồ đánh giá mô hình ViT trên CIFAR-100.
* `README.md`: Báo cáo tổng hợp lý thuyết và kết quả thực nghiệm.

---

## 2. Phần 3.1: Cài đặt mạng CNN cơ bản với dữ liệu CIFAR-10

### 2.1. Tổng quan dữ liệu và tiền xử lý

* **Bộ dữ liệu:** CIFAR-10 gồm 60.000 ảnh màu RGB kích thước $32 \times 32$ chia thành 10 lớp đối tượng (50.000 ảnh huấn luyện, 10.000 ảnh kiểm thử).
* **Tăng cường dữ liệu (Data Augmentation):** Áp dụng lật ngang ngẫu nhiên (`RandomHorizontalFlip`), cắt ngẫu nhiên có đệm biên (`RandomCrop(32, padding=4)`) và chuẩn hóa giá trị pixel theo độ lệch chuẩn của tập dữ liệu để giảm hiện tượng quá khớp (Overfitting).

### 2.2. Kiến trúc mô hình BasicCNN

Mô hình được xây dựng bằng thư viện PyTorch gồm 2 phần chính:

* **Khối trích xuất đặc trưng (Feature Extractor):** 3 khối tích chập liên tiếp (`Conv2d` kernel $3 \times 3$, `BatchNorm2d`, hàm kích hoạt `ReLU` và `MaxPool2d` $2 \times 2$), tăng dần số kênh đặc trưng từ $3 \rightarrow 32 \rightarrow 64 \rightarrow 128$ và giảm kích thước không gian từ $32 \times 32 \rightarrow 4 \times 4$.
* **Khối phân loại (Classifier):** Làm phẳng tensor (`Flatten`), áp dụng `Dropout(0.5)` và 2 lớp kết nối đầy đủ (`Linear(2048, 256)` $\rightarrow$ `Linear(256, 10)`).

### 2.3. Kết quả thực nghiệm (15 Epochs)

* **Hàm mất mát (Cross-Entropy Loss):** `0.6608`
* **Độ chính xác trên tập kiểm thử (Test Accuracy):** `78.62%`

![Biểu đồ huấn luyện CIFAR-10](results/cifar10_learning_curve.png)

---

## 3. Phần 3.2: Nghiên cứu Vision Transformer (ViT) & Ứng dụng trên CIFAR-100

### 3.1. Cơ sở lý thuyết kiến trúc Vision Transformer (ViT)

Khác với mạng tích chập truyền thống (CNN) xử lý thông tin dựa trên các vùng lân cận cục bộ (Local Receptive Field), **Vision Transformer (ViT)** áp dụng trực tiếp kiến trúc Transformer từ xử lý ngôn ngữ tự nhiên sang thị giác máy tính:

1. **Chia mảnh ảnh (Patch Embedding):** Ảnh đầu vào được chia thành lưới các mảnh vuông không chồng lấn kích thước $16 \times 16$ pixel, sau đó trải phẳng và chiếu tuyến tính thành chuỗi các vector đặc trưng.
2. **Mã hóa vị trí (Positional Embedding):** Bổ sung thông tin tọa độ không gian của từng mảnh ảnh và thêm một token phân loại đặc biệt (`[CLS]`) vào đầu chuỗi.
3. **Transformer Encoder:** Sử dụng cơ chế **Multi-Head Self-Attention (MHSA)** kết hợp mạng truyền thẳng (MLP) và chuẩn hóa lớp (LayerNorm), cho phép mô hình học mối quan hệ ngữ cảnh toàn cục (Global Context) giữa tất cả các vùng trên bức ảnh ngay từ lớp đầu tiên.

### 3.2. Thực nghiệm Fine-tuning trên CIFAR-100

* **Bộ dữ liệu:** CIFAR-100 gồm 60.000 ảnh màu chia thành 100 lớp đối tượng tinh vi (500 ảnh huấn luyện và 100 ảnh kiểm thử cho mỗi lớp).
* **Mô hình Pre-trained:** Sử dụng trọng số tiền huấn luyện `google/vit-base-patch16-224-in21k` từ thư viện Hugging Face Transformers, thay thế lớp đầu ra (Classification Head) thành 100 lớp và tinh chỉnh toàn bộ mạng trên GPU T4 của Google Colab (3 Epochs, `learning_rate=2e-4`, độ chính xác hỗn hợp `fp16`).

### 3.3. Kết quả đánh giá trên tập Test CIFAR-100

* **Độ chính xác phân loại (Top-1 Test Accuracy):** `90.98%`
* **Nhận xét:** Nhờ tận dụng trọng số tiền huấn luyện quy mô lớn và cơ chế Self-Attention toàn cục, mô hình ViT hội tụ rất nhanh chỉ sau 3 epoch và đạt độ chính xác cao trên bài toán phân loại 100 lớp vốn có số lượng mẫu huấn luyện hạn chế trên mỗi lớp.

---

## 4. Hướng dẫn chạy lại mã nguồn trên Google Colab

Nhấn trực tiếp vào các liên kết dưới đây để mở và chạy thử nghiệm từng phần trên môi trường Google Colab (khuyến nghị bật **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**):

* **Notebook 3.1 (CNN - CIFAR-10):** (https://colab.research.google.com/github/QuocQian/Videal-Internship-Phase3-Image-Classification/blob/main/notebooks/3_1_CNN_CIFAR10.ipynb)
* **Notebook 3.2 (ViT - CIFAR-100):** (https://colab.research.google.com/github/QuocQian/Videal-Internship-Phase3-Image-Classification/blob/main/notebooks/3_2_ViT_CIFAR100.ipynb)