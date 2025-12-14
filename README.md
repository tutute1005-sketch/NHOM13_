Đề tài: Ứng dụng kỹ thuật học máy trong nhận dạng biển số xe
Học phần: Trí tuệ nhân tạo

Nhóm thực hiện: 13

Giảng viên hướng dẫn: ThS. Trần Thanh Huân

1. Giới thiệu (Introduction)
   Dự án này xây dựng một hệ thống nhận diện biển số xe (bao gồm cả ô tô và xe máy, biển 1 hàng và 2 hàng) trong môi trường kho bãi/bãi giữ xe. Hệ thống sử dụng kỹ thuật xử lý ảnh với thư viện OpenCV và thuật toán học máy K-Nearest Neighbors (KNN) để phân loại ký tự.

Chương trình được viết bằng ngôn ngữ Python.

2. Cài đặt và Sử dụng (Installation & Usage)
   Yêu cầu hệ thống
   Python 3.x

Các thư viện cần thiết (xem file requirements.txt): OpenCV, Numpy...

Hướng dẫn chạy chương trình
Kiểm tra trên ảnh tĩnh:

Chạy file Image.py.

Lưu ý: Cần thay đổi đường dẫn ảnh đầu vào trong code (thư mục data/image/) để kiểm tra các ảnh khác nhau.

Kiểm tra trên video:

Chạy file Video.py.

Lưu ý: Video đầu vào nên có độ phân giải 1920x1080 để đạt độ chính xác tốt nhất.

Huấn luyện mô hình (Training):

File GenData.py được sử dụng để tạo dữ liệu huấn luyện cho thuật toán KNN.

Đầu vào: File ảnh training_chars.png (chứa các mẫu ký tự).

Đầu ra: Tạo ra 2 file classifications.txt (nhãn) và flattened_images.txt (dữ liệu pixel).

Module xử lý ảnh:

File Preprocess.py chứa các hàm tiền xử lý ảnh (xám hóa, khử nhiễu, tách biên...).

3. Quy trình thuật toán (Methodology)
   Hệ thống hoạt động dựa trên 3 giai đoạn chính:

Phát hiện vùng biển số (License Plate Detection)

Phân đoạn kí tự (Character Segmentation)

Nhận dạng kí tự (Character Recognition)

Giai đoạn 1: Phát hiện và tách biển số
Sử dụng các kỹ thuật xử lý ảnh để tách vùng chứa biển số ra khỏi nền:

Chuyển ảnh sang thang độ xám (Gray scaling).

Tăng độ tương phản dùng phép toán hình thái học (Morphology: Top Hat & Black Hat).

Giảm nhiễu bằng bộ lọc Gauss (Gaussian Blur).

Nhị phân hóa ảnh bằng ngưỡng động (Adaptive Threshold).

Phát hiện biên cạnh bằng thuật toán Canny.

Tìm Contour và lọc các vùng có tỷ lệ cạnh/diện tích phù hợp với biển số xe.

Giai đoạn 2: Phân tách kí tự
Sau khi đã cắt được ảnh biển số:

Xoay ảnh: Tính toán góc nghiêng dựa trên tọa độ các đỉnh và xoay biển số về phương thẳng đứng.

Tách dòng (với biển 2 hàng): Phân loại kí tự thuộc dòng trên hay dòng dưới.

Tách kí tự: Tìm contour của từng kí tự (vùng trắng trên nền đen), vẽ khung bao quanh và cắt rời từng kí tự để đưa vào nhận diện.

Giai đoạn 3: Nhận dạng kí tự với KNN
Chuẩn hóa: Mọi kí tự cắt ra được resize về kích thước chuẩn 20x30 pixels.

Huấn luyện: Dữ liệu huấn luyện bao gồm các mẫu chữ số (0-9) và chữ cái (A-Z) được gán nhãn mã ASCII.

Dự đoán: Thuật toán KNN sẽ so sánh ảnh kí tự đầu vào với tập dữ liệu mẫu để tìm ra kí tự "láng giềng" gần nhất và trả về kết quả.

4. Kết quả thực nghiệm (Results)
   Dưới đây là bảng thống kê độ chính xác của mô hình trên tập dữ liệu kiểm thử của nhóm:

Bảng 1: Tỷ lệ phát hiện đúng vùng biển số | Loại biển | Tổng số ảnh | Số biển tìm thấy | Tỉ lệ (%) | |:---:|:---:|:---:|:---:| | Biển 1 hàng | 370 | 182 | 49.2% | | Biển 2 hàng | 2349 | 924 | 39.3% |

(Lưu ý: Kết quả bị ảnh hưởng bởi điều kiện ánh sáng, góc chụp và độ phản quang của biển số)

5. Kết luận & Hướng phát triển
   Ưu điểm
   Mô hình nhẹ, tốc độ xử lý nhanh, có thể chạy trên máy cấu hình thấp.

Dễ dàng cài đặt và tùy biến.

Áp dụng tốt các kiến thức cơ bản về Xử lý ảnh và Học máy.

Nhược điểm
Độ chính xác chưa cao khi gặp ảnh bị lóa sáng, mờ hoặc góc nghiêng quá lớn.

Thuật toán KNN phải duyệt qua toàn bộ tập dữ liệu train nên sẽ chậm đi nếu bộ dữ liệu quá lớn.

Hướng phát triển
Nâng cấp thuật toán nhận diện sang CNN (Convolutional Neural Networks) hoặc sử dụng YOLO để tăng độ chính xác.

Cải thiện bộ tiền xử lý ảnh để chống lóa và khử nhiễu tốt hơn trong điều kiện ban đêm.

Nhóm 13 - Khoa CNTT - Đại học Công nghiệp Hà Nội
