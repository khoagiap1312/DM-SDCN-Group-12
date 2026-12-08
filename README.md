# DM-SDCN-Group-12

Đồ án môn **Khai thác dữ liệu và ứng dụng**. Repository này là nơi phát triển,
thực nghiệm và báo cáo các thí nghiệm của nhóm về SDCN.

## Thành viên

| Thành viên | MSSV | Phụ trách |
| --- | --- | --- |
| Giáp Đăng Khoa (GKhoa) | 24127186 | Dữ liệu, baseline, repository, W&B, ablation đồ thị |
| [Họ tên NKhoa] | [MSSV] | Thuật toán lõi (`model.py`, `train.py`), ablation loss |
| [Họ tên Quân] | [MSSV] | Thực nghiệm chính, dữ liệu mới, báo cáo IEEE |

## Môi trường và nguyên tắc

- Toàn bộ thực nghiệm chạy trên **Google Colab với GPU T4**, sử dụng notebook
  `.ipynb`. Không sử dụng marimo hoặc Molab.
- Theo dõi thực nghiệm bằng Weights & Biases (W&B); project W&B sẽ được công
  khai. Không lưu API key hoặc thông tin xác thực trong repository.
- Python >= 3.9. Các thư viện dự kiến được liệt kê trong
  [`requirements.txt`](requirements.txt).
- Các hàm và lớp quan trọng cần có type hints và Google-style docstring gồm mục
  đích, `Args` và `Returns`.
- Tự triển khai theo tài liệu tham khảo; không sao chép mã nguồn gốc của tác giả.
- Đặt bài báo gốc trong `paper/` (không commit nếu chưa có quyền phân phối).

## Cấu trúc

```text
.
├── data/                 # Dữ liệu cục bộ; không commit dữ liệu thực nghiệm
├── figures/              # Hình sinh ra trong quá trình thực nghiệm
├── notebooks/            # Notebook chạy trên Google Colab
├── paper/                # Bài báo tham khảo
└── src/                  # Mã nguồn mô hình, huấn luyện, dữ liệu và đánh giá
```

### Notebook thực nghiệm

- `notebooks/01_main_experiments.ipynb`: TN1 (Bảng 2 trên sáu tập dữ liệu) và
  TN2 (các biến thể Hình 2, Bảng 3).
- `notebooks/02_ablation_study.ipynb`: ablation tự thiết kế cho loss và đồ thị.
- `notebooks/03_new_dataset.ipynb`: đánh giá trên Cora và Fashion-MNIST (10k).

Các notebook là khung thực nghiệm ban đầu. Cần điền cấu hình, tập dữ liệu và
phần triển khai trước khi chạy; không chứa kết quả giả định.

## Thiết lập trên Colab

Mở notebook mong muốn bằng Google Colab, clone hoặc tải repository vào runtime,
sau đó cài dependencies:

```bash
pip install -r requirements.txt
```

Lưu API key W&B trong Colab Secrets (ví dụ `WANDB_API_KEY`), không ghi trực tiếp
vào notebook. Dữ liệu tải về nên được lưu trong runtime hoặc Google Drive, không
commit vào `data/`.

## Các thư mục chính

- `src/model.py`, `src/train.py`: mô hình và quy trình huấn luyện.
- `src/baselines.py`: các baseline so sánh.
- `src/data.py`: tải, tiền xử lý và chuẩn bị dữ liệu.
- `src/metrics.py`: các chỉ số đánh giá.
- `src/utils.py`: tiện ích dùng chung.
