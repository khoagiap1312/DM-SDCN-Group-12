# Đồ án Clustering: Structural Deep Clustering Network (SDCN)

Bo et al., WWW 2020, [arXiv 2002.01633](https://arxiv.org/abs/2002.01633). Nhóm 3 người: **NKhoa, GKhoa, Quân**.

## 1. Đề yêu cầu gì

| Phần | Nội dung                                                                         | Điểm |
| ----- | --------------------------------------------------------------------------------- | ------ |
| A     | Bối cảnh, động lực, đóng góp                                              | 10%    |
| A     | Phương pháp: ký hiệu, kiến trúc, công thức, lý thuyết, độ phức tạp | 20%    |
| A     | Phê bình: ≥3 điểm mạnh, ≥2 hạn chế, giả định, ≥2 hướng mở         | 15%    |
| B     | Cài đúng thuật toán, so với kết quả bài báo                             | 20%    |
| B     | Phân tích sai lệch + ablation tự thiết kế                                   | 15%    |
| B     | Dữ liệu mới không có trong bài + phân tích                                | 15%    |
|       | W&B, chất lượng báo cáo và mã nguồn                                       | 5%     |

**Luật cứng**

- Python ≥ 3.9; được dùng numpy, scipy, scikit-learn, torch, networkx. Thư viện khác cho tiền xử lý phải xin giảng viên.
- Tự cài SDCN từ đầu; code tác giả chỉ để đối chiếu.
- Notebook viết bằng marimo; notebook không chạy được thì không được chấm.
- Đề ghi xuất bản lên Molab. **Nhóm dùng Google Colab thay thế**: viết bằng marimo (`.py`), xuất sang `.ipynb` bằng `marimo export ipynb` để chạy và chia sẻ trên Colab.
- Log mọi thực nghiệm lên W&B công khai.
- Nộp 1 link GitHub public trên Moodle. Có thi vấn đáp.

## 2. Hiểu nhanh bài báo

Deep clustering thường chỉ học từ đặc trưng của từng mẫu. SDCN thêm **quan hệ giữa các mẫu** (đồ thị) bằng GCN.

| Thành phần                    | Làm gì                                                                                                               |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Đồ thị KNN                   | Nối mỗi mẫu với K mẫu giống nhất (heat kernel hoặc dot product). Dữ liệu đồ thị thì dùng cạnh có sẵn |
| Autoencoder (d-500-500-2000-10) | Học đặc trưng H từ dữ liệu                                                                                      |
| GCN cùng kích thước         | Lan truyền đặc trưng trên đồ thị                                                                               |
| Delivery operator               | Trộn từng tầng: (1−ε)·Z + ε·H, ε = 0.5                                                                        |
| Dual self-supervised            | Q từ autoencoder sinh phân phối đích P; P dạy cả Q lẫn Z                                                       |

Hàm mất mát: `L = L_res + 0.1·KL(P‖Q) + 0.01·KL(P‖Z)`. Nhãn cuối lấy argmax của Z.

## 3. Phạm vi: cốt lõi

| Thực nghiệm             | Nội dung                                                                                   |
| ------------------------- | ------------------------------------------------------------------------------------------- |
| **TN1: Bảng 2**    | SDCN, SDCN_Q và baseline trên 6 tập; trung bình ± độ lệch chuẩn của 10 lần chạy |
| **TN2: Biến thể** | Hình 2 (bỏ delivery operator; thay GCN bằng MLP) và Bảng 3 (1–4 tầng GCN)            |
| Ablation tự thiết kế   | Những thứ bài chưa thử, xem giai đoạn 3                                              |
| Dữ liệu mới            | Cora (đồ thị) và Fashion-MNIST lấy mẫu 10.000 ảnh (KNN)                              |

- Baseline tự chạy: K-means, AE + K-means, DEC, IDEC. GAE nếu còn thời gian.
- VGAE, DAEGC: trích số từ bài, ghi rõ là không chạy lại.
- Độ đo: ACC, NMI, ARI, macro-F1.
- Bài đã có sẵn thử nghiệm ε, K và số tầng, nên các thử nghiệm đó **không tính** là ablation tự thiết kế.

**Ghi trong báo cáo:** lý do chọn hai thực nghiệm này.

## 4. Phân công và kế hoạch

| Người | Vai trò                      | Phần báo cáo                                                 |
| ------- | ----------------------------- | --------------------------------------------------------------- |
| NKhoa   | Thuật toán và tối ưu     | Phương pháp, lý thuyết, độ phức tạp                    |
| GKhoa   | Dữ liệu, baseline, repo     | Thực nghiệm tái hiện, ablation                              |
| Quân   | Thực nghiệm và phân tích | Tóm tắt, giới thiệu, phê bình, dữ liệu mới, kết luận |

Số ngày là đề xuất; chỉnh theo hạn nộp trên Moodle.

### Giai đoạn 1: Đọc bài và dựng nền (ngày 1–3)

- [ ] **Cả nhóm:** đọc bài, thống nhất ký hiệu và tên hàm
- [x] **NKhoa:** pseudo-code; autoencoder và pretrain (30 epoch, lr 1e-3)
- [x] **GKhoa:** dựng repo, W&B; tải 6 tập; dựng đồ thị KNN
- [x] **Quân:** nháp bối cảnh, phương pháp tiền nhiệm (DEC, IDEC, GAE), khung IEEE

**Mốc:** load được 6 tập, autoencoder pretrain chạy.

### Giai đoạn 2: Cài đặt và tái hiện (ngày 4–9)
- [x] **NKhoa:** `model.py` đầy đủ, chạy đúng trên ACM và USPS (hạn ngày 6)
- [x] **NKhoa:** đối chiếu với code tác giả
- [x] **GKhoa:** `metrics.py`, K-means, AE, DEC, IDEC (dùng lại autoencoder của NKhoa)
- [x] **Quân:** TN1, bảng bài báo / nhóm / độ lệch tương đối

**Mốc:** notebook 01 chạy sạch. *(Chưa đạt: notebook 01 và 03 mới là khung TODO.)*

### Giai đoạn 3: Biến thể, ablation, dữ liệu mới (ngày 10–14)

- [x] **Quân:** TN2 và notebook 03 *(đã chạy sạch trên Colab T4, đủ ảnh & JSON/CSV)*
- [x] **NKhoa:** ablation loss: α = 0; β = 0; không pretrain autoencoder *(kết quả trong `notebooks/02_ablation_study.ipynb`, 240 run trên W&B)*
- [x] **GKhoa:** ablation đồ thị: heat kernel / dot product / cosine; KNN và mutual KNN; bỏ ngẫu nhiên một phần cạnh *(kết quả trong `notebooks/02_ablation_study.ipynb`, 270 run trên W&B, 2 hình trong `figures/`)*
- [x] **Quân:** phân tích phê bình *(hoàn thiện đầy đủ dẫn chứng trong `report/sections/03_critique.tex`)*

**Mốc:** đủ 3 notebook, mọi số liệu có trên W&B.

### Giai đoạn 4: Báo cáo và đóng gói (ngày 15–18)
- [x] **NKhoa:** mục Phương pháp, sơ đồ, Định lý 1–2, độ phức tạp *(trong `report/sections/02_method.tex`)*
- [x] **GKhoa:** mục Thực nghiệm, README, `requirements.txt`, gắn link Colab/W&B *(đã hoàn thiện mục Ablation trong `04a_experiments.tex` và bảng ánh xạ trong `README.md`)*
- [x] **Quân:** các mục còn lại (`00_abstract.tex`, `04b_new_dataset.tex`, `05_conclusion.tex`), ghép `Report.pdf`
- [ ] **Cả nhóm:** chạy lại từ môi trường sạch trên nhánh `main` (Colab: Restart and run all, lưu output `02_ablation_study.ipynb`), mở thử link ẩn danh, ôn vấn đáp, nộp

## 5. Cấu trúc repo

```text
Group_ID/
├── README.md                    GKhoa
├── Report.pdf                   Quân ghép
├── requirements.txt             GKhoa
├── paper/paper.pdf              GKhoa
├── notebooks/
│   ├── 01_main_experiments.py   Quân (kèm bản .ipynb cho Colab)
│   ├── 02_ablation_study.py     NKhoa + GKhoa (kèm .ipynb)
│   └── 03_new_dataset.py        Quân (kèm .ipynb)
├── src/
│   ├── model.py                 NKhoa
│   ├── train.py                 NKhoa
│   ├── baselines.py             GKhoa
│   ├── data.py                  GKhoa
│   ├── metrics.py               GKhoa
│   └── utils.py                 GKhoa
└── data/                        dữ liệu lớn để Hugging Face hoặc Kaggle
```

## 6. Nội dung từng file

Tên hàm là đề xuất của nhóm.

| File                       | Phải có                                                                                                                       |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `model.py`               | `AutoEncoder`, `GCNLayer`, `SDCN(eps, n_layers, use_delivery, use_gcn)`; `forward` trả X̂, Q, Z                       |
| `train.py`               | `pretrain_ae`, khởi tạo tâm cụm bằng K-means (20 lần), `target_distribution`, `train_sdcn(alpha, beta, epochs, lr)` |
| `baselines.py`           | K-means, AE + K-means, DEC, IDEC                                                                                                |
| `data.py`                | `load_dataset(name)` trả (X, y, adj); `knn_graph(X, k, method)`; chuẩn hoá D^-½(A+I)D^-½ dạng sparse                  |
| `metrics.py`             | ACC (Hungarian), NMI, ARI, macro-F1 sau khi ghép nhãn                                                                         |
| `utils.py`               | cố định seed, log W&B, hàm vẽ                                                                                              |
| `01_main_experiments.py` | TN1, TN2                                                                                                                        |
| `02_ablation_study.py`   | Mỗi ablation: giả thuyết, kết quả, nhận xét                                                                              |
| `03_new_dataset.py`      | Cora và Fashion-MNIST                                                                                                          |
| `README.md`              | Tên + MSSV, phân công, cách chạy, bảng notebook / Colab / W&B, nguồn dữ liệu và SHA-256                               |
| `Report.pdf`             | IEEE conference, 10–15 trang, bài gốc + ≥5 tài liệu                                                                       |

**Thiết lập huấn luyện theo bài**

| Tập     | Mẫu  | Lớp | Chiều | Đồ thị | Epoch | lr   | ACC của SDCN |
| -------- | ----- | ---- | ------ | --------- | ----- | ---- | ------------- |
| USPS     | 9298  | 10   | 256    | KNN       | 200   | 1e-3 | 78.08         |
| HHAR     | 10299 | 6    | 561    | KNN       | 200   | 1e-3 | 84.26         |
| Reuters  | 10000 | 4    | 2000   | KNN       | 200   | 1e-4 | 77.15         |
| ACM      | 3025  | 3    | 1870   | có sẵn  | 50    | 1e-3 | 90.45         |
| DBLP     | 4058  | 4    | 334    | có sẵn  | 50    | 1e-3 | 68.05         |
| Citeseer | 3327  | 6    | 3703   | có sẵn  | 50    | 1e-4 | 65.96         |

Dữ liệu và đồ thị: link Google Drive trong [repo tác giả](https://github.com/bdy9527/SDCN). Chỉ lấy dữ liệu, không chép code.

**Chỗ bài ghi chưa rõ (dùng cho phân tích sai lệch)**

- Mục thiết lập tham số không nêu K dùng cho Bảng 2.
- Bài ghi batch size 256, nhưng GCN cần cả đồ thị. Kiểm tra code tác giả xem huấn luyện thế nào.

## 7. Điểm mạnh, hạn chế (nháp cho mục phê bình)

**Điểm mạnh**

- Kết hợp được đặc trưng và cấu trúc, huấn luyện end-to-end.
- Delivery operator giảm over-smoothing (ε = 0 cho kết quả kém nhất).
- SDCN hoặc SDCN_Q đứng đầu trên cả 6 tập.

**Hạn chế**

- Phải biết trước số cụm.
- Phụ thuộc chất lượng đồ thị: trên Reuters, SDCN (ACC 77.15) thua SDCN_Q (79.30), tác giả cho là do đồ thị KNN nhiễu.
- Chứng minh lý thuyết giả định hàm kích hoạt tuyến tính và ma trận trọng số đơn vị.
- Phân tích độ phức tạp đáng ngờ: số hạng của autoencoder viết thành tích bình phương kích thước các tầng, và không tính chi phí dựng đồ thị KNN. Nhóm nên tự phân tích lại.

## 8. Rủi ro

| Rủi ro                                            | Cách xử lý                                              |
| -------------------------------------------------- | ---------------------------------------------------------- |
| `model.py` trễ                                  | Hạn bản chạy được là ngày 6                        |
| Số lệch nhiều                                   | Kiểm tra pretrain, K, chuẩn hoá đồ thị, seed         |
| 10 lần chạy × nhiều cấu hình tốn thời gian | Dùng GPU (Colab), lưu autoencoder đã pretrain          |
| Link dữ liệu hỏng                               | Tải sớm ở giai đoạn 1, tự lưu bản sao kèm SHA-256 |
