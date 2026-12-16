# DM-SDCN-Group-12

Đồ án môn **Khai thác dữ liệu và ứng dụng**. Repository này là nơi phát triển,
thực nghiệm và báo cáo các thí nghiệm của nhóm về SDCN.

## Thành viên

| Thành viên | MSSV | Phụ trách |
| --- | --- | --- |
| Giáp Đăng Khoa | 24127186 | Dữ liệu, baseline, repository, W&B, ablation đồ thị |
| Nguyễn Hoàng Đăng Khoa | 24127187 | Thuật toán lõi (`model.py`, `train.py`), ablation loss |
| Trần Ngọc Quân | 24127518 | Thực nghiệm chính, dữ liệu mới, báo cáo IEEE |

## Môi trường và nguyên tắc

- Toàn bộ thực nghiệm chạy trên **Google Colab với GPU T4**, sử dụng notebook
  `.ipynb`. Không sử dụng marimo hoặc Molab.
- Theo dõi thực nghiệm bằng Weights & Biases (W&B) tại project công khai
  [`dm-sdcn-group-12`](https://wandb.ai/khoagiap1312-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/dm-sdcn-group-12).
  Không lưu API key hoặc thông tin xác thực trong repository.
- Python >= 3.9. Các thư viện sử dụng được liệt kê trong
  [`requirements.txt`](requirements.txt).
- Các hàm và lớp quan trọng cần có type hints và Google-style docstring gồm mục
  đích, `Args` và `Returns`.
- Tự triển khai theo tài liệu tham khảo; không sao chép mã nguồn gốc của tác giả.
- Bài báo gốc (giấy phép CC-BY 4.0) được lưu tại [`paper/paper.pdf`](paper/paper.pdf).

## Cấu trúc

```text
.
├── README.md             # Chỉ mục: thành viên, phân công, bảng ánh xạ Colab/W&B, SHA-256
├── Report.pdf            # Báo cáo hoàn chỉnh (chuẩn IEEE conference)
├── requirements.txt      # Thư viện Python cần thiết
├── data/                 # Dữ liệu cục bộ; không commit dữ liệu thực nghiệm
├── docs/                 # Quy ước ký hiệu, pseudo-code và phân tích đối chiếu
├── figures/              # Hình sinh ra trong quá trình thực nghiệm (mse200/, new_dataset/, ablation)
├── notebooks/            # Notebook chạy trên Google Colab
├── paper/                # Bài báo tham khảo (paper.pdf)
├── report/               # Mã nguồn LaTeX của Report.pdf
├── src/                  # Mã nguồn mô hình, huấn luyện, dữ liệu và đánh giá
└── tests/                # Bộ kiểm thử tự động cho toàn bộ mô-đun trong src/
```

### Bảng ánh xạ Notebook – Google Colab – Weights & Biases

| Notebook | Nội dung | Link Google Colab (`main`) | Bộ lọc trên W&B ([`dm-sdcn-group-12`](https://wandb.ai/khoagiap1312-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/dm-sdcn-group-12)) |
| --- | --- | --- | --- |
| [`01_main_experiments.ipynb`](notebooks/01_main_experiments.ipynb) | TN1 (Bảng 2, 6 tập) & TN2 (Hình 2, Bảng 3, chẩn đoán) | [Mở trên Colab](https://colab.research.google.com/github/khoagiap1312/DM-SDCN-Group-12/blob/main/notebooks/01_main_experiments.ipynb) | Tag `mse200` + `tn1` / `tn2` (nhóm `tn1-mse200-*`, `tn2-mse200-*`) |
| [`02_ablation_study.ipynb`](notebooks/02_ablation_study.ipynb) | Ablation tự thiết kế: hàm mất mát (240 runs) & đồ thị (270 runs) | [Mở trên Colab](https://colab.research.google.com/github/khoagiap1312/DM-SDCN-Group-12/blob/main/notebooks/02_ablation_study.ipynb) | Tag `ablation-loss` và `ablation-graph` (`ablation-graph-knn`, `ablation-graph-drop`) |
| [`03_new_dataset.ipynb`](notebooks/03_new_dataset.ipynb) | Đánh giá tổng quát hóa trên `Cora` & `Fashion-MNIST 10k` (TN3) | [Mở trên Colab](https://colab.research.google.com/github/khoagiap1312/DM-SDCN-Group-12/blob/main/notebooks/03_new_dataset.ipynb) | Tag `tn3`, `new_dataset`, `mse200` (nhóm `tn3-mse200-*`) |

## Thiết lập trên Colab

Mở notebook mong muốn bằng Google Colab, clone hoặc tải repository vào runtime,
sau đó cài dependencies:

```bash
pip install -r requirements.txt
```

Lưu API key W&B trong Colab Secrets (ví dụ `WANDB_API_KEY`), không ghi trực tiếp
vào notebook. Hàm `src.utils.init_wandb()` tự động đọc key từ Colab Secrets hoặc
biến môi trường. Dữ liệu tải về nên được lưu trong runtime hoặc Google Drive,
không commit vào `data/`.

## Lưu trữ kết quả & checkpoint thực nghiệm (Google Drive)

Toàn bộ checkpoint tiền huấn luyện, kết quả thô JSON/CSV và hình ảnh thực nghiệm (cấu hình chuẩn `mse200`) được lưu trữ công khai để đối chiếu trực tiếp tại:

- **Google Drive:** [`DM-SDCN-Group-12`](https://drive.google.com/drive/folders/1Phaumef3SlEurbKgkois562MlQgbKnKn)
  - `checkpoints/`: 80 điểm kiểm tra tiền huấn luyện Autoencoder (`*_ae_seed0..9.pt`: 60 cho 6 tập benchmark chuẩn + 20 cho `Cora` và `Fashion-MNIST 10k`).
  - `results/`: 23 tệp kết quả thô JSON/CSV của TN1, TN2 (`mse200`), 4 chẩn đoán định lượng (`diag_*`) và TN3 (`tn3_*`).
  - `figures/`: 10 hình/bảng ảnh độ phân giải cao (300 DPI) của TN1/TN2 (`tn1_*`, `tn2_*`) và TN3 (`tn3_*`), kèm 2 hình ablation đồ thị (`ablation_graph_knn.png`, `ablation_graph_edge_drop.png`) trong `figures/` của repository.
- **Đối chiếu từng seed trên W&B:** Lọc theo tag `mse200` trong project [`dm-sdcn-group-12`](https://wandb.ai/khoagiap1312-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/dm-sdcn-group-12).

## Dữ liệu và kiểm tra toàn vẹn (SHA-256)

Sáu tập dữ liệu benchmark gốc (`USPS`, `HHAR`, `Reuters`, `ACM`, `DBLP`,
`Citeseer`) được trích xuất từ nguồn Google Drive trong repository của tác giả
SDCN (`bdy9527/SDCN`, chỉ lấy dữ liệu thô dạng `.txt`, loại bỏ mã nguồn và
trọng số pretrain `.pkl`). Để tránh hỏng link và tải nhanh trên Google Colab,
nhóm sao lưu bản dữ liệu sạch tại Hugging Face Dataset công khai:

- **Hugging Face mirror:** [`gikey1312/sdcn-datasets`](https://huggingface.co/datasets/gikey1312/sdcn-datasets) (`sdcn_datasets.zip`, 26.38 MB)
- **Tự động tải và kiểm tra SHA-256:** `src.data.load_dataset(name)` tự tải về
  `data/raw/`, kiểm tra SHA-256, chuẩn hóa nhãn về `0..K-1`, dựng đồ thị KNN
  (cho `usps`, `hhar`, `reut`) và chuẩn hóa thưa `D~^{-1/2}(A+I)D~^{-1/2}`.
- **Lưu ý thực tế từ dữ liệu gốc:** `dblp.txt` có 4.057 mẫu (bài báo in 4.058),
  `usps.txt` nằm trong `[0, 1]` (bài báo ghi `[0, 2]`), và nhãn gốc của `hhar`,
  `cite` đánh số `1..6` (được tự động ánh xạ về `0..5` trong `load_dataset`).

### Mã kiểm tra SHA-256

| File | Vai trò | SHA-256 |
| --- | --- | --- |
| `sdcn_datasets.zip` | Bản nén sạch 15 file `.txt` trên Hugging Face | `452c32f9b9e72f0ceeca86f6b60a16a6b7a5c17f67e76335c281636ad47130bf` |
| `data.zip` | File gốc từ Drive tác giả (chỉ trích `.txt`) | `d265ee9647ee4a3db60daf1b6dcd77a21f046416b8c3842299e02b3f61f80cc9` |
| `graph.zip` | File gốc từ Drive tác giả (chỉ trích 3 đồ thị gốc) | `08c43c0320a6f1eff9690a1780029916e230304a7f19fc2109bd5a0dcbf2b1c7` |

<details>
<summary>SHA-256 của 15 file dữ liệu <code>.txt</code> trong <code>sdcn_datasets.zip</code></summary>

| File | SHA-256 |
| --- | --- |
| `acm.txt` | `d17f923ab9ba3cd3e835441075095603bafd5db2b5a1171c0d8a81e4de265659` |
| `acm_graph.txt` | `54529a64f7b2cd373b3cee450afec900bcf34de3dfb87fe436552efe48b15c87` |
| `acm_label.txt` | `a1637c25de4e946d027f131cc02a2f8cae268ac8488fc12fa22e9b275603ead3` |
| `cite.txt` | `63f67dcf8ee7879507c4469208c4e5cd63e52f2920b0f7809dcee2f325471d8d` |
| `cite_graph.txt` | `29da9311f1b3060f564263ca6f15e98af459b45f13bee0a6979beb4c41ba6494` |
| `cite_label.txt` | `877820efe71f99632dffc43a74503ec84e26ad08c1f6df8bc7ae0ed7554c6cd5` |
| `dblp.txt` | `db75502016b31ecf792b4361c106f3513284ec2f8ee66c3ce68fbd0c9ec839ee` |
| `dblp_graph.txt` | `cadb495a8810b48866ee9a2c92b2b10a7137406476c94eb4ebee642f268df984` |
| `dblp_label.txt` | `31c369e801d7c6891b2d7b31d4c1f2718d69aca498d23a8c48945061fcdc0da6` |
| `hhar.txt` | `1f44a43b170b74cdee097ea75b1d6bd98fd9b7663b0d4dad44eee37b38874a25` |
| `hhar_label.txt` | `5a88e22e6aa7fc975dedf551eb32cf394f3181ebaa921567f85e6b09b8a8df67` |
| `reut.txt` | `d3fa345c92e9b4798a25edfd764acfe9a13b9e6da8dfb06ffa5e99c477f3c488` |
| `reut_label.txt` | `389bb6aecf89a54552336b3b6fe41477fd16ce06848761d173f8b691a6a92874` |
| `usps.txt` | `83c2fdd51886bf23ac4861e33204b3ba5e2363f57c4109b39febbbf64c45212a` |
| `usps_label.txt` | `40e1e201b590cff58953314463591499f72831426073a77483fee648b9c98e91` |

</details>

### Dữ liệu mới (TN3: Cora & Fashion-MNIST 10k)

Hai tập dữ liệu đánh giá khả năng tổng quát hóa được `notebooks/03_new_dataset.ipynb` tự động tải trực tiếp từ nguồn công khai chính thức và kiểm tra SHA-256 khi chạy:

- **Cora** (`tkipf/pygcn`, https://github.com/tkipf/pygcn/tree/master/data/cora): `2.708` nút, `7` lớp, `1.433` chiều túi từ nhị phân `{0, 1}`, `5.278` cạnh trích dẫn vô hướng.
- **Fashion-MNIST 10k** (`zalandoresearch/fashion-mnist`, https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion): gộp `70.000` ảnh từ 4 tệp IDX `.gz`, chuẩn hóa về `[0, 1]`, lấy mẫu phân tầng đúng `1.000` ảnh/lớp (`SAMPLE_SEED = 42`), xáo trộn ngẫu nhiên chỉ số mẫu và dựng đồ thị Heat-KNN (`k = 3`).

| File | Tập dữ liệu (Nguồn) | SHA-256 |
| --- | --- | --- |
| `cora.content` | `Cora` (`tkipf/pygcn`) | `b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee` |
| `cora.cites` | `Cora` (`tkipf/pygcn`) | `ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e` |
| `train-images-idx3-ubyte.gz` | `Fashion-MNIST` (`zalandoresearch/fashion-mnist`) | `3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84` |
| `train-labels-idx1-ubyte.gz` | `Fashion-MNIST` (`zalandoresearch/fashion-mnist`) | `a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845` |
| `t10k-images-idx3-ubyte.gz` | `Fashion-MNIST` (`zalandoresearch/fashion-mnist`) | `346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073` |
| `t10k-labels-idx1-ubyte.gz` | `Fashion-MNIST` (`zalandoresearch/fashion-mnist`) | `67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5` |

## Kiểm thử nhanh

```bash
python -m tests.test_pretrain
python -m tests.test_data
python -m tests.test_metrics
python -m tests.test_baselines
python -m tests.test_sdcn
```

## Các thư mục chính

- `src/model.py`, `src/train.py`: mô hình và quy trình huấn luyện.
- `src/baselines.py`: các baseline so sánh.
- `src/data.py`: tải, tiền xử lý và chuẩn bị dữ liệu.
- `src/metrics.py`: các chỉ số đánh giá.
- `src/utils.py`: tiện ích dùng chung.
