# SDCN: ký hiệu, tên hàm và pseudo-code

Theo Bo et al., WWW 2020 ([paper.pdf](../paper/paper.pdf)). Số phương trình là số trong bài.

## Ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| N, d | số mẫu, số chiều đầu vào |
| X (N×d), X̂ | dữ liệu và bản tái tạo |
| K | số cụm |
| k | số láng giềng của đồ thị KNN (bài dùng chữ K cho cả hai) |
| A, Ã = A + I | ma trận kề, ma trận kề có self-loop |
| Â = D̃^-½ Ã D̃^-½ | ma trận kề chuẩn hoá, D̃ᵢᵢ = Σⱼ Ãᵢⱼ |
| L = 4 | số tầng encoder: d-500-500-2000-10 |
| H^(ℓ), ℓ = 1..L | đầu ra tầng ℓ của encoder; H^(L) là biểu diễn ẩn (10 chiều) |
| Z^(ℓ), Z (N×K) | đầu ra tầng ℓ của GCN; phân phối cụm của GCN |
| μⱼ | tâm cụm thứ j trong không gian ẩn |
| Q, P (N×K) | phân phối gán mềm, phân phối đích |
| ε = 0.5 | hệ số delivery operator |
| α = 0.1, β = 0.01 | trọng số loss |
| ν = 1 | bậc tự do của phân phối Student t (mục 3.4 viết nhầm thành α) |

## Tên hàm

| Tên | File | Trạng thái |
|---|---|---|
| `AutoEncoder`, `reconstruction_loss` | `src/model.py` | đã có |
| `pretrain_ae` | `src/train.py` | đã có |
| `GCNLayer`, `SDCN(eps, n_layers, use_delivery, use_gcn)` → X̂, Q, Z | `src/model.py` | đã có |
| `target_distribution`, `train_sdcn(alpha, beta, epochs, lr)` | `src/train.py` | đã có |
| `load_dataset(name)` → (X, y, adj), `knn_graph(X, k, method)` | `src/data.py` | GKhoa |

## Thuật toán 1: pretrain autoencoder (`pretrain_ae`)

```text
Vào: X, số epoch = 30, lr = 1e-3, batch = 256
Ra : trọng số encoder và decoder

lặp 30 epoch:
    xáo trộn X, chia thành batch
    với mỗi batch B:
        H^(0) = B
        H^(ℓ) = φ(W_e^(ℓ) H^(ℓ-1) + b_e^(ℓ)),  ℓ = 1..L          (3)
        B̂ = decoder(H^(L))                                        (4)
        L_res = ‖B − B̂‖²_F / (2|B|)                               (5)
        cập nhật trọng số bằng Adam
```

φ là ReLU; tầng ẩn H^(L) và tầng tái tạo để tuyến tính.

## Thuật toán 2: huấn luyện SDCN

```text
Vào: X, đồ thị A, K, số epoch T (200 với đồ thị KNN, 50 với đồ thị có sẵn),
     lr (1e-3; riêng Reuters và Citeseer 1e-4)
Ra : nhãn cụm r

tính Â
nạp autoencoder đã pretrain (Thuật toán 1)
μ ← K-means trên H^(L), khởi tạo 20 lần lấy lần tốt nhất
khởi tạo ngẫu nhiên W_g^(1..L+1) của GCN

lặp T lần:
    H^(1..L), X̂ ← autoencoder(X)
    qᵢⱼ ∝ (1 + ‖hᵢ − μⱼ‖² / ν)^-(ν+1)/2,  chuẩn hoá theo j        (11)
    pᵢⱼ ∝ qᵢⱼ² / fⱼ,  fⱼ = Σᵢ qᵢⱼ,  chuẩn hoá theo j             (12)

    Z^(1) = φ(Â X W_g^(1))                                         (9)
    với ℓ = 1..L−1:
        Z̃^(ℓ) = (1−ε) Z^(ℓ) + ε H^(ℓ)                              (7)
        Z^(ℓ+1) = φ(Â Z̃^(ℓ) W_g^(ℓ+1))                             (8)
    Z̃^(L) = (1−ε) Z^(L) + ε H^(L)
    Z = softmax(Â Z̃^(L) W_g^(L+1))                                 (10)

    Loss = L_res + α·KL(P‖Q) + β·KL(P‖Z)                    (13)-(15)
    cập nhật autoencoder, GCN và μ

rᵢ = argmaxⱼ zᵢⱼ                                                  (16)
```

SDCN_Q lấy nhãn từ argmaxⱼ qᵢⱼ.

## Chỗ bài không rõ, nhóm cần chốt

| Vấn đề | Cách đang chọn | Code tác giả ([bdy9527/SDCN](https://github.com/bdy9527/SDCN), chỉ đọc để đối chiếu) |
|---|---|---|
| (3) không nói tầng ẩn và tầng tái tạo có φ hay không | Để tuyến tính (USPS nằm trong [0, 2]) | Giống |
| (10) dùng Z^(L), nhưng bài nói delivery operator chạy L lần | Trộn H^(L) trước tầng softmax, như trên | Giống |
| (13), (14) cộng trên mọi mẫu còn (5) chia cho N | Chia cả hai KL cho N | Giống (`batchmean`) |
| Chuẩn hoá L_res | Theo (5): tổng bình phương / 2N | `F.mse_loss`, tức trung bình trên N·d |
| Chuẩn hoá ma trận kề | Theo bài: D̃^-½ Ã D̃^-½ (việc của `data.py`) | Theo hàng: D̃^-1 Ã |
| Số epoch trên đồ thị có sẵn | Theo bài: 50 | 200 cho mọi bộ |
| Tính lại P | Mỗi vòng | Giống |
| Bài ghi batch 256 nhưng GCN cần cả đồ thị | Pretrain batch 256, train cả đồ thị | Giống |
| k của đồ thị KNN | **nhóm cần chốt** | k = 3 (HHAR: 5); USPS dùng đồ thị heat kernel |

**Nhóm cần chốt thêm:** giữ L_res theo bài hay theo code tác giả (xem kết quả bên dưới).

## Kết quả so sánh ACM và USPS

Đơn vị %, trung bình 3 seed (bài: 10 lần chạy). Δ = (nhóm − bài) / bài.
Hai cấu hình đều dùng autoencoder do nhóm tự pretrain:

- **theo bài**: chuẩn hoá đối xứng, L_res theo (5). Đây là mặc định của code trong repo.
- **theo code tác giả**: chuẩn hoá theo hàng, L_res trung bình trên N·d.

Cột **trọng số tác giả** chỉ để chẩn đoán (cấu hình code tác giả, dùng autoencoder tác giả pretrain sẵn),
không được dùng làm kết quả của nhóm.

ACM (50 epoch):

| SDCN | Bài | Theo bài | Δ | Theo code tác giả | Δ | Trọng số tác giả | Δ |
|---|---|---|---|---|---|---|---|
| ACC | 90.45 | 85.02 ± 2.53 | −6.0 | 86.52 ± 2.47 | −4.3 | 89.15 ± 0.15 | −1.4 |
| NMI | 68.31 | 56.91 ± 4.08 | −16.7 | 60.75 ± 4.57 | −11.1 | 64.40 ± 0.44 | −5.7 |
| ARI | 73.91 | 61.30 ± 4.96 | −17.1 | 65.24 ± 5.26 | −11.7 | 70.57 ± 0.39 | −4.5 |
| F1 | 90.42 | 85.06 ± 2.62 | −5.9 | 86.26 ± 2.65 | −4.6 | 89.16 ± 0.15 | −1.4 |
| SDCN_Q ACC | 86.95 | 79.57 ± 2.35 | −8.5 | 83.80 ± 3.25 | −3.6 | 86.91 ± 0.26 | −0.0 |

(Cột "trọng số tác giả" chạy 200 epoch; hai cột kia 50 epoch. Chạy 200 epoch không giúp: 84.79.)

USPS (200 epoch, đồ thị heat kernel của tác giả):

| SDCN | Bài | Theo bài | Δ | Theo code tác giả | Δ | Trọng số tác giả | Δ |
|---|---|---|---|---|---|---|---|
| ACC | 78.08 | 72.19 ± 1.60 | −7.5 | 76.55 ± 0.70 | −2.0 | 77.86 ± 0.20 | −0.3 |
| NMI | 79.51 | 70.24 ± 1.92 | −11.7 | 78.07 ± 1.12 | −1.8 | 79.46 ± 0.12 | −0.1 |
| ARI | 71.84 | 62.70 ± 2.05 | −12.7 | 70.24 ± 1.17 | −2.2 | 71.72 ± 0.23 | −0.2 |
| F1 | 76.98 | 71.07 ± 1.76 | −7.7 | 75.15 ± 1.05 | −2.4 | 76.87 ± 0.22 | −0.1 |
| SDCN_Q ACC | 77.09 | 70.19 ± 1.45 | −8.9 | 75.89 ± 0.69 | −1.6 | 77.20 ± 0.09 | +0.1 |

Nhận xét:

- Với trọng số tác giả, mô hình của nhóm gần như khớp Bảng 2 trên USPS và lệch 1.4% ACC trên ACM,
  nên phần mô hình và vòng train đúng. Phần lệch còn lại chủ yếu đến từ pretrain.
- Trên ACM, đổi cách chuẩn hoá ma trận kề gần như không đổi kết quả; đổi L_res mới có tác dụng
  (rõ nhất ở SDCN_Q). Trên USPS hai thay đổi được đổi cùng lúc, chưa tách riêng.

## Kiểm tra đã chạy

- `python -m tests.test_pretrain`: kích thước, công thức (5), loss giảm.
- USPS (OpenML `USPS` v2, đưa về [0, 2]), pretrain đúng thiết lập trên rồi K-means
  trên H^(L), seed 0–2: ACC 71.22 / 70.99 / 70.32, NMI 67.74 / 67.98 / 68.53.
  Bảng 2 (cột AE, 10 lần chạy): ACC 71.04, NMI 67.53. Khoảng 100 giây mỗi lần trên CPU.
- `python -m tests.test_sdcn`: công thức GCN, (11), (12), kích thước, các biến thể, tách đúng dữ liệu giả.
