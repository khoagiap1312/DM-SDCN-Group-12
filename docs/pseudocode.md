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
| `GCNLayer`, `SDCN(eps, n_layers, use_delivery, use_gcn)` → X̂, Q, Z | `src/model.py` | giai đoạn 2 |
| `target_distribution`, `train_sdcn(alpha, beta, epochs, lr)` | `src/train.py` | giai đoạn 2 |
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

| Vấn đề | Cách đang chọn / việc cần làm |
|---|---|
| (3) không nói tầng ẩn và tầng tái tạo có φ hay không | Để tuyến tính (USPS nằm trong [0, 2]) |
| (10) dùng Z^(L), nhưng bài nói delivery operator chạy L lần | Trộn H^(L) trước tầng softmax, như trên |
| (13), (14) cộng trên mọi mẫu còn (5) chia cho N | Đề xuất chia cả hai KL cho N; đối chiếu code tác giả vì ảnh hưởng tỉ lệ với α, β |
| Tính lại P mỗi vòng hay theo chu kỳ | Thuật toán 1 trong bài: mỗi vòng |
| Bài ghi batch 256 nhưng GCN cần cả đồ thị | Đối chiếu code tác giả |
| Không nêu k dùng cho Bảng 2 | Đối chiếu code tác giả |

## Kiểm tra đã chạy

- `python -m tests.test_pretrain`: kích thước, công thức (5), loss giảm.
- USPS (OpenML `USPS` v2, đưa về [0, 2]), pretrain đúng thiết lập trên rồi K-means
  trên H^(L), seed 0–2: ACC 71.22 / 70.99 / 70.32, NMI 67.74 / 67.98 / 68.53.
  Bảng 2 (cột AE, 10 lần chạy): ACC 71.04, NMI 67.53. Khoảng 100 giây mỗi lần trên CPU.
