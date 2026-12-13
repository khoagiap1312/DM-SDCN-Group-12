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
| Chuẩn hoá L_res (pha train) | Nhóm chốt: MSE trung bình trên N·d (`recon_loss_mode="mse"`); công thức (5) là tuỳ chọn `"paper"`. Pretrain vẫn theo (5) | `F.mse_loss`, tức trung bình trên N·d |
| Chuẩn hoá ma trận kề | Theo bài: D̃^-½ Ã D̃^-½ (việc của `data.py`) | Theo hàng: D̃^-1 Ã |
| Số epoch trên đồ thị có sẵn | Theo bài: 50 | 200 cho mọi bộ |
| Tính lại P | Mỗi vòng | Giống |
| Bài ghi batch 256 nhưng GCN cần cả đồ thị | Pretrain batch 256, train cả đồ thị | Giống |
| k của đồ thị KNN | k = 3 cho cả USPS, HHAR, Reuters (mặc định trong `data.py`); **HHAR đang khác code tác giả** | k = 3 (HHAR: 5); USPS dùng đồ thị heat kernel |

L_res trong pha train lệch khỏi công thức (5) theo quyết định của nhóm, dựa trên kết quả bên dưới.

## Kết quả so sánh ACM và USPS

Đơn vị %, trung bình 3 seed (bài: 10 lần chạy). Δ = (nhóm − bài) / bài.
Dữ liệu và đồ thị lấy từ `src/data.py`, độ đo từ `src/metrics.py`. `X`, nhãn và các cạnh trùng khớp
với file của tác giả (đồ thị KNN của USPS trùng `usps3_graph`).
Hai cấu hình đều dùng autoencoder do nhóm tự pretrain:

- **theo bài**: chuẩn hoá đối xứng, L_res theo (5). Đây là `recon_loss_mode="paper"`. Mặc định hiện tại của repo
  (chuẩn hoá đối xứng, L_res là MSE) là tổ hợp của hai cấu hình và chưa có trong bảng.
- **theo code tác giả**: chuẩn hoá theo hàng, L_res trung bình trên N·d.

Cột **trọng số tác giả** chỉ để chẩn đoán (cấu hình code tác giả, dùng autoencoder tác giả pretrain sẵn),
không được dùng làm kết quả của nhóm.

ACM (50 epoch):

| SDCN | Bài | Theo bài | Δ | Theo code tác giả | Δ | Trọng số tác giả | Δ |
|---|---|---|---|---|---|---|---|
| ACC | 90.45 | 85.02 ± 2.46 | −6.0 | 86.57 ± 2.49 | −4.3 | 88.93 ± 0.03 | −1.7 |
| NMI | 68.31 | 56.86 ± 3.95 | −16.8 | 60.79 ± 4.59 | −11.0 | 64.39 ± 0.31 | −5.7 |
| ARI | 73.91 | 61.27 ± 4.82 | −17.1 | 65.32 ± 5.29 | −11.6 | 70.10 ± 0.09 | −5.2 |
| F1 | 90.42 | 85.06 ± 2.54 | −5.9 | 86.31 ± 2.67 | −4.5 | 88.92 ± 0.01 | −1.7 |
| SDCN_Q ACC | 86.95 | 79.60 ± 2.42 | −8.5 | 83.80 ± 3.25 | −3.6 | 86.92 ± 0.24 | −0.0 |

(Cột "trọng số tác giả" chạy 200 epoch; hai cột kia 50 epoch. Chạy 200 epoch không giúp: 84.79, đo ở lần chạy trước trên cùng dữ liệu.)

USPS (200 epoch, KNN heat kernel, k = 3):

| SDCN | Bài | Theo bài | Δ | Theo code tác giả | Δ | Trọng số tác giả | Δ |
|---|---|---|---|---|---|---|---|
| ACC | 78.08 | 72.19 ± 1.67 | −7.5 | 76.55 ± 0.68 | −2.0 | 77.91 ± 0.12 | −0.2 |
| NMI | 79.51 | 70.30 ± 1.92 | −11.6 | 78.11 ± 1.18 | −1.8 | 79.52 ± 0.17 | +0.0 |
| ARI | 71.84 | 62.68 ± 2.19 | −12.8 | 70.26 ± 1.24 | −2.2 | 71.80 ± 0.19 | −0.1 |
| F1 | 76.98 | 71.06 ± 1.87 | −7.7 | 75.18 ± 1.04 | −2.3 | 76.93 ± 0.08 | −0.1 |
| SDCN_Q ACC | 77.09 | 70.26 ± 1.37 | −8.9 | 75.91 ± 0.73 | −1.5 | 77.20 ± 0.12 | +0.1 |

Nhận xét:

- Với trọng số tác giả, mô hình của nhóm gần như khớp Bảng 2 trên USPS và lệch 1.7% ACC trên ACM,
  nên phần mô hình và vòng train đúng. Phần lệch còn lại chủ yếu đến từ pretrain.
- Trên ACM, đổi cách chuẩn hoá ma trận kề gần như không đổi kết quả; đổi L_res mới có tác dụng
  (rõ nhất ở SDCN_Q). Trên USPS hai thay đổi được đổi cùng lúc, chưa tách riêng.

## Vì sao DBLP và CITE thấp hơn bài

Ở cấu hình mặc định của repo (chuẩn hoá đối xứng, L_res là MSE, 50 epoch), SDCN trên DBLP và CITE
chỉ đạt khoảng 47% ACC, thấp hơn cả cột AE + K-means của Bảng 2 (51.43 và 57.08).
`X`, nhãn và các cạnh của ACM, DBLP, CITE trùng khớp với file của tác giả, nên không phải do dữ liệu.

**Trọng số pretrain** (ACC %, chuẩn hoá đối xứng, MSE). Cột trọng số tác giả chỉ để chẩn đoán,
**không được dùng làm kết quả của nhóm**.

| | Nhóm pretrain, 50 epoch, 10 seed | Trọng số tác giả, 50 epoch, 3 seed | Trọng số tác giả, 200 epoch, 3 seed | Bài |
|---|---|---|---|---|
| DBLP, SDCN | 47.18 ± 4.68 | 67.78 ± 0.99 | 66.58 ± 0.41 | 68.05 |
| DBLP, SDCN_Q | 45.94 ± 4.89 | 65.79 ± 0.43 | 65.79 ± 0.43 | 65.74 |
| DBLP, AE + K-means | | 54.42 ± 0.08 | | 51.43 |
| CITE, SDCN | 46.86 ± 6.61 | 48.91 ± 8.68 | 60.52 ± 4.61 | 65.96 |
| CITE, SDCN_Q | 51.94 ± 6.90 | 60.08 ± 0.54 | 60.07 ± 0.54 | 61.67 |
| CITE, AE + K-means | | 59.15 ± 0.05 | | 57.08 |

**Số epoch pretrain và train** (ACC % của SDCN, autoencoder của nhóm, chuẩn hoá đối xứng, 3 seed):

| Epoch pretrain / train | DBLP | CITE |
|---|---|---|
| 30 / 50 (đang dùng) | 44.57 ± 2.12 | 47.90 ± 6.76 |
| 30 / 200 | 43.97 ± 2.17 | 53.18 ± 9.50 |
| 100 / 50 | 54.94 ± 3.93 | 46.59 ± 2.13 |
| 100 / 200 | 54.57 ± 3.21 | 57.39 ± 4.87 |

Nhận xét:

- DBLP: chỉ thay trọng số autoencoder là ra số của bài, nên phần model, train, dữ liệu và chuẩn hoá
  đồ thị không phải nguyên nhân.
- CITE: SDCN_Q gần khớp bài. Nhãn Z dao động mạnh ở 50 epoch và ở 200 epoch vẫn thấp hơn bài khoảng
  5 điểm; **chưa rõ nguyên nhân**.
- Chuẩn hoá theo hàng hay đối xứng chênh dưới 2 điểm trên cả hai bộ (autoencoder của nhóm).
- Bài và script pretrain của tác giả đều ghi 30 epoch, nhưng autoencoder nhóm pretrain 30 epoch yếu
  hơn file tác giả phát hành. Không rõ file đó được tạo thế nào. Code huấn luyện của tác giả nạp một
  file trọng số cố định cho mỗi bộ, điều này khớp với độ lệch chuẩn rất nhỏ trong Bảng 2 (suy đoán).
- Số epoch trong hai bảng trên được thử để chẩn đoán, có nhìn ACC. Nếu đổi mặc định theo đó thì phải
  ghi rõ trong báo cáo là khác bài và đã dùng nhãn để chọn.

Các phép đo này chạy bằng script tạm, không nằm trong repo và không log W&B (riêng cột 10 seed lấy từ
`notebooks/02_ablation_study.ipynb`).

## Kiểm tra đã chạy

- `python -m tests.test_pretrain`: kích thước, công thức (5), loss giảm.
- USPS (OpenML `USPS` v2, đưa về [0, 2]), pretrain đúng thiết lập trên rồi K-means
  trên H^(L), seed 0–2: ACC 71.22 / 70.99 / 70.32, NMI 67.74 / 67.98 / 68.53.
  Bảng 2 (cột AE, 10 lần chạy): ACC 71.04, NMI 67.53. Khoảng 100 giây mỗi lần trên CPU.
- `python -m tests.test_sdcn`: công thức GCN, (11), (12), kích thước, các biến thể, tách đúng dữ liệu giả.
