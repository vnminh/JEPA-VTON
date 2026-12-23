# JEPA-Route: thử nghiệm 512 × 384

Code cho thử nghiệm nhỏ: dạy attention người → áo của FLUX.2 klein 4B bằng dự đoán đặc trưng V-JEPA 2.1, so với CORAL (DINOv3) và Leffa.

## Cài đặt

```bash
echo "HF_TOKEN=..." > .env          # cần quyền tải DINOv3
bash scripts/setup.sh /path/to/high-resolution-viton-zalando-dataset.zip
python -m pytest -q tests           # không cần GPU
```

`setup.sh` chỉ giải nén phần train. Tập test không được đọc ở bất kỳ đâu.

Dung lượng: khoảng 9 GB latent, 34 GB đặc trưng cho mỗi encoder, 16 GB FLUX.2 (gồm text encoder), 5,2 GB V-JEPA, 1,2 GB DINOv3, 3 GB ảnh. Nên có ít nhất 130 GB trống.

## Chạy

| Bước | Lệnh |
| --- | --- |
| Chuẩn bị | `bash scripts/run_cloud.sh precompute` |
| 0 | `bash scripts/run_cloud.sh step0`, rồi `overfit` |
| 1 | `bash scripts/run_cloud.sh step1` |
| 2 | `bash scripts/run_cloud.sh base`, rồi `select` |
| 3a | `branch R0 1`, `branch A 1`, `branch D 1`, rồi `eval` từng bản |
| 3b | `branch B 1`, `C`, `X`, `L` |
| 4 | R0, A, B, D với seed 2 và 3 |
| Bảng kết quả | `bash scripts/run_cloud.sh compare`, ghi vào `runs/results.md` |

Thêm `key=value` ở cuối để đổi cấu hình, ví dụ `train.batch=4 train.accum=2`. Chạy lại cùng lệnh `base` hoặc `branch` sẽ tiếp tục từ `last.pt`.

Gán nhãn bằng tay (cần màn hình, chạy ở máy cá nhân): `python scripts/annotate.py groups` và `points`, thêm `--data-root` nếu dữ liệu ở chỗ khác.

## Cấu trúc

- `jepa_vton/flux.py`: DiT, LoRA, lấy q và k sau QK-norm và RoPE, lấy mẫu ảnh
- `jepa_vton/losses.py`: loss dự đoán, CORAL, Leffa
- `jepa_vton/objective.py`: các bản R0, A, B, C, D, X, L và cách đặt λ
- `jepa_vton/tps.py`: biến dạng TPS có đáp án chính xác
- `train.py`: train base và các nhánh

## Những chỗ kế hoạch chưa nói rõ và cách chọn ở đây

- **CORAL**: dùng λ_corr = 0,01, λ_ent = 0,1, γ = 3 từ phụ lục A của [bài báo](https://arxiv.org/abs/2602.17636). Các số này gắn với lưới 64 × 48, nên tọa độ được quy về lưới đó. Tỉ lệ giữa hai thành phần giữ nguyên, còn độ lớn chung do λ quyết định. Khác bài báo: chỉ giám sát 3 block, chỉ khi t ≤ 0,5 và chỉ trong vùng áo, giống mọi bản khác.
- **Leffa**: τ = 2 theo [bài báo](https://arxiv.org/abs/2412.08486).
- **Attention**: softmax chỉ trên token áo, dùng chung cho mọi loss và cho PCK.
- **λ**: đo trên LoRA, trung bình 8 batch, với β = 0 ở đầu nhánh. Sau đó giữ nguyên dù β tăng.
- **Predictor**: learning rate 1e-4 (`train.predictor_lr`), một predictor chung cho 3 block.
- **LoRA ở block single-stream**: FLUX.2 gộp Q, K, V và MLP vào một lớp Linear, nên LoRA ở đó chạm cả phần MLP.
- **Chọn block**: dùng ảnh validation khác với ảnh đo PCK.
- **Tư thế**: dùng ảnh DensePose.
- **Lấy mẫu**: 28 bước Euler, không dùng CFG vì prompt cố định.

## Thử ở máy yếu

`scripts/smoke.sh` chạy toàn bộ quy trình với DiT tí hon ngẫu nhiên trên ảnh thật. Tạo `data/smoke/train` với cùng các thư mục như dữ liệu gốc và 72 ảnh mỗi thư mục, rồi chạy lần lượt `precompute`, `base`, `branch D`, `eval D`. Kết quả chỉ kiểm tra code, không nói gì về phương pháp.

## Giấy phép dữ liệu và mô hình

VITON-HD là CC BY-NC 4.0 (phi thương mại). DINOv3 có giấy phép riêng của Meta.
