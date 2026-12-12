# ĐÁNH DẤU

 ⭐️ Đây là kho lưu trữ sản phẩm phái sinh của nhóm KHKT **trường THPT Lê Hồng Phong**, xã Thu Bồn, T.P Đà Nẵng.
 ⭐️ Là sản phẩm phái sinh của **dự án mẹ Phân Loại Nông Sản Bằng AI**.

🎖️ Tên người chủ trì: Trần Viết Khải.

> Sản phẩm có sự giúp đỡ của AI Agent trong việc tạo dựng.

# Universal AI Sort by MobileNet

Framework phân loại ảnh **theo cấu hình** (multi-dataset, multi-model), huấn luyện
trên CPU và xuất **TensorFlow Lite (Float32 + Float16)** để chạy trên điện thoại
Android qua Termux hoặc trên thiết bị biên (ESP32 chỉ điều khiển cơ cấu — AI chạy
trên điện thoại).

Không hardcode số lớp, tên lớp hay kiến trúc: mọi thứ đọc từ
`datasets/<dataset_id>/dataset_config.yaml` + `pipeline_config.json`.

Đã huấn luyện và kiểm chứng trên hai bộ dữ liệu khác nhau:

| Dataset | Lớp | Model | Test acc |
|---|---|---|---|
| `chili_quality_v3` (ớt, bản cuối) | ripe / unripe / damaged | MobileNetV3Small | **0.9889** |
| `strawberry_quality_v1` (dâu, bản mới nhất) | ripe / unripe / damaged / nothing | MobileNetV3Large | **0.9483** |

---

## 1. Tính năng

- **Đa bộ dữ liệu**: mỗi dataset có config riêng (số lớp, thứ tự lớp, đường dẫn,
  pipeline tiền xử lý, tỷ lệ chia tập). Thêm dataset = thêm thư mục, không sửa code.
- **Đa kiến trúc**: MobileNetV2 / V3Small / V3Large, chọn bằng `model.base`.
- **Experiment bất biến**: mỗi lần train tạo `experiments/<dataset>/run_NNN/`
  (config, class mapping, manifest, history, metrics, model) — không ghi đè.
- **Công tắc tiền xử lý**: dataset có thể **đi qua** pipeline crop (`crop_v1`) hoặc
  **không qua xử lý ảnh** (`none` → raw + resize) tuỳ dữ liệu.
- **TFLite Float32 + Float16** (không INT8), kèm `labels.txt`, `class_mapping.json`,
  `model_metadata.json`.
- **Lớp phủ TUI**: bấm nút thay cho gõ lệnh; gỡ `scripts/tui.py` vẫn dùng CLI bình thường.
- **Pipeline một lệnh**: `raw → (tuỳ chọn) make-object-to-center → dataset raw →
  derivative → train → export`.

## 2. Model hỗ trợ

| `model.base` | Keras backbone | Preprocessing | Tham số (với head) | Ghi chú |
|---|---|---|---|---|
| `mobilenetv2` | `MobileNetV2` | `preprocess_input` **ngoài** model: `[0,255] → [-1,1]` | ~2,3 M | tương thích bản cũ |
| `mobilenetv3small` | `MobileNetV3Small` | **nhúng trong model**: `Rescaling(1/128, −1)` | 940.851 (3 lớp) | nhẹ, nhanh — dùng cho ớt |
| `mobilenetv3large` | `MobileNetV3Large` | **nhúng trong model**: `Rescaling(1/128, −1)` | 3.000.196 (4 lớp) | chính xác hơn — dùng cho dâu |

Quy tắc bất biến (mọi model đều dùng):

- Input **RGB 224×224×3**, giá trị **`[0,255]`**; **không** chia 255, **không** Rescaling
  thêm ngoài model, **không** đổi RGB→BGR.
- Với V3, `preprocess_input` của Keras là no-op → không gọi (tránh hiểu nhầm "áp 2 lần").
- Cùng một hàm nạp ảnh dùng cho train / validation / test / predict / export.
- Head chung: `GAP → Dropout(0.3) → Dense(num_classes, softmax)`; `num_classes` lấy
  từ dataset.

## 3. Kết quả tham chiếu (dẫn chứng độ chính xác)

Split 70/15/15, seed 42, class weight balanced. Số liệu lấy từ
`experiments/<dataset>/run_001/evaluation/*_metrics.json`.

| Dataset | Model | Lớp | Validation | Test | TFLite F32 / F16 |
|---|---|---:|---|---|---|
| `chili_quality_v2` (596 ảnh) | V3Small | 3 | acc **0.9889**, F1 0.9860 (n=90) | acc **0.9888**, F1 0.9874 (n=89) | 3.75 / 1.91 MB |
| `chili_quality_v3` (604 ảnh) — **ớt, bản cuối** | V3Small | 3 | acc **0.9890**, F1 0.9864 (n=91) | acc **0.9889**, F1 0.9879 (n=90) | 3.75 / 1.91 MB |
| `strawberry_quality_v1` (391 ảnh) — **dâu, bản mới nhất** | V3Large | 4 | acc **0.9661**, F1 0.9654 (n=59) | acc **0.9483**, F1 0.9443 (n=58) | 11.92 / 6.01 MB |

**F1 theo lớp — ớt (`chili_quality_v3`, test):**

| Lớp | Precision | Recall | F1 | n |
|---|---:|---:|---:|---:|
| ripe | 0.976 | 1.000 | 0.988 | 41 |
| unripe | 1.000 | 1.000 | 1.000 | 28 |
| damaged | 1.000 | 0.952 | 0.976 | 21 |

**F1 theo lớp — dâu (`strawberry_quality_v1`, test):**

| Lớp | Precision | Recall | F1 | n |
|---|---:|---:|---:|---:|
| ripe | 0.864 | 1.000 | 0.927 | 19 |
| unripe | 1.000 | 0.889 | 0.941 | 9 |
| damaged | 1.000 | 0.833 | 0.909 | 12 |
| nothing | 1.000 | 1.000 | 1.000 | 18 |

> **Đọc số liệu cho đúng.** Đây là split **theo ảnh**, danh tính vật thể (quả ớt /
  quả dâu) chưa được gán `group_id`, nên ảnh của cùng một quả có thể nằm ở cả train
  và test → **số liệu lạc quan**. Không phải benchmark độc lập và không phải cam kết
  độ chính xác ngoài thực tế. Muốn đánh giá đúng: thu thêm vật thể độc lập, gán
  `group_id`, chia theo group.
>
> Lỗi còn lại chủ yếu là **ranh giới ripe ↔ damaged** (dâu: 2 ripe → damaged,
> 2 damaged → ripe) và 1 unripe nhầm ripe. Lớp `nothing` (khung trống) đạt F1 1.000.

## 4. Cài đặt

Yêu cầu: Python 3.12, TensorFlow 2.17 (CPU), `numpy<2`, Pillow; `opencv-python-headless`
chỉ cần cho bước centering (`tools/make-object-to-center`).

```bash
podman start ai-workspace
podman exec -it ai-workspace bash -lc 'cd /workspace/chili-ripeness-ai && source /workspace/.venv/bin/activate && bash'
pip install -r requirements.txt
python -c "import tensorflow as tf; print(tf.__version__)"   # 2.17.0
```

## 5. Dùng nhanh — lớp phủ TUI

```bash
python scripts/tui.py
```

Mỗi mục là một lệnh CLI có sẵn, mỗi tham số là một công tắc (đây chỉ là lớp phủ —
xoá `scripts/tui.py` không ảnh hưởng gì).

| Phím | Tác dụng |
|---|---|
| `↑` `↓` / `j` `k` | chọn nút |
| `Enter` | chạy nút (xuất ra terminal, Enter để quay lại) |
| `t` | bật/tắt công tắc (`skip_center`, `skip_train`, `export`) |
| `d` / `c` / `s` | đổi dataset / đổi lớp / nhập thư mục ảnh nguồn |
| `q` | thoát |

Không có tty:

```bash
python scripts/tui.py --list
python scripts/tui.py --run verify --dataset strawberry_quality_v1
python scripts/tui.py --run pipeline --dataset strawberry_quality_v1 \
    --source /path/to/images --class damaged --skip-train
```

## 6. Dùng bằng CLI

```bash
# Dataset đang có
python -c "from src.datasets import list_dataset_ids; print(list_dataset_ids())"

# Kiểm tra dữ liệu (in split, không train)
python scripts/train.py --dataset strawberry_quality_v1 --dry-run

# Train (experiment mới)
python scripts/train.py --dataset strawberry_quality_v1 \
    --model-config configs/models/mobilenetv3large.yaml

# Đánh giá (đọc class mapping từ run)
python scripts/evaluate.py --dataset strawberry_quality_v1 --split test --save-probs
python scripts/evaluate.py --dataset strawberry_quality_v1 --split validation

# Export TFLite F32 + F16 → <run>/export/
python scripts/export.py --dataset strawberry_quality_v1

# Dự đoán 1 ảnh
python -m src.predict --image anh.jpg \
    --model experiments/strawberry_quality_v1/run_001/model/best_chili.keras \
    --classes-file experiments/strawberry_quality_v1/run_001/class_mapping.json

# Test
python -m pytest -q
```

## 7. Công tắc tiền xử lý ảnh (quan trọng)

Đặt trong `datasets/<id>/dataset_config.yaml`:

| `preprocessing.pipeline` | Hành vi | Khi nào dùng |
|---|---|---|
| `crop_v1` | Ảnh raw → derivative crop 224 (bbox + pad 20%, nền viền) | Vật thể nhỏ/không căn giữa trong khung |
| `none` | **Không qua module xử lý ảnh**; nạp raw + resize 224 | Ảnh đã chụp trong môi trường chuẩn (khung/khoảng cách cố định) |

- `none` → **không** cần sinh derivative; `scripts/make_dataset_derivatives.py` tự bỏ qua.
- `crop_v1` → chạy `python scripts/make_dataset_derivatives.py --dataset <id>` trước khi train.
- `strawberry_quality_v1` đang dùng `none` (ảnh VGA 640×480 chụp chuẩn, chỉ resize).

## 8. Pipeline một lệnh: raw → (center) → dataset → train → export

```bash
python scripts/pipeline.py --source /path/to/images --class damaged --export
python scripts/pipeline.py --source /path/to/has_class_subdirs
python scripts/pipeline.py --source-url https://host/imgs.zip --class damaged
python scripts/pipeline.py --source /path/to/images --class damaged --skip-train
```

- Nguồn **luôn được copy**, không bao giờ di chuyển/ghi đè.
- Bước centering dùng `tools/make-object-to-center` (vendored) với tham số từ
  `pipeline_config.json`; bỏ qua bằng `--skip-center` (khi ảnh đã chuẩn — như bộ dâu).
- Cờ khác: `--dataset`, `--skip-derivatives`, `--limit-per-class`, `--dry-run`.

Chi tiết: `DOCS_PIPELINE.md`.

## 9. Cấu hình

### `pipeline_config.json` (một nguồn cho cả quy trình)

| Nhóm | Nội dung |
|---|---|
| `paths` | `datasets_root`, `experiments_root`, `staging_root`, `center_tool_dir` |
| `dataset` | dataset mặc định + danh sách lớp |
| `centering` | `background_bgr`, `size`, `fruit_frac`, `pad`, `ext`, `suffix` |
| `preprocessing` | `crop_v1`: `threshold`, `pad_frac`, `border_frac`, `min/max_area_frac`, `dilate_px`, `output_size` |
| `split` | `ratios`, `seed` |
| `training` | epochs, lr, patience, batch_size, class_weight |
| `model` | `base`, `weights`, `dropout`, `fine_tune_layers` |

### `datasets/<dataset_id>/dataset_config.yaml`

```yaml
dataset_id: strawberry_quality_v1
classes: [ripe, unripe, damaged, nothing]     # thứ tự = label index
paths: { raw: ..., manifests: ..., derived: ... }
preprocessing: { pipeline: none, version: raw }
split: { strategy: group_stratified, ratios: [0.70, 0.15, 0.15], seed: 42 }
```

Tạo dataset mới: copy một thư mục dataset, sửa `dataset_id` / `classes` / `paths`,
đặt ảnh vào `raw/<class>/`. Không cần sửa mã nguồn.

## 10. Dataset hiện có

| `dataset_id` | Lớp | Ảnh | Pipeline | Ghi chú |
|---|---|---:|---|---|
| `strawberry_quality_v1` | ripe, unripe, damaged, nothing | 391 | `none` | dâu, VGA 640×480, không xử lý ảnh |
| `chili_quality_v3` | ripe, unripe, damaged | 604 | `crop_v1` | ớt, bản cuối (v2 + 8 ảnh mới) |
| `chili_quality_v2` | ripe, unripe, damaged | 596 | `crop_v1` | ớt, bản trước |
| `legacy_ripeness_v1` | unripe, medium_ripe, ripe | 473 | `crop_v1` | bộ gốc 3 mức chín |

Raw của các bộ ớt đã được dời sang `datasets/_archive_raw/` để tách khỏi dữ liệu mới
(config vẫn trỏ đúng — các dataset cũ dùng được bình thường).

## 11. Export & triển khai

`experiments/<dataset>/run_NNN/export/` gồm:

```
chili_float32.tflite        # bản đối chiếu
chili_float16.tflite        # bản triển khai chính (nhỏ ~50%)
labels.txt                  # đúng thứ tự class_mapping.json
class_mapping.json
model_metadata.json         # shape/dtype/preprocessing
export_report.json          # kết quả validate TFLite
```

Đã kiểm chứng: input `[1,224,224,3]` float32, output `[1,C]`, inference chạy, giá trị
hữu hạn, tổng xác suất ≈ 1.

Triển khai Termux: `deployment/task6/README.md` (CLI `predict.py` cho ảnh đơn /
cả thư mục / CSV, `benchmark.py`, `check_env.py`). Nhớ truyền `class_mapping.json`
tương ứng với model đang dùng.

## 12. Cấu trúc thư mục

```text
chili-ripeness-ai/                  # tên thư mục local (giữ nguyên để không phá path)
├── pipeline_config.json            # config trung tâm
├── datasets/
│   ├── strawberry_quality_v1/{raw,dataset_config.yaml}
│   ├── chili_quality_v3/, chili_quality_v2/, legacy_ripeness_v1/
│   └── _archive_raw/               # raw của các bộ ớt (đã dời sang đây)
├── configs/{training,models}/      # YAML (tùy chọn, override JSON)
├── experiments/<dataset>/run_NNN/  # model + metrics + export (không commit)
├── deployment/task6/               # CLI Termux + model .tflite
├── tools/make-object-to-center/    # tool center ảnh (vendored, MIT)
├── src/                            # datasets, experiment, training, model, crop, centering...
├── scripts/                        # tui, pipeline, train, evaluate, export, predict...
└── tests/                          # 165 unit tests
```

## 13. Test

```bash
python -m pytest -q     # 165 passed
```

## 14. Điều kiện & giới hạn

- **Điều kiện chụp khuyến nghị** (để model ổn định ngoài thực tế): ánh sáng khuếch
  tán, nền nhất quán, khoảng cách/góc cố định, một vật thể mỗi khung; lớp `nothing`
  là khung không có vật thể.
- **Số liệu là dev-split** (chia theo ảnh, chưa có `group_id`) → lạc quan; cần bộ test
  độc lập để kết luận độ chính xác thực tế.
- **Dấu hiệu overfit** trên bộ dâu (train acc ~1.000, val 0.966) — nên bổ sung ảnh,
  đặc biệt `damaged` (81) và `unripe` (60).
- Không dùng INT8. Không dùng ảnh công khai cho dữ liệu huấn luyện của dự án.
- Đo hiệu năng trên thiết bị thật (điện thoại) là bước riêng; số liệu CPU trong
  container không đại diện cho thiết bị.
