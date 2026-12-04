"""Tests: MobileNetV3-Large + pipeline KHÔNG qua xử lý ảnh (raw → resize)."""
import os

import numpy as np
import pytest
import tensorflow as tf

from src.config import load_config
from src.datasets import load_dataset_config, scan_dataset
from src.model import build_base_model, build_model, normalize_base_name
from src.task4 import is_raw_pipeline, load_raw_image, make_raw_dataset


def test_normalize_base_name_v3large():
    assert normalize_base_name("mobilenetv3large") == "mobilenetv3large"
    assert normalize_base_name("v3large") == "mobilenetv3large"
    assert normalize_base_name("mobilenet_v3_large") == "mobilenetv3large"


def test_v3large_backbone_has_internal_preprocessing():
    cfg = load_config()
    cfg = dict(cfg)
    cfg["model"] = dict(cfg["model"], base="mobilenetv3large")
    base = build_base_model(cfg, trainable=False)
    assert "mobilenetv3large" in base.name.lower()
    resc = [l for l in base.layers if isinstance(l, tf.keras.layers.Rescaling)]
    assert len(resc) == 1  # preprocessing nhúng, không áp ngoài


def test_v3large_model_output_4_classes():
    cfg = load_config()
    cfg = dict(cfg)
    cfg["model"] = dict(cfg["model"], base="mobilenetv3large", weights=None,
                        dropout=0.0)
    classes = ["ripe", "unripe", "damaged", "nothing"]
    m = build_model(cfg, classes=classes, num_classes=4)
    assert m.output_shape == (None, 4)
    assert m.classes_ == classes
    # không có Rescaling ở lớp ngoài (tránh double-scale)
    assert not any(isinstance(l, tf.keras.layers.Rescaling) for l in m.layers)
    y = m.predict(tf.random.uniform((2, 224, 224, 3), 0, 255, seed=1), verbose=0)
    assert y.shape == (2, 4)
    assert np.allclose(y.sum(axis=1), 1.0, atol=1e-5)


def test_is_raw_pipeline_flags():
    assert is_raw_pipeline("none")
    assert is_raw_pipeline("raw")
    assert is_raw_pipeline("")
    assert not is_raw_pipeline("crop_v1")


def test_load_raw_image_resizes_only(tmp_path):
    """Ảnh raw 640×480 → tensor 224×224 uint8 (chỉ resize, không crop)."""
    from PIL import Image
    p = os.path.join(str(tmp_path), "a.jpg")
    Image.new("RGB", (640, 480), (180, 60, 60)).save(p)
    t = load_raw_image(p, 224)
    assert t.shape == (224, 224, 3)
    assert t.dtype == tf.uint8
    assert int(tf.reduce_min(t)) >= 0 and int(tf.reduce_max(t)) <= 255


def test_make_raw_dataset_batches(tmp_path):
    from PIL import Image
    paths, labels = [], []
    for i in range(4):
        p = os.path.join(str(tmp_path), f"i{i}.jpg")
        Image.new("RGB", (640, 480), (i * 50, 100, 100)).save(p)
        paths.append(p); labels.append(i % 4)
    ds = make_raw_dataset(paths, labels, batch_size=2, size=224, shuffle=False)
    for x, y in ds.take(1):
        assert x.shape == (2, 224, 224, 3)
        assert x.dtype == tf.uint8
        assert y.shape == (2,)


def test_strawberry_dataset_config():
    d = load_dataset_config("strawberry_quality_v1")
    assert d.classes == ["ripe", "unripe", "damaged", "nothing"]
    assert d.num_classes == 4
    assert is_raw_pipeline(d.preprocessing_pipeline)
    assert d.image_size == 224


def test_strawberry_scan_counts():
    d = load_dataset_config("strawberry_quality_v1")
    scan = scan_dataset(d)
    assert scan["total"] == 391
    assert scan["counts"] == {"ripe": 130, "unripe": 60,
                              "damaged": 81, "nothing": 120}
    assert scan["empty_classes"] == []
    assert scan["corrupt"] == []


def test_raw_manifest_built_from_raw_paths(tmp_path):
    """build_manifest với pipeline none → path là ảnh raw, không cần derivative."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from scripts.train import build_manifest
    from PIL import Image

    root = str(tmp_path)
    raw = os.path.join(root, "raw")
    classes = ["a", "b"]
    files = []
    for ci, c in enumerate(classes):
        d = os.path.join(raw, c)
        os.makedirs(d, exist_ok=True)
        for k in range(5):
            p = os.path.join(d, f"{c}{k}.jpg")
            Image.new("RGB", (64, 48), (ci * 100, 50, 90)).save(p)
            files.append(p)

    from src.datasets import DatasetConfig
    dcfg = DatasetConfig(dataset_id="rawds", classes=classes, root=root,
                         raw_dir=raw, derived_dir=os.path.join(root, "derived"),
                         manifests_dir=os.path.join(root, "manifests"),
                         preprocessing_pipeline="none",
                         split_ratios=(0.6, 0.2, 0.2), split_seed=42)
    scan = scan_dataset(dcfg)
    m = build_manifest(dcfg, scan, 42)
    assert len(m["train"]) + len(m["validation"]) + len(m["test"]) == 10
    assert all(it["path"].endswith(".jpg") for s in m.values() for it in s)