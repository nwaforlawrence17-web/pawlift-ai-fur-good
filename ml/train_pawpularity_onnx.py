"""Stage 2: Train & export INT8 MobileNetV3-Small ONNX for Pawpularity + 12 flags + 128-d embeddings.

Designed for Google Colab Pro / Kaggle Notebook with official Kaggle Pawpularity data,
with a --synthetic-fallback mode for local end-to-end pipeline verification.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.preprocessing import PAWPULARITY_FLAGS, SPECIES_CLASSES, preprocess_image_nchw

DEFAULT_PAWPULARITY_DIR = ROOT_DIR / "data" / "raw" / "petfinder-pawpularity-score"
FP32_ONNX_PATH = ROOT_DIR / "ml" / "pawpularity_mobilenetv3_fp32.onnx"
INT8_ONNX_PATH = ROOT_DIR / "backend" / "models" / "pawpularity_mobilenetv3_int8.onnx"
VISION_METRICS_PATH = ROOT_DIR / "backend" / "models" / "vision_metrics.json"


def _synthesize_pet_image(
    flags: dict[str, int],
    species_cls: int,
    seed: int,
) -> Image.Image:
    """Create a deterministic synthetic 224x224 image reflecting composition flags & class (0=Dog, 1=Cat, 2=Other)."""
    rng = np.random.default_rng(seed)
    if species_cls == 2:
        # Non-pet scenery / geometric object pattern
        sky_rgb = tuple(int(c) for c in rng.integers(140, 235, size=3))
        ground_rgb = tuple(int(c) for c in rng.integers(45, 115, size=3))
        img = Image.new("RGB", (224, 224), color=sky_rgb)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 128, 224, 224], fill=ground_rgb)
        obj_rgb = tuple(int(c) for c in rng.integers(180, 245, size=3))
        draw.rectangle([42, 48, 178, 152], fill=obj_rgb)
        return img

    base_rgb = (
        tuple(int(c) for c in rng.integers(70, 155, size=3))
        if species_cls == 0
        else tuple(int(c) for c in rng.integers(165, 225, size=3))
    )
    img = Image.new("RGB", (224, 224), color=base_rgb)
    draw = ImageDraw.Draw(img)

    radius = 68 if flags.get("Near", 0) else 44
    cx, cy = 112 + int(rng.integers(-14, 15)), 114 + int(rng.integers(-14, 15))
    fur_rgb = (
        tuple(int(c) for c in rng.integers(35, 130, size=3))
        if species_cls == 0
        else tuple(int(c) for c in rng.integers(140, 235, size=3))
    )

    if species_cls == 0:
        # Floppy dog ears
        draw.ellipse([cx - radius - 14, cy - 18, cx - radius + 14, cy + 36], fill=(55, 40, 30))
        draw.ellipse([cx + radius - 14, cy - 18, cx + radius + 14, cy + 36], fill=(55, 40, 30))
    else:
        # Pointed cat ears
        draw.polygon([(cx - radius + 6, cy - 18), (cx - radius // 3, cy - radius - 20), (cx - 6, cy - radius + 12)], fill=fur_rgb)
        draw.polygon([(cx + 6, cy - radius + 12), (cx + radius // 3, cy - radius - 20), (cx + radius - 6, cy - 18)], fill=fur_rgb)

    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=fur_rgb)

    if flags.get("Eyes", 0) == 1 and flags.get("Face", 0) == 1:
        eye_offset = radius // 3
        draw.ellipse([cx - eye_offset - 8, cy - 16, cx - eye_offset + 8, cy], fill=(20, 20, 20))
        draw.ellipse([cx + eye_offset - 8, cy - 16, cx + eye_offset + 8, cy], fill=(20, 20, 20))

    if flags.get("Occlusion", 0) == 1:
        draw.rectangle([cx - 35, cy - 10, cx + 35, cy + 25], fill=(90, 90, 90))

    if flags.get("Blur", 0) == 1:
        img = img.filter(ImageFilter.GaussianBlur(radius=2.5))

    return img


def load_pawpularity_samples(
    data_dir: Path,
    synthetic_fallback: bool,
    max_samples: int = 2000,
    adoption_dir: Path | None = None,
    non_pet_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Load Kaggle Pawpularity (+ optional Adoption Prediction Dog/Cat & Other images) or synthetic fallback.

    Returns (x, y_score, y_flags, y_species, has_paw_label, data_source) so auxiliary
    species datasets never leak imputed constant targets into Pawpularity loss or RMSE.
    """
    csv_path = data_dir / "train.csv"
    img_dir = data_dir / "train"
    if csv_path.exists() and img_dir.exists():
        x_list: list[np.ndarray] = []
        y_score: list[float] = []
        y_flags: list[list[float]] = []
        y_species: list[int] = []
        has_paw: list[float] = []
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for idx, row in enumerate(csv.DictReader(handle)):
                if idx >= max_samples:
                    break
                img_file = img_dir / f"{row['Id']}.jpg"
                if not img_file.exists():
                    continue
                with Image.open(img_file) as im:
                    x_list.append(preprocess_image_nchw(im)[0])
                y_score.append(float(row["Pawpularity"]) / 100.0)
                y_flags.append([float(row[col]) for col in PAWPULARITY_FLAGS])
                # Optional species_label column (0=Dog, 1=Cat, 2=Other), -1 if unlabeled
                raw_sp = row.get("species_label")
                y_species.append(int(raw_sp) if raw_sp not in (None, "") else -1)
                has_paw.append(1.0)

        # Optional Adoption Prediction supervision for ground-truth Dog (Type=1->0) and Cat (Type=2->1)
        ad_dir = adoption_dir or (data_dir.parent / "petfinder-adoption-prediction")
        ad_csv = ad_dir / "train" / "train.csv"
        ad_img_dir = ad_dir / "train_images"
        if ad_csv.exists() and ad_img_dir.exists():
            added = 0
            with ad_csv.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    if added >= max_samples // 2:
                        break
                    p_img = ad_img_dir / f"{row['PetID']}-1.jpg"
                    if not p_img.exists():
                        continue
                    sp_type = int(row.get("Type", 1))
                    if sp_type not in (1, 2):
                        continue
                    with Image.open(p_img) as im:
                        x_list.append(preprocess_image_nchw(im)[0])
                    # Masked out during Pawpularity regression & flag BCE (has_paw = 0.0)
                    y_score.append(0.0)
                    y_flags.append([0.0] * len(PAWPULARITY_FLAGS))
                    y_species.append(0 if sp_type == 1 else 1)
                    has_paw.append(0.0)
                    added += 1

        # Optional non-pet ("Other") images directory (recursively scans subfolders)
        if non_pet_dir is not None and non_pet_dir.exists():
            other_paths = sorted(
                p
                for p in non_pet_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if other_paths:
                rng_other = np.random.default_rng(42)
                rng_other.shuffle(other_paths)
                for p_other in other_paths[: max_samples // 4]:
                    with Image.open(p_other) as im:
                        x_list.append(preprocess_image_nchw(im)[0])
                    # Masked out during Pawpularity regression & flag BCE (has_paw = 0.0)
                    y_score.append(0.0)
                    y_flags.append([0.0] * len(PAWPULARITY_FLAGS))
                    y_species.append(2)
                    has_paw.append(0.0)

        return (
            np.asarray(x_list, dtype=np.float32),
            np.asarray(y_score, dtype=np.float32),
            np.asarray(y_flags, dtype=np.float32),
            np.asarray(y_species, dtype=np.int64),
            np.asarray(has_paw, dtype=np.float32),
            "kaggle_official",
        )

    if not synthetic_fallback:
        raise FileNotFoundError(
            f"Kaggle Pawpularity dataset not found in {data_dir}. "
            "Pass --synthetic-fallback for local smoke ONNX export."
        )

    rng = np.random.default_rng(42)
    n_synth = 480
    x_list = []
    y_score = []
    y_flags = []
    y_species = []
    has_paw = []
    for idx in range(n_synth):
        species_cls = 0 if idx % 10 < 4 else (1 if idx % 10 < 8 else 2)
        flags_vec = [
            int(rng.random() < 0.15),  # Subject Focus
            int(rng.random() < (0.72 if species_cls < 2 else 0.05)),  # Eyes
            int(rng.random() < (0.80 if species_cls < 2 else 0.05)),  # Face
            int(rng.random() < 0.55),  # Near
            int(rng.random() < 0.12),  # Action
            int(rng.random() < 0.10),  # Accessory
            int(rng.random() < 0.12),  # Group
            int(rng.random() < 0.08),  # Collage
            int(rng.random() < 0.18),  # Human
            int(rng.random() < 0.18),  # Occlusion
            int(rng.random() < 0.08),  # Info
            int(rng.random() < 0.22),  # Blur
        ]
        flags_dict = dict(zip(PAWPULARITY_FLAGS, flags_vec))
        score = float(
            np.clip(
                36.0
                + 16.0 * flags_dict["Eyes"]
                + 11.0 * flags_dict["Face"]
                + 7.0 * flags_dict["Near"]
                - 18.0 * flags_dict["Blur"]
                - 10.0 * flags_dict["Occlusion"]
                - (14.0 if species_cls == 2 else 0.0)
                + rng.normal(0.0, 6.0),
                5.0,
                98.0,
            )
        )
        im = _synthesize_pet_image(flags_dict, species_cls=species_cls, seed=1000 + idx)
        x_list.append(preprocess_image_nchw(im)[0])
        y_score.append(score / 100.0)
        y_flags.append([float(v) for v in flags_vec])
        y_species.append(species_cls)
        has_paw.append(1.0)

    return (
        np.asarray(x_list, dtype=np.float32),
        np.asarray(y_score, dtype=np.float32),
        np.asarray(y_flags, dtype=np.float32),
        np.asarray(y_species, dtype=np.int64),
        np.asarray(has_paw, dtype=np.float32),
        "synthetic_kaggle_distribution",
    )


def train_and_export_onnx(
    data_dir: Path = DEFAULT_PAWPULARITY_DIR,
    synthetic_fallback: bool = False,
    epochs: int = 3,
    use_pretrained_backbone: bool = True,
    max_samples: int = 2000,
    adoption_dir: Path | None = None,
    non_pet_dir: Path | None = None,
) -> dict[str, Any]:
    """Train MobileNetV3-Small multi-task model, export ONNX, and INT8-quantize."""
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from onnxruntime.quantization import (
        QuantType,
        quant_pre_process,
        quantize_dynamic,
    )
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    class PawpularityMobileNetV3(nn.Module):
        def __init__(self, pretrained: bool = True) -> None:
            super().__init__()
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            backbone = mobilenet_v3_small(weights=weights)
            self.features = backbone.features
            self.avgpool = backbone.avgpool
            self.proj = nn.Sequential(
                nn.Linear(576, 128),
                nn.Hardswish(),
            )
            self.pawpularity_head = nn.Linear(128, 1)
            self.flags_head = nn.Linear(128, len(PAWPULARITY_FLAGS))
            self.species_head = nn.Linear(128, len(SPECIES_CLASSES))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            feat = self.avgpool(self.features(x)).flatten(1)
            raw_emb = self.proj(feat)
            embedding = F.normalize(raw_emb, p=2.0, dim=1)
            score_0_100 = torch.sigmoid(self.pawpularity_head(embedding)) * 100.0
            flag_logits = self.flags_head(embedding)
            species_logits = self.species_head(embedding) * 6.0
            return score_0_100.squeeze(-1), flag_logits, embedding, species_logits

    x_np, y_score_np, y_flags_np, y_species_np, has_paw_np, data_source = load_pawpularity_samples(
        data_dir=data_dir,
        synthetic_fallback=synthetic_fallback,
        max_samples=max_samples,
        adoption_dir=adoption_dir,
        non_pet_dir=non_pet_dir,
    )

    perm = np.random.default_rng(42).permutation(len(x_np))
    x_np = x_np[perm]
    y_score_np = y_score_np[perm]
    y_flags_np = y_flags_np[perm]
    y_species_np = y_species_np[perm]
    has_paw_np = has_paw_np[perm]

    n_val = max(32, int(0.2 * len(x_np)))
    x_tr, x_va = x_np[:-n_val], x_np[-n_val:]
    s_tr, s_va = y_score_np[:-n_val], y_score_np[-n_val:]
    f_tr, f_va = y_flags_np[:-n_val], y_flags_np[-n_val:]
    sp_tr, sp_va = y_species_np[:-n_val], y_species_np[-n_val:]
    hp_tr, hp_va = has_paw_np[:-n_val], has_paw_np[-n_val:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PawpularityMobileNetV3(pretrained=use_pretrained_backbone).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr),
            torch.from_numpy(s_tr),
            torch.from_numpy(f_tr),
            torch.from_numpy(sp_tr),
            torch.from_numpy(hp_tr),
        ),
        batch_size=32,
        shuffle=True,
    )

    model.train()
    for _ in range(epochs):
        for bx, bs, bf, bsp, bhp in loader:
            bx = bx.to(device)
            bs = bs.to(device)
            bf = bf.to(device)
            bsp = bsp.to(device)
            bhp = bhp.to(device)
            pred_score, pred_flags, _, pred_species = model(bx)
            valid_paw = bhp > 0.5
            valid_sp = bsp >= 0
            loss = torch.tensor(0.0, device=device)
            if valid_paw.any():
                loss_reg = F.mse_loss(pred_score[valid_paw] / 100.0, bs[valid_paw])
                loss_cls = F.binary_cross_entropy_with_logits(pred_flags[valid_paw], bf[valid_paw])
                loss = loss + loss_reg + 0.35 * loss_cls
            if valid_sp.any():
                loss = loss + 0.60 * F.cross_entropy(pred_species[valid_sp], bsp[valid_sp])
            if not (valid_paw.any() or valid_sp.any()):
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    model_cpu = model.to("cpu")
    INT8_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    FP32_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy_input,
        str(FP32_ONNX_PATH),
        input_names=["image"],
        output_names=["pawpularity_score", "flag_logits", "embedding", "species_logits"],
        dynamic_axes={
            "image": {0: "batch"},
            "pawpularity_score": {0: "batch"},
            "flag_logits": {0: "batch"},
            "embedding": {0: "batch"},
            "species_logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    prep_onnx_path = FP32_ONNX_PATH.with_name("pawpularity_mobilenetv3_prep.onnx")
    quant_pre_process(str(FP32_ONNX_PATH), str(prep_onnx_path))

    quantize_dynamic(
        model_input=str(prep_onnx_path),
        model_output=str(INT8_ONNX_PATH),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    if prep_onnx_path.exists():
        prep_onnx_path.unlink()

    # Compare FP32 vs INT8 drift and CPU latency
    sess_fp32 = ort.InferenceSession(str(FP32_ONNX_PATH), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(INT8_ONNX_PATH), providers=["CPUExecutionProvider"])

    fp32_scores, _, _, _ = sess_fp32.run(None, {"image": x_va})
    t0 = time.perf_counter()
    int8_scores, _, _, int8_species_logits = sess_int8.run(None, {"image": x_va})
    batch_ms = (time.perf_counter() - t0) * 1000.0

    # Single-image latency check
    single_times = []
    sample = x_va[:1]
    for _ in range(15):
        ts = time.perf_counter()
        sess_int8.run(None, {"image": sample})
        single_times.append((time.perf_counter() - ts) * 1000.0)

    valid_paw_va = hp_va > 0.5
    val_rmse_int8 = (
        float(np.sqrt(np.mean((int8_scores[valid_paw_va] - s_va[valid_paw_va] * 100.0) ** 2)))
        if valid_paw_va.any()
        else None
    )
    quant_mae_delta = (
        float(np.mean(np.abs(fp32_scores[valid_paw_va] - int8_scores[valid_paw_va])))
        if valid_paw_va.any()
        else float(np.mean(np.abs(fp32_scores - int8_scores)))
    )
    valid_sp_va = sp_va >= 0
    species_val_acc = (
        float(np.mean(np.argmax(int8_species_logits[valid_sp_va], axis=1) == sp_va[valid_sp_va]))
        if valid_sp_va.any()
        else None
    )

    report = {
        "data_source": data_source,
        "num_train": int(len(x_tr)),
        "num_val": int(len(x_va)),
        "num_val_pawpularity": int(valid_paw_va.sum()),
        "num_val_species": int(valid_sp_va.sum()),
        "fp32_onnx_mb": round(FP32_ONNX_PATH.stat().st_size / (1024 * 1024), 3),
        "int8_onnx_mb": round(INT8_ONNX_PATH.stat().st_size / (1024 * 1024), 3),
        "val_rmse_int8": round(val_rmse_int8, 4) if val_rmse_int8 is not None else None,
        "fp32_vs_int8_mae_delta": round(quant_mae_delta, 4),
        "species_val_acc_int8": round(species_val_acc, 4) if species_val_acc is not None else None,
        "single_image_p50_ms": round(float(np.median(single_times)), 2),
        "val_batch_ms": round(batch_ms, 2),
    }
    VISION_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & export INT8 MobileNetV3-Small ONNX.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_PAWPULARITY_DIR)
    parser.add_argument("--synthetic-fallback", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    report = train_and_export_onnx(
        data_dir=args.data_dir,
        synthetic_fallback=args.synthetic_fallback,
        epochs=args.epochs,
        use_pretrained_backbone=not args.no_pretrained,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
