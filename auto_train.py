import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
from typing import Dict, List, Tuple

from PIL import Image, ImageOps
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from train_and_export import BrowserNSFWWrapper, CLASSES, compress_weights_fp16, get_device

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TEACHER_ID = "hf_hub:Marqo/nsfw-image-detection-384"


def collect_images(folder: str) -> List[str]:
    paths: List[str] = []
    if not os.path.exists(folder):
        return paths
    for root, _, files in os.walk(folder):
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            if os.path.splitext(fname)[1].lower() in VALID_EXTS:
                paths.append(os.path.join(root, fname))
    return paths


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_open_rgb(path: str) -> Image.Image:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def teacher_prob_to_3class(p_nsfw: float) -> List[float]:
    """Maps teacher NSFW probability [0..1] into smooth 3-class [safe, suggestive, nsfw] targets."""
    p_nsfw = min(max(float(p_nsfw), 1e-5), 1.0 - 1e-5)
    p_safe = 1.0 - p_nsfw
    w_safe = p_safe ** 1.5
    w_nsfw = p_nsfw ** 1.5
    w_sug = 0.75 * math.exp(-((p_nsfw - 0.5) ** 2) / (2.0 * (0.16 ** 2)))
    total = w_safe + w_sug + w_nsfw
    return [w_safe / total, w_sug / total, w_nsfw / total]


def label_from_nsfw_prob(p_nsfw: float, low_th: float = 0.25, high_th: float = 0.75) -> str:
    if p_nsfw < low_th:
        return "safe"
    if p_nsfw < high_th:
        return "suggestive"
    return "nsfw"


def load_teacher(device: torch.device):
    print(f"Loading teacher model ({TEACHER_ID})...")
    teacher = timm.create_model(TEACHER_ID, pretrained=True).to(device).eval()
    data_cfg = timm.data.resolve_model_data_config(teacher)
    teacher_tf = timm.data.create_transform(**data_cfg, is_training=False)

    label_names = teacher.default_cfg.get("label_names", ["NSFW", "SFW"])
    nsfw_idx = 0
    for idx, name in enumerate(label_names):
        if "nsfw" in str(name).lower():
            nsfw_idx = idx
            break
    print(f"Teacher ready | Labels: {label_names} (NSFW index = {nsfw_idx})")
    return teacher, teacher_tf, nsfw_idx


@torch.no_grad()
def score_images_with_teacher(
    image_paths: List[str],
    teacher: nn.Module,
    teacher_tf,
    nsfw_idx: int,
    device: torch.device,
    batch_size: int = 16,
    cache_path: str = "teacher_cache.json",
) -> Dict[str, float]:
    cache: Dict[str, float] = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    results: Dict[str, float] = {}
    to_compute: List[Tuple[str, str]] = []

    for p in image_paths:
        digest = file_md5(p)
        if digest in cache:
            results[p] = float(cache[digest])
        else:
            to_compute.append((p, digest))

    if to_compute:
        print(f"Scoring {len(to_compute)} images with teacher model on {device}...")
        for start in range(0, len(to_compute), batch_size):
            batch = to_compute[start : start + batch_size]
            tensors = []
            valid_items = []
            for p, digest in batch:
                try:
                    img = safe_open_rgb(p)
                    tensors.append(teacher_tf(img))
                    valid_items.append((p, digest))
                except Exception as exc:
                    print(f"  [Skip unreadable] {p}: {exc}")

            if not tensors:
                continue

            x = torch.stack(tensors).to(device)
            probs = torch.softmax(teacher(x), dim=-1)
            nsfw_probs = probs[:, nsfw_idx].detach().cpu().tolist()

            for (p, digest), prob in zip(valid_items, nsfw_probs):
                prob_val = float(prob)
                results[p] = prob_val
                cache[digest] = prob_val

            done = min(start + batch_size, len(to_compute))
            print(f"  Teacher progress: {done}/{len(to_compute)}")

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    else:
        print(f"Loaded teacher scores for all {len(image_paths)} images from {cache_path}.")

    return results


def auto_sort_raw_images(
    raw_dir: str,
    dataset_dir: str,
    scores: Dict[str, float],
    val_ratio: float = 0.15,
    low_th: float = 0.25,
    high_th: float = 0.75,
) -> None:
    grouped: Dict[str, List[str]] = {"safe": [], "suggestive": [], "nsfw": []}
    for path, p_nsfw in scores.items():
        cls = label_from_nsfw_prob(p_nsfw, low_th=low_th, high_th=high_th)
        grouped[cls].append(path)

    rng = random.Random(42)
    counts = {"train": {"safe": 0, "suggestive": 0, "nsfw": 0}, "val": {"safe": 0, "suggestive": 0, "nsfw": 0}}

    for cls, items in grouped.items():
        rng.shuffle(items)
        val_count = max(1, int(len(items) * val_ratio)) if len(items) >= 5 else 0
        val_set = set(items[:val_count])

        for src in items:
            split = "val" if src in val_set else "train"
            digest = file_md5(src)[:10]
            dst = os.path.join(dataset_dir, split, cls, f"{digest}_{os.path.basename(src)}")
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
            counts[split][cls] += 1

    print("\nAuto-sorted raw_images into dataset/:")
    print(f"  Train -> safe: {counts['train']['safe']}, suggestive: {counts['train']['suggestive']}, nsfw: {counts['train']['nsfw']}")
    print(f"  Val   -> safe: {counts['val']['safe']}, suggestive: {counts['val']['suggestive']}, nsfw: {counts['val']['nsfw']}\n")


class DistillationImageDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, List[float], int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, soft_target, hard_idx = self.samples[idx]
        img = safe_open_rgb(path)
        x = self.transform(img)
        y_soft = torch.tensor(soft_target, dtype=torch.float32)
        return x, y_soft, hard_idx


def build_split_samples(
    split_dir: str,
    teacher_scores: Dict[str, float],
    blend_folder_label: bool = True,
) -> List[Tuple[str, List[float], int]]:
    samples: List[Tuple[str, List[float], int]] = []
    for cls_idx, cls_name in enumerate(CLASSES):
        cls_folder = os.path.join(split_dir, cls_name)
        for p in collect_images(cls_folder):
            if p not in teacher_scores:
                continue
            soft = teacher_prob_to_3class(teacher_scores[p])
            if blend_folder_label:
                onehot = [1.0 if i == cls_idx else 0.0 for i in range(len(CLASSES))]
                soft = [0.5 * s + 0.5 * h for s, h in zip(soft, onehot)]
            samples.append((p, soft, cls_idx))
    return samples


def main():
    parser = argparse.ArgumentParser(description="Auto-label & distill ~10 MB NSFW ONNX model on Mac")
    parser.add_argument("--raw-dir", default="raw_images", help="Folder with unsorted/mixed images to auto-label")
    parser.add_argument("--data-dir", default="dataset", help="Structured dataset/{train,val}/{safe,suggestive,nsfw}")
    parser.add_argument("--out-dir", default="dist", help="Output folder for browser-ready model.onnx")
    parser.add_argument(
        "--backbone",
        default="mobilenetv3_large_100",
        help="Student backbone: mobilenetv3_large_100 (~10.9 MB) or convnext_atto (~7.5 MB)",
    )
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Student batch size")
    parser.add_argument("--teacher-batch", type=int, default=16, help="Teacher scoring batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--low-th", type=float, default=0.25, help="NSFW prob threshold below which image is 'safe'")
    parser.add_argument("--high-th", type=float, default=0.75, help="NSFW prob threshold above which image is 'nsfw'")
    args = parser.parse_args()

    device = get_device()
    print(f"=== Quietchip Auto-Distillation Pipeline (Device: {device}) ===")

    raw_images = collect_images(args.raw_dir)
    existing_train = collect_images(os.path.join(args.data_dir, "train"))

    if not raw_images and not existing_train:
        print("\nERROR: Koi images nahi mili!")
        print("Aap in dono me se koi bhi ek kaam karein:")
        print("  Option A: Apni saari mixed images (safe, swimwear/gym, explicit) 'raw_images/' folder me daalein.")
        print("  Option B: Images ko 'dataset/train/{safe,suggestive,nsfw}' folders me daalein.")
        print("Phir dobara chalayein: python auto_train.py")
        sys.exit(1)

    teacher, teacher_tf, nsfw_idx = load_teacher(device)

    # Step 1: If raw_images has files, auto-label & split them into dataset/
    if raw_images:
        print(f"Found {len(raw_images)} images in '{args.raw_dir}/'. Auto-labeling with teacher...")
        raw_scores = score_images_with_teacher(
            raw_images, teacher, teacher_tf, nsfw_idx, device, batch_size=args.teacher_batch
        )
        auto_sort_raw_images(
            args.raw_dir, args.data_dir, raw_scores, low_th=args.low_th, high_th=args.high_th
        )

    # Step 2: Score all train & val images with teacher for soft distillation targets
    train_paths = collect_images(os.path.join(args.data_dir, "train"))
    val_paths = collect_images(os.path.join(args.data_dir, "val"))

    if len(train_paths) < 6:
        print(f"ERROR: Sirf {len(train_paths)} training images mili. Kam se kam 20-50+ images daalein taaki model achhe se seekh sake.")
        sys.exit(1)

    all_scores = score_images_with_teacher(
        train_paths + val_paths, teacher, teacher_tf, nsfw_idx, device, batch_size=args.teacher_batch
    )

    del teacher
    if device.type == "mps":
        torch.mps.empty_cache()

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    used_raw = len(raw_images) > 0
    train_samples = build_split_samples(
        os.path.join(args.data_dir, "train"), all_scores, blend_folder_label=not used_raw
    )
    val_samples = build_split_samples(
        os.path.join(args.data_dir, "val"), all_scores, blend_folder_label=not used_raw
    )

    train_loader = DataLoader(
        DistillationImageDataset(train_samples, train_tf),
        batch_size=min(args.batch_size, len(train_samples)),
        shuffle=True,
        num_workers=0,
    )
    val_loader = (
        DataLoader(
            DistillationImageDataset(val_samples, val_tf),
            batch_size=min(args.batch_size, len(val_samples)),
            shuffle=False,
            num_workers=0,
        )
        if val_samples
        else None
    )

    # Step 3: Train compact student model with KL-Divergence Distillation
    print(f"Training student ({args.backbone}) on {len(train_samples)} images for {args.epochs} epochs...")
    student = timm.create_model(args.backbone, pretrained=True, num_classes=len(CLASSES)).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(args.epochs):
        student.train()
        total_loss = 0.0
        for imgs, soft_targets, _ in train_loader:
            imgs = imgs.to(device)
            soft_targets = soft_targets.to(device)

            optimizer.zero_grad()
            logits = student(imgs)
            log_probs = F.log_softmax(logits, dim=-1)
            loss = F.kl_div(log_probs, soft_targets, reduction="batchmean")
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        msg = f"Epoch {epoch + 1}/{args.epochs} | Distill Loss: {total_loss / max(1, len(train_loader)):.4f}"

        if val_loader is not None:
            student.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for imgs, _, hard_labels in val_loader:
                    imgs = imgs.to(device)
                    hard_labels = hard_labels.to(device)
                    preds = student(imgs).argmax(dim=-1)
                    correct += (preds == hard_labels).sum().item()
                    total += hard_labels.size(0)
            acc = 100.0 * correct / max(1, total)
            msg += f" | Val Acc: {acc:.2f}% ({correct}/{total})"

        print(msg)

    # Step 4: Export ~10.9 MB FP16 browser-ready ONNX
    os.makedirs(args.out_dir, exist_ok=True)
    fp32_path = os.path.join(args.out_dir, "model_fp32.onnx")
    fp16_path = os.path.join(args.out_dir, "model.onnx")

    export_model = BrowserNSFWWrapper(student).eval().cpu()
    dummy_input = torch.randn(1, 3, 224, 224)

    export_kwargs = dict(
        input_names=["pixel_values"],
        output_names=["probabilities"],
        dynamic_axes={"pixel_values": {0: "batch_size"}, "probabilities": {0: "batch_size"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(export_model, dummy_input, fp32_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(export_model, dummy_input, fp32_path, **export_kwargs)

    compress_weights_fp16(fp32_path, fp16_path)
    os.remove(fp32_path)

    size_mb = os.path.getsize(fp16_path) / (1024 * 1024)
    print(f"\n[DONE] Trained & exported {fp16_path} ({size_mb:.2f} MB)!")
    print("Next:")
    print("  1. Browser test: python3 -m http.server 8080  -> http://localhost:8080/test_browser.html")
    print("  2. HF Upload:    python upload_to_hf.py --repo vikasghodke/quietchip-nsfw-tiny-onnx")


if __name__ == "__main__":
    main()
