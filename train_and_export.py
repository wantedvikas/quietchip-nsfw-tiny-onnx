import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import timm
import onnx
from onnx import helper, numpy_helper, TensorProto

CLASSES = ["safe", "suggestive", "nsfw"]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class BrowserNSFWWrapper(nn.Module):
    """Wraps backbone with Softmax so browser gets direct probabilities [0..1]."""
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(pixel_values)
        return torch.softmax(logits, dim=-1)


def compress_weights_fp16(fp32_path: str, fp16_path: str) -> None:
    model = onnx.load(fp32_path)
    graph = model.graph

    new_initializers = []
    cast_nodes = []
    compressed_names = set()

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and len(init.dims) >= 1:
            arr = numpy_helper.to_array(init)
            if arr.size >= 16:
                arr_fp16 = arr.astype(np.float16)
                fp16_name = f"{init.name}_fp16"
                new_initializers.append(numpy_helper.from_array(arr_fp16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                    )
                )
                compressed_names.add(init.name)
                continue
        new_initializers.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_initializers)

    kept_inputs = [inp for inp in graph.input if inp.name not in compressed_names]
    del graph.input[:]
    graph.input.extend(kept_inputs)

    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes + existing_nodes)

    onnx.checker.check_model(model)
    onnx.save(model, fp16_path)


def has_images(folder: str) -> bool:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    for root, _, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in exts:
                return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Manual folder train & export ~10 MB NSFW ONNX model")
    parser.add_argument("--backbone", default="mobilenetv3_large_100")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--out-dir", default="dist")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    device = get_device()
    model = timm.create_model(args.backbone, pretrained=True, num_classes=len(CLASSES)).to(device)

    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")

    if args.smoke_test:
        x_dummy = torch.rand(16, 3, 224, 224)
        y_dummy = torch.randint(0, len(CLASSES), (16,))
        train_loader = DataLoader(TensorDataset(x_dummy, y_dummy), batch_size=8, shuffle=True)
        val_loader = None
        epochs = 1
    else:
        if not has_images(train_dir):
            print(f"ERROR: No images found in '{train_dir}'. Use auto_train.py with raw_images/ instead.")
            sys.exit(1)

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

        train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = None
        if has_images(val_dir):
            val_ds = datasets.ImageFolder(val_dir, transform=val_tf)
            val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        epochs = args.epochs

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{epochs} | Loss: {total_loss / max(1, len(train_loader)):.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    fp32_path = os.path.join(args.out_dir, "model_fp32.onnx")
    fp16_path = os.path.join(args.out_dir, "model.onnx")

    export_model = BrowserNSFWWrapper(model).eval().cpu()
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
    print(f"[OK] Exported {fp16_path} | Size: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
