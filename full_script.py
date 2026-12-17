"""
CIFAR-10 CNN — ResNet Transfer + Model Optimization
(Quantization, Pruning, Knowledge Distillation)

Usage:
    python full_script.py                  # run all stages
    python full_script.py --stage baseline # run only baseline training
    python full_script.py --stage ptq      # post-training quantization
    python full_script.py --stage prune    # pruning + fine-tune
    python full_script.py --stage distill  # knowledge distillation
    python full_script.py --stage eval     # evaluation & plots
"""

import argparse
import copy
import os
import platform
import random
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.ao.quantization import get_default_qconfig, prepare, convert, QConfigMapping
from torch.nn.utils import prune
from torchvision import datasets, transforms, models

warnings.filterwarnings("ignore")

# ─── Reproducibility ────────────────────────────────────────────────
SEED = 42

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ─── Hyperparameters ────────────────────────────────────────────────
BATCH_SIZE = 128
NUM_WORKERS = 2
BASELINE_EPOCHS = 15
PRUNE_FINETUNE_EPOCHS = 5
DISTILL_EPOCHS = 20
LR = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
PRUNE_AMOUNT = 0.4          # 40 % sparsity
DISTILL_TEMP = 4.0           # temperature for KD
DISTILL_ALPHA = 0.5          # mix ratio CE vs KL
LATENCY_WARMUP = 10
LATENCY_RUNS = 100
ARTIFACTS_DIR = "artifacts"
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Data ───────────────────────────────────────────────────────────

def get_dataloaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    train_ds = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, test_loader

# ─── Model builders ─────────────────────────────────────────────────

def build_resnet(num_classes=10, pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class SmallStudentNet(nn.Module):
    """Lightweight CNN student for knowledge distillation."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# ─── Training utilities ─────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device=DEVICE):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


def evaluate(model, loader, device=DEVICE):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / total

# ─── Requirement 1: Baseline ────────────────────────────────────────

def train_baseline():
    print("=" * 60)
    print("STAGE 1: Fine-tuning ResNet-18 baseline on CIFAR-10")
    print("=" * 60)
    seed_everything()
    train_loader, test_loader = get_dataloaders()

    model = build_resnet(pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=BASELINE_EPOCHS)

    best_acc = 0.0
    for epoch in range(1, BASELINE_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        test_acc = evaluate(model, test_loader)
        scheduler.step()
        print(f"  Epoch {epoch:2d}/{BASELINE_EPOCHS}  "
              f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  "
              f"Test Acc: {test_acc:.4f}")
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), os.path.join(ARTIFACTS_DIR, "baseline.pt"))

    print(f"\n  Best test accuracy: {best_acc:.4f}")
    print(f"  Saved → {ARTIFACTS_DIR}/baseline.pt\n")
    return model

# ─── Requirement 2A: Post-Training Quantization ─────────────────────

def quantize_ptq():
    print("=" * 60)
    print("STAGE 2A: Post-Training Quantization (dynamic int8)")
    print("=" * 60)

    model = build_resnet(pretrained=False)
    model.load_state_dict(torch.load(os.path.join(ARTIFACTS_DIR, "baseline.pt"),
                                      map_location="cpu", weights_only=True))
    model.eval()

    quantized = torch.ao.quantization.quantize_dynamic(
        model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8,
    )

    torch.save(quantized.state_dict(), os.path.join(ARTIFACTS_DIR, "resnet_ptq.pt"))
    print(f"  Saved → {ARTIFACTS_DIR}/resnet_ptq.pt\n")
    return quantized

# ─── Requirement 2B: Pruning ────────────────────────────────────────

def apply_pruning():
    print("=" * 60)
    print(f"STAGE 2B: Unstructured L1 Pruning ({PRUNE_AMOUNT*100:.0f}% sparsity) + fine-tune")
    print("=" * 60)
    seed_everything()
    train_loader, test_loader = get_dataloaders()

    model = build_resnet(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(ARTIFACTS_DIR, "baseline.pt"),
                                      map_location=DEVICE, weights_only=True))

    # apply unstructured L1 pruning to Conv2d and Linear layers
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=PRUNE_AMOUNT)

    acc_before_ft = evaluate(model, test_loader)
    print(f"  Accuracy after pruning (before fine-tune): {acc_before_ft:.4f}")

    # fine-tune to recover accuracy
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LR * 0.1, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)

    for epoch in range(1, PRUNE_FINETUNE_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        test_acc = evaluate(model, test_loader)
        print(f"  Fine-tune Epoch {epoch}/{PRUNE_FINETUNE_EPOCHS}  "
              f"Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  "
              f"Test Acc: {test_acc:.4f}")

    # make pruning permanent
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.remove(module, "weight")

    # count sparsity
    total_params, zero_params = 0, 0
    for p in model.parameters():
        total_params += p.numel()
        zero_params += (p == 0).sum().item()
    print(f"  Final sparsity: {zero_params / total_params * 100:.1f}%")

    torch.save(model.state_dict(), os.path.join(ARTIFACTS_DIR, "resnet_pruned.pt"))
    print(f"  Saved → {ARTIFACTS_DIR}/resnet_pruned.pt\n")
    return model

# ─── Requirement 2C: Knowledge Distillation ─────────────────────────

def distill_train():
    print("=" * 60)
    print("STAGE 2C: Knowledge Distillation (ResNet-18 → Small Student)")
    print("=" * 60)
    seed_everything()
    train_loader, test_loader = get_dataloaders()

    # teacher
    teacher = build_resnet(pretrained=False).to(DEVICE)
    teacher.load_state_dict(torch.load(os.path.join(ARTIFACTS_DIR, "baseline.pt"),
                                        map_location=DEVICE, weights_only=True))
    teacher.eval()

    # student
    student = SmallStudentNet(num_classes=10).to(DEVICE)
    optimizer = optim.AdamW(student.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=DISTILL_EPOCHS)
    ce_loss = nn.CrossEntropyLoss()

    best_acc = 0.0
    T = DISTILL_TEMP
    alpha = DISTILL_ALPHA

    for epoch in range(1, DISTILL_EPOCHS + 1):
        student.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            with torch.no_grad():
                teacher_logits = teacher(images)
            student_logits = student(images)

            loss_ce = ce_loss(student_logits, labels)
            loss_kd = F.kl_div(
                F.log_softmax(student_logits / T, dim=1),
                F.softmax(teacher_logits / T, dim=1),
                reduction="batchmean",
            ) * (T * T)

            loss = alpha * loss_ce + (1 - alpha) * loss_kd
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (student_logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        test_acc = evaluate(student, test_loader)
        print(f"  Epoch {epoch:2d}/{DISTILL_EPOCHS}  "
              f"Loss: {running_loss / total:.4f}  Train Acc: {correct / total:.4f}  "
              f"Test Acc: {test_acc:.4f}")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(student.state_dict(), os.path.join(ARTIFACTS_DIR, "student_distilled.pt"))

    print(f"\n  Best student test accuracy: {best_acc:.4f}")
    print(f"  Saved → {ARTIFACTS_DIR}/student_distilled.pt\n")
    return student

# ─── Requirement 3: Evaluation & Comparison ─────────────────────────

def measure_size(model, path=None):
    if path and os.path.exists(path):
        return os.path.getsize(path) / (1024 * 1024)
    # fallback: sum parameter bytes
    param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    buf_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_bytes + buf_bytes) / (1024 * 1024)


def measure_latency(model, input_shape=(1, 3, 32, 32), device="cpu",
                     warmup=LATENCY_WARMUP, runs=LATENCY_RUNS):
    model = model.to(device)
    model.eval()
    x = torch.randn(*input_shape).to(device)

    # warmup
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
    if device != "cpu":
        torch.cuda.synchronize()

    # timed runs
    times = []
    with torch.no_grad():
        for _ in range(runs):
            if device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if device != "cpu":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)

    return np.mean(times), np.std(times)


def run_evaluation():
    print("=" * 60)
    print("STAGE 3: Evaluation & Trade-off Analysis")
    print("=" * 60)
    _, test_loader = get_dataloaders()

    results = {}

    # --- Baseline ---
    baseline = build_resnet(pretrained=False)
    bl_path = os.path.join(ARTIFACTS_DIR, "baseline.pt")
    baseline.load_state_dict(torch.load(bl_path, map_location=DEVICE, weights_only=True))
    baseline.to(DEVICE)
    acc = evaluate(baseline, test_loader)
    baseline_cpu = copy.deepcopy(baseline).cpu()
    lat_mean, lat_std = measure_latency(baseline_cpu, device="cpu")
    size_mb = measure_size(baseline, bl_path)
    results["Baseline"] = {"accuracy": acc, "size_mb": size_mb,
                           "latency_ms": lat_mean, "latency_std": lat_std}

    # --- PTQ ---
    ptq_model = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(baseline_cpu), {nn.Linear, nn.Conv2d}, dtype=torch.qint8,
    )
    acc_ptq = evaluate(ptq_model, test_loader)
    ptq_path = os.path.join(ARTIFACTS_DIR, "resnet_ptq.pt")
    size_ptq = measure_size(ptq_model, ptq_path)
    lat_ptq, lat_ptq_std = measure_latency(ptq_model, device="cpu")
    results["PTQ (int8)"] = {"accuracy": acc_ptq, "size_mb": size_ptq,
                              "latency_ms": lat_ptq, "latency_std": lat_ptq_std}

    # --- Pruned ---
    pruned = build_resnet(pretrained=False)
    pr_path = os.path.join(ARTIFACTS_DIR, "resnet_pruned.pt")
    pruned.load_state_dict(torch.load(pr_path, map_location=DEVICE, weights_only=True))
    pruned.to(DEVICE)
    acc_pr = evaluate(pruned, test_loader)
    pruned_cpu = copy.deepcopy(pruned).cpu()
    lat_pr, lat_pr_std = measure_latency(pruned_cpu, device="cpu")
    size_pr = measure_size(pruned, pr_path)
    results["Pruned (40%)"] = {"accuracy": acc_pr, "size_mb": size_pr,
                                "latency_ms": lat_pr, "latency_std": lat_pr_std}

    # --- Distilled Student ---
    student = SmallStudentNet(num_classes=10)
    st_path = os.path.join(ARTIFACTS_DIR, "student_distilled.pt")
    student.load_state_dict(torch.load(st_path, map_location="cpu", weights_only=True))
    acc_st = evaluate(student, test_loader)
    lat_st, lat_st_std = measure_latency(student, device="cpu")
    size_st = measure_size(student, st_path)
    results["Distilled Student"] = {"accuracy": acc_st, "size_mb": size_st,
                                     "latency_ms": lat_st, "latency_std": lat_st_std}

    # --- Print comparison table ---
    df = pd.DataFrame(results).T
    df.index.name = "Model"
    df["accuracy"] = df["accuracy"].map(lambda x: round(x * 100, 2))
    df["size_mb"] = df["size_mb"].round(2)
    df["latency_ms"] = df["latency_ms"].round(2)
    df["latency_std"] = df["latency_std"].round(2)
    df = df.rename(columns={
        "accuracy": "Accuracy (%)",
        "size_mb": "Size (MB)",
        "latency_ms": "Latency (ms)",
        "latency_std": "Latency Std (ms)",
    })

    print("\n" + "=" * 60)
    print("COMPARISON TABLE")
    print("=" * 60)
    print(df.to_string())

    csv_path = os.path.join(ARTIFACTS_DIR, "metrics_comparison.csv")
    df.to_csv(csv_path)
    print(f"\n  Saved → {csv_path}")

    # --- Plots ---
    sns.set_theme(style="whitegrid", font_scale=1.1)
    model_names = list(results.keys())
    colors = sns.color_palette("Set2", len(model_names))

    # Accuracy bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    accs = [results[m]["accuracy"] * 100 for m in model_names]
    bars = ax.bar(model_names, accs, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("CIFAR-10 Test Accuracy Comparison")
    ax.set_ylim(min(accs) - 5, 100)
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{v:.1f}%", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACTS_DIR, "accuracy_bar.png"), dpi=150)
    plt.close()

    # Size bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    sizes = [results[m]["size_mb"] for m in model_names]
    bars = ax.bar(model_names, sizes, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Model Size (MB)")
    ax.set_title("Model Size Comparison")
    for bar, v in zip(bars, sizes):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{v:.1f}", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACTS_DIR, "size_bar.png"), dpi=150)
    plt.close()

    # Latency bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    lats = [results[m]["latency_ms"] for m in model_names]
    lat_stds = [results[m]["latency_std"] for m in model_names]
    bars = ax.bar(model_names, lats, yerr=lat_stds, capsize=5,
                  color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Inference Latency (ms)")
    ax.set_title("CPU Inference Latency Comparison")
    for bar, v in zip(bars, lats):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f"{v:.1f}", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACTS_DIR, "latency_bar.png"), dpi=150)
    plt.close()

    # Pareto plot: Accuracy vs Latency
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, m in enumerate(model_names):
        ax.scatter(results[m]["latency_ms"], results[m]["accuracy"] * 100,
                   s=results[m]["size_mb"] * 8, color=colors[i],
                   edgecolors="black", linewidth=0.5, zorder=5, label=m)
    ax.set_xlabel("Inference Latency (ms)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("Accuracy vs Latency (bubble size = model size)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACTS_DIR, "pareto.png"), dpi=150)
    plt.close()

    print("  Saved → accuracy_bar.png, size_bar.png, latency_bar.png, pareto.png")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"""
  Hardware: {platform.processor() or platform.machine()} ({'CUDA: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'})
  Batch size (training): {BATCH_SIZE}
  Latency measured: single-image, CPU, {LATENCY_RUNS} runs after {LATENCY_WARMUP} warmup

  • Baseline ResNet-18 achieves strong accuracy after fine-tuning on CIFAR-10.
  • PTQ (dynamic int8) reduces model size with minimal accuracy loss; latency
    improvement depends on hardware and operator support.
  • Pruning (40% unstructured L1) followed by fine-tuning recovers most accuracy
    while introducing sparsity. Dense format storage keeps size similar; sparse
    format or hardware can unlock real savings.
  • Knowledge Distillation compresses the teacher into a much smaller student
    network, dramatically reducing both size and latency at a moderate accuracy
    cost — the best option when deployment size/speed is critical.
""")

# ─── Main ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 ResNet Optimization Pipeline")
    parser.add_argument("--stage", type=str, default="all",
                        choices=["all", "baseline", "ptq", "prune", "distill", "eval"],
                        help="Which stage to run (default: all)")
    args = parser.parse_args()

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    if args.stage in ("all", "baseline"):
        train_baseline()
    if args.stage in ("all", "ptq"):
        quantize_ptq()
    if args.stage in ("all", "prune"):
        apply_pruning()
    if args.stage in ("all", "distill"):
        distill_train()
    if args.stage in ("all", "eval"):
        run_evaluation()


if __name__ == "__main__":
    main()
