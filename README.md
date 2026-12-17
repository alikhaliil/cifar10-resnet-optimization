# CIFAR-10 CNN — ResNet Transfer + Model Optimization

Image classifier on CIFAR-10 using a pre-trained ResNet-18, with three optimization
techniques: post-training quantization, pruning, and knowledge distillation.

## Environment

| Item       | Value                              |
|------------|------------------------------------|
| Language   | Python 3.10+                       |
| Framework  | PyTorch 2.x                        |
| Dataset    | CIFAR-10 (auto-downloaded)         |
| GPU        | Optional (CUDA); CPU works fine    |

### Install dependencies

```bash
pip install torch torchvision numpy pandas matplotlib seaborn
```

## How to run

### Full pipeline (all stages)

```bash
python full_script.py
```

### Individual stages

```bash
python full_script.py --stage baseline   # fine-tune ResNet-18
python full_script.py --stage ptq        # post-training quantization
python full_script.py --stage prune      # pruning + fine-tune
python full_script.py --stage distill    # knowledge distillation
python full_script.py --stage eval       # evaluation, table & plots
```

Stages must run in order the first time (each depends on `artifacts/baseline.pt`).

## Project structure

```
.
├── full_script.py              # Main script (all stages)
├── README.md
├── artifacts/
│   ├── baseline.pt             # Fine-tuned ResNet-18
│   ├── resnet_ptq.pt           # Quantized model (dynamic int8)
│   ├── resnet_pruned.pt        # Pruned model (40% L1 unstructured)
│   ├── student_distilled.pt    # Distilled student network
│   ├── metrics_comparison.csv  # Size / latency / accuracy table
│   ├── accuracy_bar.png
│   ├── size_bar.png
│   ├── latency_bar.png
│   └── pareto.png
└── data/                       # CIFAR-10 (auto-downloaded)
```

## Optimization techniques

| Technique      | Method                                                        |
|----------------|---------------------------------------------------------------|
| Quantization   | Dynamic post-training quantization (int8) via `torch.ao`      |
| Pruning        | Unstructured L1 pruning (40% sparsity) + fine-tune to recover |
| Distillation   | ResNet-18 teacher → lightweight 5-layer CNN student, KD loss   |

## Hyperparameters

| Parameter            | Value  |
|----------------------|--------|
| Batch size           | 128    |
| Baseline epochs      | 15     |
| Prune fine-tune epochs | 5    |
| Distillation epochs  | 20     |
| Learning rate        | 0.01   |
| Prune sparsity       | 40%    |
| Distill temperature  | 4.0    |
| Distill alpha        | 0.5    |
| Seed                 | 42     |

## Results summary

Results vary by hardware. Expected approximate values on a modern CPU:

| Model            | Accuracy (%) | Size (MB) | Latency (ms) |
|------------------|--------------|-----------|---------------|
| Baseline         | ~93-95       | ~44       | ~15-25        |
| PTQ (int8)       | ~93-95       | ~12-20    | ~10-20        |
| Pruned (40%)     | ~92-94       | ~44       | ~15-25        |
| Distilled Student| ~88-91       | ~1-2      | ~2-5          |

- **PTQ** reduces size with minimal accuracy loss.
- **Pruning** introduces sparsity but dense storage keeps file size similar;
  sparse-aware hardware/formats unlock further gains.
- **Distillation** offers the largest size/latency reduction at a moderate accuracy cost.

## Reproducibility

- All random seeds fixed (`SEED = 42`).
- Hyperparameters logged in script and this README.
- Checkpoints saved under `artifacts/`.
