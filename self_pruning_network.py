"""
self_pruning_network.py

The Self-Pruning Neural Network -- a feed-forward CIFAR-10 classifier whose
weights are individually gated by a learnable, sigmoid-squashed "gate score".
An L1 penalty on the gates pushes unimportant connections to zero during
ordinary training, so the network prunes itself as it learns instead of
requiring a separate post-training pruning pass.

This script mirrors the accompanying notebook (self_pruning_network.ipynb)
but is structured as a runnable command-line script, per the case study's
"single, well-commented Python script" deliverable.

Usage
-----
    python self_pruning_network.py --lambdas 1e-6 1e-5 1e-4 --epochs 15

Outputs
-------
    results_summary.json   -- lambda / test_accuracy / sparsity_pct table
    gate_distribution.png  -- histogram of gate values for the best model
    training_curves.png    -- test accuracy & sparsity vs epoch, per lambda
"""

import argparse
import json
import math
from typing import Dict, List

import numpy as np
import matplotlib
matplotlib.use("Agg")  # safe for headless / CLI runs
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

SEED = 42


# --------------------------------------------------------------------------
# Part 1: The "Prunable" Linear Layer
# --------------------------------------------------------------------------
class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear where every weight has a learnable,
    sigmoid-gated "importance" score. Gates close to 0 effectively remove the
    corresponding connection from the forward pass; gates close to 1 leave it
    untouched.

    Parameters
    ----------
    in_features, out_features : int
        Same meaning as in nn.Linear.
    bias : bool
        Whether to include a bias term.
    gate_init : float
        Initial value fed into every entry of `gate_scores` *before* the
        sigmoid. A positive value (default 3.0 -> sigmoid ~ 0.95) starts the
        layer close to "fully open" so the sparsity penalty has to actively
        earn every pruned connection during training, rather than the
        network starting half-pruned at random.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True, gate_init: float = 3.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard nn.Linear-style parameters.
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

        # One learnable gate score per weight entry, same shape as `weight`.
        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), float(gate_init)))

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def gates(self) -> torch.Tensor:
        """Current gate values in (0, 1), same shape as `weight`."""
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.gates
        pruned_weight = self.weight * gates  # element-wise gating
        return F.linear(x, pruned_weight, self.bias)

    @torch.no_grad()
    def sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction (0-1) of gates below `threshold`, i.e. effectively pruned."""
        return (self.gates < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


# --------------------------------------------------------------------------
# Part 2: The network + sparsity loss
# --------------------------------------------------------------------------
class SelfPruningMLP(nn.Module):
    """
    Feed-forward CIFAR-10 classifier built from PrunableLinear layers.

    Parameters
    ----------
    input_dim : int
        Flattened input size. 32*32*3 = 3072 for CIFAR-10.
    hidden_dims : tuple[int, ...]
        Sizes of the hidden PrunableLinear layers.
    num_classes : int
        Number of output classes (10 for CIFAR-10).
    dropout : float
        Standard dropout applied after each hidden activation. Unrelated to
        gate-based pruning -- just ordinary regularisation.
    """

    def __init__(self, input_dim: int = 3 * 32 * 32, hidden_dims=(1024, 512, 256),
                 num_classes: int = 10, dropout: float = 0.2):
        super().__init__()
        dims = [input_dim] + list(hidden_dims)
        self.hidden_layers = nn.ModuleList([
            PrunableLinear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        ])
        self.output_layer = PrunableLinear(dims[-1], num_classes)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = self.dropout(self.activation(layer(x)))
        return self.output_layer(x)  # logits

    def prunable_layers(self) -> List[PrunableLinear]:
        return list(self.hidden_layers) + [self.output_layer]

    def sparsity_loss(self) -> torch.Tensor:
        """
        Sum of the L1 norm of the gate tensor of every PrunableLinear layer.
        Gates live in (0, 1), so L1 norm == plain sum -- no abs() needed.
        """
        return sum(layer.gates.sum() for layer in self.prunable_layers())

    @torch.no_grad()
    def total_and_active_gates(self, threshold: float = 1e-2):
        total, active = 0, 0
        for layer in self.prunable_layers():
            g = layer.gates
            total += g.numel()
            active += (g >= threshold).sum().item()
        return total, active

    @torch.no_grad()
    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Percentage of gates across the whole network below `threshold`."""
        total, active = self.total_and_active_gates(threshold)
        return 100.0 * (total - active) / total

    @torch.no_grad()
    def all_gate_values(self) -> np.ndarray:
        """Flatten every gate value in the network into one numpy array (for plotting)."""
        return torch.cat([layer.gates.flatten() for layer in self.prunable_layers()]).cpu().numpy()


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def load_cifar10(data_root: str = "./data", transform=None):
    """
    Get CIFAR-10 train/test datasets, trying faster options before falling
    back to torchvision's default (which pulls from a university server and
    can be slow depending on your connection).

    Order of attempts:
      1. Already downloaded under `data_root`? Just load it, no network call.
      2. Hugging Face Hub mirror via the `datasets` library -- CDN backed,
         usually noticeably faster than the default.
      3. torchvision's normal downloader, as a last resort.
    """
    import os

    cifar_dir = os.path.join(data_root, "cifar-10-batches-py")
    if os.path.isdir(cifar_dir):
        print("Found CIFAR-10 already downloaded, loading from disk.")
        train_ds = torchvision.datasets.CIFAR10(root=data_root, train=True, download=False, transform=transform)
        test_ds = torchvision.datasets.CIFAR10(root=data_root, train=False, download=False, transform=transform)
        return train_ds, test_ds

    try:
        print("Trying Hugging Face mirror (pip install datasets if this isn't available)...")
        from datasets import load_dataset

        hf_train = load_dataset("uoft-cs/cifar10", split="train")
        hf_test = load_dataset("uoft-cs/cifar10", split="test")

        class HFCIFAR10(torch.utils.data.Dataset):
            """Wraps a Hugging Face CIFAR-10 split so it behaves like a normal torch Dataset."""
            def __init__(self, hf_dataset, transform):
                self.hf_dataset = hf_dataset
                self.transform = transform

            def __len__(self):
                return len(self.hf_dataset)

            def __getitem__(self, idx):
                item = self.hf_dataset[idx]
                image = item["img"].convert("RGB")
                label = item["label"]
                if self.transform is not None:
                    image = self.transform(image)
                return image, label

        print("Loaded CIFAR-10 from Hugging Face.")
        return HFCIFAR10(hf_train, transform), HFCIFAR10(hf_test, transform)

    except Exception as e:
        print(f"Hugging Face path didn't work ({e}), falling back to torchvision's default downloader...")
        train_ds = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
        test_ds = torchvision.datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)
        return train_ds, test_ds


def get_dataloaders(batch_size: int = 128, data_root: str = "./data"):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    train_dataset, test_dataset = load_cifar10(data_root=data_root, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# --------------------------------------------------------------------------
# Part 3: Training loop, evaluation, experiment runner
# --------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, lambda_, device):
    model.train()
    total_cls_loss, total_sparsity_loss, correct, seen = 0.0, 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        cls_loss = F.cross_entropy(logits, labels)
        sparsity_loss = model.sparsity_loss()
        loss = cls_loss + lambda_ * sparsity_loss
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_cls_loss += cls_loss.item() * batch_size
        total_sparsity_loss += sparsity_loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += batch_size

    return {
        "train_cls_loss": total_cls_loss / seen,
        "train_sparsity_loss": total_sparsity_loss / seen,
        "train_acc": correct / seen,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return {"test_loss": total_loss / seen, "test_acc": correct / seen}


def run_experiment(lambda_: float, train_loader, test_loader, num_epochs: int = 15, lr: float = 1e-3,
                    hidden_dims=(1024, 512, 256), sparsity_threshold: float = 1e-2,
                    device=None, verbose: bool = True) -> Dict:
    """
    Train one SelfPruningMLP end-to-end for a given sparsity weight `lambda_`
    and return the trained model together with its metrics.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)  # keep initial weights comparable across lambdas
    model = SelfPruningMLP(hidden_dims=hidden_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    for epoch in range(1, num_epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, lambda_, device)
        test_metrics = evaluate(model, test_loader, device)
        sparsity = model.overall_sparsity(sparsity_threshold)

        epoch_record = {**train_metrics, **test_metrics, "sparsity_pct": sparsity, "epoch": epoch}
        history.append(epoch_record)

        if verbose:
            print(
                f"[lambda={lambda_:.0e}] epoch {epoch:02d}/{num_epochs} | "
                f"train_acc={train_metrics['train_acc']:.3f} | "
                f"test_acc={test_metrics['test_acc']:.3f} | "
                f"sparsity={sparsity:.1f}% | "
                f"cls_loss={train_metrics['train_cls_loss']:.3f} | "
                f"gate_L1={train_metrics['train_sparsity_loss']:.1f}"
            )

    final = history[-1]
    return {
        "lambda": lambda_,
        "test_acc": final["test_acc"],
        "sparsity_pct": final["sparsity_pct"],
        "history": history,
        "model": model,
    }


def plot_gate_distribution(result: Dict, out_path: str = "gate_distribution.png", threshold: float = 1e-2):
    gate_values = result["model"].all_gate_values()
    plt.figure(figsize=(8, 5))
    plt.hist(gate_values, bins=60, color="#4C72B0", edgecolor="black", linewidth=0.3)
    plt.axvline(threshold, color="red", linestyle="--", linewidth=1, label=f"pruning threshold ({threshold:.0e})")
    plt.xlabel("Gate value (sigmoid(gate_scores))")
    plt.ylabel("Count")
    plt.title(f"Gate value distribution -- lambda={result['lambda']:.0e} "
              f"(test_acc={result['test_acc']*100:.1f}%, sparsity={result['sparsity_pct']:.1f}%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_training_curves(results: List[Dict], out_path: str = "training_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in results:
        epochs = [h["epoch"] for h in r["history"]]
        test_acc = [h["test_acc"] * 100 for h in r["history"]]
        sparsity = [h["sparsity_pct"] for h in r["history"]]
        label = f"lambda={r['lambda']:.0e}"
        axes[0].plot(epochs, test_acc, marker="o", markersize=3, label=label)
        axes[1].plot(epochs, sparsity, marker="o", markersize=3, label=label)

    axes[0].set_title("Test accuracy vs epoch")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Test accuracy (%)")
    axes[0].legend()

    axes[1].set_title("Sparsity vs epoch")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Sparsity (%)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train self-pruning MLPs on CIFAR-10 across a lambda sweep.")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[1e-6, 1e-5, 5e-5],
                         help="Sparsity-loss weights to sweep over (low, medium, high).")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs per lambda.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument("--threshold", type=float, default=1e-2, help="Gate value below which a weight is 'pruned'.")
    parser.add_argument("--data-root", type=str, default="./data", help="Where to download/cache CIFAR-10.")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders(batch_size=args.batch_size, data_root=args.data_root)

    results = []
    for lam in args.lambdas:
        print(f"\n{'='*70}\nTraining with lambda = {lam:.0e}\n{'='*70}")
        result = run_experiment(lam, train_loader, test_loader, num_epochs=args.epochs, lr=args.lr,
                                 sparsity_threshold=args.threshold, device=device)
        results.append(result)

    print(f"\n{'Lambda':>10} | {'Test Accuracy':>14} | {'Sparsity Level (%)':>19}")
    print("-" * 50)
    for r in results:
        print(f"{r['lambda']:>10.0e} | {r['test_acc']*100:>13.2f}% | {r['sparsity_pct']:>18.2f}%")

    summary = [
        {"lambda": r["lambda"], "test_accuracy": r["test_acc"], "sparsity_pct": r["sparsity_pct"]}
        for r in results
    ]
    with open("results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved results_summary.json")

    best_result = max(results, key=lambda r: r["test_acc"])
    plot_gate_distribution(best_result, threshold=args.threshold)
    print("Saved gate_distribution.png")

    plot_training_curves(results)
    print("Saved training_curves.png")


if __name__ == "__main__":
    main()
