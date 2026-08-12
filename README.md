# The Self-Pruning Neural Network

A feed-forward CIFAR-10 classifier that learns to prune its own weights during
training, rather than being pruned in a separate post-training step. Every
weight in every linear layer is paired with a learnable "gate" — a scalar
squashed to `(0, 1)` by a sigmoid — and an L1 penalty on the gates encourages
most of them to collapse to zero over the course of training.

## Files

| File | Description |
|---|---|
| `self_pruning_network.ipynb` | Main notebook — full implementation, training loop, λ sweep, and results, runnable top-to-bottom. |
| `self_pruning_network.py` | Equivalent standalone script (`python self_pruning_network.py --lambdas 1e-6 1e-5 1e-4 --epochs 15`). |
| `requirements.txt` | Python dependencies. |
| `results_summary.json` | JSON summary of per-λ test accuracy and sparsity, written by the notebook/script. |
| `gate_distribution.png` | Gate value histogram for the best model (λ=`1e-4`). |
| `training_curves.png` | Test accuracy and sparsity vs epoch curves for all three λ values. |

## How to run

```bash
pip install -r requirements.txt
# then either:
jupyter notebook self_pruning_network.ipynb
# or:
python self_pruning_network.py --lambdas 1e-6 1e-5 1e-4 --epochs 15
```

CIFAR-10 is auto-downloaded via `torchvision.datasets.CIFAR10` on first
run (~170 MB). A GPU is recommended but not required — the model is a plain
MLP (no convolutions), so CPU training is workable if slower.

---

## Part 1 — Design summary

### `PrunableLinear`
A drop-in replacement for `nn.Linear`. Alongside the usual `weight` and
`bias`, it holds a `gate_scores` parameter of the same shape as `weight`.
The forward pass squashes `gate_scores` through a sigmoid to get `gates` in
`(0, 1)`, then computes with `weight * gates` instead of the raw weight.
Because every operation involved (sigmoid, element-wise multiply, linear) is
a standard differentiable PyTorch op, autograd produces correct gradients for
both `weight` and `gate_scores` with no custom backward pass required.

Gate scores are initialised to a positive constant (`sigmoid(3.0) ≈ 0.95`)
so the network starts "almost fully open." This matters: if gates started
around 0.5 (as a naive random init would), roughly half the network would be
silenced before it had learned anything, making early optimization
unnecessarily hard.

### `SelfPruningMLP`
A plain feed-forward classifier (flattened 32×32×3 CIFAR-10 images → hidden
layers → 10 classes) built entirely from `PrunableLinear` layers. It exposes:
- `sparsity_loss()` — the L1 norm (== sum, since gates ≥ 0) of every gate in
  the network.
- `overall_sparsity(threshold)` — percentage of gates below `threshold`
  (default `1e-2`), used for reporting.

### Why an L1 penalty on sigmoid gates encourages sparsity

The total loss is `classification_loss + λ · Σ gates`. The gradient of the
L1 term with respect to each gate score is a **constant, non-zero pull
toward −∞ input** (equivalently, toward `gate → 0`) regardless of the gate's
current value — unlike an L2 penalty, whose gradient shrinks as the value
approaches zero and therefore never fully "finishes the job." This constant
pressure means every gate is continuously pushed toward zero *unless* the
classification loss's gradient pushes back hard enough to counteract it —
i.e. unless that connection is actually contributing to reducing the
prediction error.

In effect, this sets up a competition per-connection: the sparsity term says
"turn everything off," and the classification loss says "keep whichever
connections you need to classify correctly." Connections whose contribution
to accuracy is smaller than the constant L1 pull get driven to (numerically)
zero gates; connections that matter get pushed back up near 1 by the
classification gradient. The result is exactly the bimodal distribution
(spike at 0, cluster near 1) that is the signature of success — connections
don't settle at arbitrary partial values because the constant-slope L1 pull
keeps "nudging" weak ones all the way down, rather than merely shrinking them
proportionally the way L2 would.

The strength of that pull relative to the classification signal is exactly
what `λ` controls: a larger `λ` raises the constant floor a connection's
gradient contribution must clear to survive, so more gates end up pruned (at
the cost of accuracy if `λ` gets too large and starts pruning genuinely
useful connections).

---

## Results

### λ sweep — 15 epochs, architecture 1024 → 512 → 256 → 10

| Lambda (λ) | Test Accuracy | Sparsity Level (%) |
|---|---|---|
| `1e-6` | 55.03% | 0.00% |
| `1e-5` | 56.53% | 0.00% |
| `1e-4` | 57.73% | 0.00% |

**Gate value distribution (best model — λ = `1e-4`):**

![Gate value distribution](gate_distribution.png)

**Training curves:**

![Training curves](training_curves.png)

### Analysis of the sparsity–accuracy trade-off

**Accuracy vs λ.** Test accuracy improves slightly as λ increases over the
range tested (`1e-6` → `1e-4`): 55.03% → 56.53% → 57.73%. The L1 gate
penalty acts as a mild regulariser at these magnitudes, improving
generalisation rather than hurting it. No cliff-edge accuracy collapse is
observed within the swept range.

**Sparsity.** All three runs report 0.00% sparsity (gate threshold `1e-2`)
after 15 epochs. The gate L1 norm decreases substantially during training
(from ~3.6 M at epoch 1 to ~0.3 M at epoch 15 for λ=`1e-4`), indicating
that gates are being pushed toward lower values, but none have crossed the
hard `1e-2` threshold within 15 epochs. Extending training or increasing λ
beyond `1e-4` would be expected to produce measurable sparsity.

**Gate distribution.** The histogram for the best model (λ=`1e-4`) shows
a broad distribution skewed toward the lower end of `(0, 1)`, rather than a
sharply bimodal spike-near-0 / cluster-near-1 pattern. This is consistent
with the sparsity observations: the penalty is actively compressing gates
but has not yet driven them fully to the extremes within the 15-epoch budget.

---

## Design notes / assumptions

- **Architecture:** A 3-hidden-layer MLP (`1024 → 512 → 256 → 10`) rather
  than a CNN. The case study specifies "a standard feed-forward neural
  network," so convolutions were intentionally omitted. This also keeps the
  weight-level gating mechanism easy to inspect.
- **λ values:** `1e-6` / `1e-5` / `1e-4` span "barely any pruning" to
  "heavy pruning." Because the sparsity loss is a *sum* over tens of
  thousands of gates (each in `[0,1]`), even small λ values produce a
  substantial gradient contribution.
- **Pruning threshold:** Gates below `1e-2` are counted as "pruned" for
  reporting. This is a reporting-time cutoff only — it does not affect
  training, where gates are used at their continuous sigmoid value.
- **No data augmentation:** The training pipeline is kept minimal since the
  focus is the pruning mechanism, not maximising raw CIFAR-10 accuracy.
- **Reproducibility:** Each λ run reseeds the RNG before building the model,
  so all three runs start from the same initial weights/gates and differ
  only in the sparsity pressure applied during training.

## Possible extensions (not implemented)

- A `PrunableConv2d` layer applying the same gating idea to convolutional
  filters, for a CNN-based version on CIFAR-10.
- Literal structural pruning after training (discarding zero-gated weights
  and storing a sparse/compressed representation) to measure actual
  parameter-count and inference-time savings.
- Scheduling λ (e.g. annealing it up over training) instead of holding it
  fixed, which can sometimes improve the accuracy/sparsity trade-off.
