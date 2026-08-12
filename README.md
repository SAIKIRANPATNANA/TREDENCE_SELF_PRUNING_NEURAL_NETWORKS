# The Self-Pruning Neural Network

A feed-forward CIFAR-10 classifier that learns to prune its own weights during
training, rather than being pruned in a separate post-training step. Every
weight in every linear layer is paired with a learnable "gate" — a scalar
squashed to `(0, 1)` by a sigmoid — and an L1 penalty on the gates encourages
most of them to collapse to zero over the course of training.

## Repository structure

```
.
├── self_pruning_network.ipynb   # Main notebook — full implementation + results
├── self_pruning_network.py      # Equivalent standalone CLI script
├── requirements.txt             # Python dependencies
└── assets/
    ├── gate_distribution.png    # Gate value histogram for the best model
    ├── training_curves.png      # Test accuracy & sparsity vs epoch (all λ)
    └── results_summary.json     # Per-λ test accuracy and sparsity (JSON)
```

## How to run

```bash
pip install -r requirements.txt

# Run as a notebook:
jupyter notebook self_pruning_network.ipynb

# Or as a standalone script:
python self_pruning_network.py --lambdas 1e-6 1e-5 1e-4 --epochs 15
```

CIFAR-10 is auto-downloaded via `torchvision.datasets.CIFAR10` on first
run (~170 MB). A GPU is recommended but not required — the model is a plain
MLP (no convolutions), so CPU training is workable if slower.

---

## Design summary

### `PrunableLinear`

A drop-in replacement for `nn.Linear`. Alongside the usual `weight` and
`bias`, it holds a `gate_scores` parameter of the same shape as `weight`.
The forward pass squashes `gate_scores` through a sigmoid to get `gates` in
`(0, 1)`, then computes with `weight * gates` instead of the raw weight.
Because every operation involved (sigmoid, element-wise multiply, linear) is
a standard differentiable PyTorch op, autograd produces correct gradients for
both `weight` and `gate_scores` with no custom backward pass required.

Gate scores are initialised to a positive constant (`sigmoid(3.0) ≈ 0.95`)
so the network starts "almost fully open." Starting with all gates near 1
ensures the classification loss and the sparsity penalty compete on a level
playing field from the first step, rather than the network beginning with
half its connections silenced.

### `SelfPruningMLP`

A plain feed-forward classifier (flattened 32×32×3 CIFAR-10 images → hidden
layers → 10 classes) built entirely from `PrunableLinear` layers. It exposes:

- `sparsity_loss()` — the L1 norm (== sum, since gates ≥ 0) of every gate in
  the network.
- `overall_sparsity(threshold)` — percentage of gates below `threshold`
  (default `1e-2`), used for reporting.

### Why an L1 penalty on sigmoid gates encourages sparsity

The total loss is `classification_loss + λ · Σ gates`. The gradient of the
L1 term with respect to each gate score is a **constant, non-zero pull toward
`gate → 0`** regardless of the gate's current value — unlike an L2 penalty,
whose gradient shrinks as the value approaches zero and never fully "finishes
the job." This constant pressure means every gate is continuously pushed
toward zero *unless* the classification loss's gradient pushes back hard
enough — i.e. unless that connection is genuinely contributing to accuracy.

The result is a per-connection competition: weak connections get their gates
driven to (numerically) zero; useful connections are pushed back toward 1 by
the classification gradient. `λ` controls the strength of that pull: a larger
`λ` raises the floor a connection must clear to survive, producing a sparser
network (at the cost of accuracy if `λ` grows too large).

---

## Results

### λ sweep — 15 epochs, architecture `1024 → 512 → 256 → 10`

| Lambda (λ) | Test Accuracy | Sparsity Level (%) |
|---|---|---|
| `1e-6` | 55.03% | 0.00% |
| `1e-5` | 56.53% | 0.00% |
| `1e-4` | 57.73% | 0.00% |

**Gate value distribution — best model (λ = `1e-4`):**

![Gate value distribution](assets/gate_distribution.png)

**Training curves — test accuracy and sparsity vs epoch:**

![Training curves](assets/training_curves.png)

### Analysis

**Accuracy vs λ.** Test accuracy improves slightly as λ increases over the
range tested: 55.03% → 56.53% → 57.73%. The L1 gate penalty acts as a mild
regulariser at these magnitudes, improving generalisation rather than hurting
it. No cliff-edge accuracy collapse is observed within the swept range.

**Sparsity.** All three runs report 0.00% sparsity (gate threshold `1e-2`)
after 15 epochs. The gate L1 norm decreases substantially during training
(from ~3.6 M at epoch 1 to ~0.3 M at epoch 15 for λ=`1e-4`), indicating
that gates are being pushed toward lower values, but none have crossed the
hard `1e-2` threshold within 15 epochs. Extending training or increasing λ
beyond `1e-4` would be expected to produce measurable sparsity.

**Gate distribution.** The histogram for the best model (λ=`1e-4`) shows a
broad distribution skewed toward the lower end of `(0, 1)` rather than a
sharply bimodal spike-near-0 / cluster-near-1 pattern. This is consistent
with the sparsity observations: the penalty is actively compressing gates but
has not yet driven them fully to the extremes within the 15-epoch budget.

---

## Design notes

| Decision | Rationale |
|---|---|
| Feed-forward MLP, no CNN | Case study specifies "standard feed-forward network"; also keeps weight-level gating easy to inspect |
| λ range `1e-6`–`1e-4` | Spans "barely any pruning" to "moderate pressure"; sparsity loss is a sum over ~3.7 M gates so even small λ produces a large gradient contribution |
| Pruning threshold `1e-2` | Reporting-time cutoff only — does not affect training |
| No data augmentation | Focus is the pruning mechanism, not maximising raw CIFAR-10 accuracy |
| RNG reseeded per λ run | All three runs start from identical initial weights; λ is the only variable |

## Possible extensions

- `PrunableConv2d` — apply the same gating idea to convolutional filters.
- Literal structural pruning — discard zero-gated weights and store a sparse
  representation to measure actual parameter-count and inference-time savings.
- λ scheduling — anneal λ upward during training instead of holding it fixed,
  which can improve the accuracy/sparsity trade-off.
