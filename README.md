# Optimizer & Grokking Research Infrastructure

This project is a basic ML experiment with gradient descent/SGD along with other optimizers
I found interesting (matrix orthogonalization w/ Muon Newton-Schulz iteration, exponential moving average Shampoo preconditioning) on the toy task of modular arithmetic to examine speed/efficiency of alternative optimization methods for grokking. 
The main research question at hand was regarding the geometry of an optimizer and how it  would affect grokking speed and final weight structure after training. To ensure that differences in efficiency and trajectories are applicable to the optimizer structure specifically, all optimizers incorporate these characteristics:
- decoupled weights
- effective weight decay rate (defined as learning rate * weight decay) of 0.001 
- 50/50 training/validation data split
- 10,000 steps

MLP layer order was an embedding layer, two fully connected (dense + activation function) layers, then output head.
Optimizer math is found in src/optimizers.py -- I used PyTorch libraries on MLP and transformers.

## Project Layout

- `src/data.py` — Modular arithmetic dataset generator (`add`, `sub`, `mul` mod `p`) and train/val splits.
- `src/models.py` — `ModularMLP` and `ModularTransformer` (explicit 2D `Linear` weight matrices) for basic neural network classes.
- `src/optimizers.py` — Working `GeneralGD` baseline + `torch.optim.Optimizer` stubs (`MatrixOrthogonalOptimizer`, `SecondOrderOptimizer`) with optimizer math left to you.
- `src/metrics.py` — Loss/accuracy evaluation, raw weight norm logging, and `compute_custom_diagnostics` hook for your own measurements.
- `src/train.py` — Basic PyTorch training loop, deterministic seeding, JSONL logging (`runs/<name>/metrics.jsonl`), and checkpoint saving.
- `scripts/check_env.py` — Verifies PyTorch and benchmarks CPU vs. MPS matmul speed.
- `scripts/plot_run.py` — Plots train/val loss and accuracy from one or more `runs/<name>` directories.
- `scripts/run_experiment.py` — Experimental controls and ablations -- run project from here.

The final reports can be found in the `runs` directory, with each optimizer having a corresponding folder including its final weights, training accuracy/norm trajectory over steps, and other important statistics. Also in `runs` is a set of graphs comparing optimizers based on training accuracy, loss (used Pytorch's CrossEntropyLoss function for this), and weight norm.

## Findings

| Optimizer | `lr` | `wd` | Memorization (`100%` train) | `val_loss` Peak (Step) | Grokking (`99%` / `100%` val) | Time to `100%` | Final Norm | `fc2` Spectral Norm ($\sigma_1$) | `fc2` Effective Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`adamw`** | `1e-3` | `1.0` | 100 | 13.47 (200) | 2,700 / **2,900** | **14.8 s** | 41.88 | 6.41 | 18.0 |
| **`gd`** (`GeneralGD`) | `0.1` | `0.01` | 400 | 11.38 (500) | 3,300 / **3,900** | 19.5 s | **30.90** | 5.37 | 10.1 |
| **`second_order`** (EMA Shampoo) | `0.01` | `0.1` | 400 | 11.64 (500) | 3,400 / **4,400** | 31.9 s | 41.21 | 7.56 | **5.9** |
| **`matrix_orth`** (Muon NS) | `0.004` | `0.25` | 800 | 12.43 (1,900) | 7,500 / **9,500** | 66.4 s | 85.23 | **4.52** | **202.6** |

All optimizers converge to 100% validation accuracy, but are suited for different metrics. On the same effective decay rate, full grokking was achieved by AdamW at step 2900, gradient descent at step 3900, second-order optimization at step 4400, and matrix orthogonalization at step 9500.

Results display that EMA Shampoo preconditioning for second-order optimization was able to compress to the *lowest effective rank* of 5.9 in the final fully-connected layer due to preconditioning of the gradient on the left and right that serves to equalize step sizes across dimensions and improve pruning from weight decay. 

Full-batch gradient descent achieved the *lowest Frobenius norm* since it's inherently row-space constrained and leaves the orthogonal null-space at 0 to minimize weight vector norm.

Matrix orthogonalization with Muon Newton-Schulz achieved the *lowest spectral norm* but had nearly full-rank weights since it factors out singular value as a factor in its steps -- therefore, updates move along all nonzero singular directions and not just the largest ones. While it may appear to grok undesirably at first glance, it's important to note that it remains highly stable when weight decay changes, such that other models may get trapped in saddle points or at the `W = 0` point while it continues to slowly optimize.

Both AdamW and Muon Newton-Schulz monotonically decreased towards `training loss = 0`, while gradient descent and EMA Shampoo had a small rebound after memorization around step 1,200. This was because weight decay in gradient descent/EMA Shampoo weakened memorized weights and subsequently weakened their logits. However, AdamW and Muon NS never experienced this due to canceling out gradient magnitude in their updates.