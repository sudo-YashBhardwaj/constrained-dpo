# Constrained DPO

DPO trains a model to prefer good answers over bad ones, but it can also make the good answers less likely. This project limits that loss with a learned Lagrange multiplier, and compares the result with plain DPO and two existing fixes.

The task is grade-school math (GSM8K). Qwen2.5-0.5B-Instruct is first fine-tuned on correct solutions (SFT). Each method then trains it to prefer the correct solution over a copy with four numbers changed.

## Methods

The *drop* D is the log-probability per token that a correct solution lost since SFT. Positive means it became less likely.

| `--method` | Loss | What it does |
|---|---|---|
| `dpo` | DPO loss | plain DPO |
| `sft_penalty` | DPO loss + w * mean(-pc / nc) | rewards keeping correct solutions likely, with a fixed weight w |
| `dpop` | DPO loss, margin m - beta * lam_dpop * relu(rc - pc) | penalizes each drop inside the DPO margin |
| `avg` | DPO loss + lam * (mean(D) - eps) | limits the mean drop to eps |
| `cvar` | DPO loss + lam * (t + mean(relu(D - t)) / alpha - eps) | limits the mean of the worst drops (the top alpha share) to eps |

`avg` and `cvar` are the constrained methods. Their multiplier lam rises while the limit is exceeded and falls otherwise, never below 0. `CLAUDE.md` defines every symbol.

## Results

| Setting | Mean drop | Pairs with a drop | Worst-10% drop | DPO loss | Accuracy (%) |
|---|---|---|---|---|---|
| SFT, before DPO | 0 | 0% | 0 | 0.693 | 36.5 |
| dpo | 0.659 | 98.9% | 1.52 | 0.000034 | 22.0 (16.2–25.8) |
| sft_penalty, w = 0.1 | 0.021 | 66.8% | 0.113 | 0.00060 | 35.5 (34.8–36.7) |
| sft_penalty, w = 1 | 0.014 | 61.5% | 0.082 | 0.0025 | 35.5 (34.9–35.9) |
| sft_penalty, w = 10 | 0.011 | 59.3% | 0.069 | 0.0105 | 35.8 (34.9–36.3) |
| dpop, lam_dpop = 50 | 0.001 | 49.5% | 0.024 | 0.0383 | 36.1 (35.8–36.5) |
| avg, eps = 0 | 0.032 | 72.0% | 0.148 | 0.00048 | 36.3 (35.9–36.5) |
| avg, eps = 0.02 | 0.050 | 76.5% | 0.210 | 0.00024 | 35.6 (34.7–36.3) |
| avg, eps = 0.05 | 0.079 | 82.7% | 0.301 | 0.00016 | 34.6 (33.1–35.8) |
| avg, eps = 0.1 | 0.130 | 89.8% | 0.436 | 0.00011 | 32.8 (30.9–35.7) |
| cvar, alpha = 0.2, eps = 0 | 0.002 | 52.3% | 0.031 | 0.0090 | 36.1 (35.7–36.5) |

Means over three seeds, with the accuracy range in brackets. Drops and DPO loss are on 500 held-out pairs, accuracy on the 1,319 test problems (standard error about 1.3 points per run). `results.csv` has every run.

- Plain DPO makes almost every correct solution less likely and loses 14.5 points of accuracy.
- `cvar` matches the DPO loss of `sft_penalty` with w = 10, with less than half its worst-10% drop.
- `avg` with eps = 0 or 0.02 reaches the lowest DPO loss without a clear loss of accuracy, but its worst drops are larger. Looser limits start to cost accuracy.

### Figures

Each method keeps its colour throughout: `dpo` red, `sft_penalty` amber, `dpop` violet, `avg` blue (darker for a larger eps where several are shown) and `cvar` teal. "Displaced" means the pair has a drop, and λ is the multiplier lam.

**Drops on the held-out pairs.** Plain DPO spreads them widely; `avg` and `cvar` (both with eps = 0) keep them close to 0.

![Histograms of the held-out drops for dpo, avg and cvar](figures/drops.png)

**Training.** With plain DPO the mean drop keeps growing. `avg` needs its multiplier mostly early on, while that of `cvar` rises throughout. The late rise for `avg` is seed 0 only (see Limitations).

![Mean drop and multiplier during training](figures/training.png)

**Accuracy.** Only plain DPO falls clearly below the SFT model (dashed line). `avg` is shown at eps = 0.

![GSM8K accuracy of each method](figures/accuracy.png)

**What the limit does (`avg`).** Raising eps allows larger drops and lowers the DPO loss. On held-out pairs, the drop ends above the limit (dashed line).

![Mean drop and DPO loss of avg at each eps](figures/price.png)

**DPO loss against the worst drops.** Lower left is better. `cvar` sits well below `sft_penalty` with w = 10 at a similar loss.

![DPO loss against the worst-10% drop](figures/tradeoff.png)

**Accuracy against the mean drop, one point per run.** Accuracy holds up to a mean drop of about 0.06, then falls.

![GSM8K accuracy against the held-out mean drop](figures/acc_vs_drop.png)

## Setup

```
uv venv --python 3.11 && source .venv/bin/activate
uv pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132  # Linux GPU only; or cu134, cu135
uv pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1  # Mac only
```

The GPU path is untested. All results come from a Mac (M5, 32 GB).

## Run

```
SMOKE=1 bash scripts/run_all.sh   # quick test with a tiny model, about 90 seconds

bash scripts/run_all.sh           # the full study
python scripts/summarize.py       # results table, and results.csv
python scripts/figures.py         # plots, in figures/
```

On a Mac, run the full study with smaller batches, and keep the lid open so it doesn't sleep:

```
TRAIN_ARGS="--batch-size 4 --grad-accum 8" caffeinate -i bash scripts/run_all.sh
```

- **Time on the Mac:** 51 minutes per training run, 9 per evaluation, about 31 hours for all 30 runs.
- **After a crash:** run the same command again. Finished steps are skipped.
- **Models:** each run's model is deleted after its evaluation. Set `KEEP_MODELS=1` to keep them (1.9 GB each).
- **Reference model:** the one behind these results was trained with `python -m cdpo.sft --grad-ckpt`, at batch size 8. The Mac command uses 4, so expect slightly different numbers.

Tests: `pytest`. Theory checks, which print PASS or FAIL:

```
python -m theory.prop_a         # shared parameters let DPO lower a good answer's probability; free logits never do
python -m theory.cvar_example   # a mean drop within the limit can hide large drops in the worst 20%
```

## Files

- `cdpo/`: the steps, in order: `data.py`, `sft.py`, `ref_cache.py`, `train.py`, `evaluate.py`. Shared code is in `common.py` and `objectives.py`.
- `scripts/`: run the study, print the table, draw the figures.
- `results.csv`, `figures/`: every run's numbers, and the plots as PNG and PDF.
- `data/`, `runs/`: datasets and training outputs, not in git.

## Limitations

- SFT and DPO use the same problems, so the limit is checked on solutions the model has already learned. On held-out pairs, the mean drop of `avg` ends about 0.03 above eps.
- Seed 0 uses the same data order as SFT, which makes its `avg` drops look smaller. `python scripts/summarize.py --seeds 1 2` leaves it out.
- Reference caches (`data/ref/`) don't carry over between machines, because rounding differs. Delete them if you copy `data/`.
