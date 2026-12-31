# Constrained DPO

Course project code: DPO with a constraint that stops preferred answers from losing likelihood, enforced by a learned Lagrange multiplier.

## Rules
- Minimal and readable: the smallest code that does the job. No speculative features, options, abstractions or dependencies.
- Functions over classes; flat modules in cdpo/. Each file starts with a short docstring and stays under about 200 lines.
- Dependencies: torch, transformers, datasets, numpy, matplotlib, pytest. Ask before adding anything.
- No TRL, accelerate, Lightning, Hydra, wandb, notebooks, logging frameworks or progress bars. Print one line every N steps.
- Each script in cdpo/ uses argparse and saves its full arguments: sft and train to runs/<name>/config.json, evaluate to runs/<name>/eval_config.json, data to runs/data/config.json, ref_cache to runs/ref_<pairs file>/config.json.
- Outputs: data/ for datasets, data/ref/ for reference caches, runs/<name>/ for each run (config.json, train.jsonl, model/, then eval_config.json, dev_pairs.jsonl, test_predictions.jsonl and, last, eval.json), results.csv for the summary, figures/ for plots. results.csv and figures/ are in git; data/ and runs/ are not.
- One --seed argument seeds python, numpy and torch.
- Device: cuda if available, else mps, else cpu. Weights and optimizer state stay in float32 everywhere; on cuda, run forward passes under torch.autocast with bfloat16. Never train a model loaded in pure bfloat16: at learning rates like 1e-6 its updates round to zero. On a Mac, export PYTORCH_ENABLE_MPS_FALLBACK=1 in the shell (run_all.sh does it); never set it from Python, where it only works before torch is imported.
- Every script in cdpo/ has --smoke: smoke paths (data/smoke/, and runs/sft_smoke/model as the reference model), the model 'tiny' wherever a base model is loaded, and 3 steps. It only changes defaults, so explicit options still win. SMOKE=1 bash scripts/run_all.sh runs the whole study this way, into runs/smoke/, in about 90 seconds.
- Tests: pytest, CPU only, under 30 seconds in total. Test our math and data code, not the libraries. Tests build their own tiny data in a temporary folder.
- Let errors surface: no try/except unless a prompt asks for it.

## The math (names in code match these)
- A pair: prompt x, preferred answer y_w (chosen), worse answer y_l (rejected).
- logp(y): sum of the log-probabilities of the response tokens, prompt excluded. n(y): number of response tokens.
- pc, pr: policy logp of chosen and rejected. rc, rr: reference logp, precomputed constants. nc: n(chosen).
- DPO margin m = beta * ((pc - rc) - (pr - rr)); DPO loss = mean(-logsigmoid(m)); default beta = 0.1.
- Drop of pair i: D_i = (rc_i - pc_i) / nc_i, in nats per token; positive means the preferred answer lost likelihood.
- Methods (--method):
  - dpo: the DPO loss.
  - sft_penalty: DPO loss + w * mean(-pc / nc); default w = 1.
  - dpop: DPO-Positive; the margin becomes m - beta * lam_dpop * relu(rc - pc); default lam_dpop = 50.
  - avg (Problem 1): DPO loss + lam * (mean(D) - eps); dual step lam = max(0, lam + lam_lr * (mean(D) - eps)).
  - cvar (Problem 2): t = (1 - alpha) quantile of a rolling buffer of recent drops (a data point, never interpolated); loss = DPO loss + lam * (t + mean(relu(D - t)) / alpha - eps), with t a constant; dual step lam = max(0, lam + lam_lr * (cvar_est - eps)), where cvar_est = t + mean(relu(buffer - t)) / alpha.
- Defaults for avg and cvar: eps = 0, lam_lr = 1, alpha = 0.2, a buffer of 256 drops. lam and t start at 0.
- Dual steps happen once per optimizer step, on detached values. train.jsonl logs lam and t after the step, so they act from the next step on.
- Answer tokens: the tokens of the final '#### <answer>' line of a response. pc_ans, rc_ans: policy and reference logp of the chosen answer's answer tokens. Answer drop = rc_ans - pc_ans, in nats. Logged for analysis only, never used in a loss.
- Sanity check: at step 0 the policy equals the reference, so every D must be about 0: |D| < 1e-4 in float32 (Mac, CPU), |D| < 1e-3 under bfloat16 autocast on cuda, where batch shapes change rounding. Print the largest |D| at step 0. The reference cache uses the same precision path as training, and dropout must be 0 (Qwen2's default; assert it when loading).

## The study (scripts/run_all.sh)
- Data: GSM8K. 500 training problems are held out as dev, 6,973 are left for both SFT and DPO, and the 1,319 test problems measure accuracy. A rejected answer is the solution with its final answer and k - 1 other numbers changed. data.py writes k = 1, 2, 4 and 8; the study uses k = 4. Run by hand, ref_cache, train and evaluate default to the k = 1 files.
- Model: Qwen/Qwen2.5-0.5B-Instruct. SFT at lr 1e-5 gives the reference, runs/sft/model; every DPO run starts from it, at lr 1e-6.
- Both train for 1 epoch of 32 pairs or examples per step (--batch-size 8 --grad-accum 4; on the 32 GB Mac, DPO runs use 4 and 8), 218 steps: warmup over the first 3%, then linear decay. Pairs longer than 512 tokens are skipped, never truncated.
- Main runs, for seeds 0, 1 and 2: dpo; sft_penalty with w = 0.1, 1 and 10; dpop with lam_dpop = 50; avg with eps = 0; cvar with alpha = 0.2 and eps = 0.
- Sweep, for the same seeds: avg with eps = 0.02, 0.05 and 0.1. That makes 30 runs, named <method>_k4[_<parameter>]_s<seed>, e.g. avg_k4_eps0.02_s1.
- A step whose output exists is skipped, and a run's model/ is deleted once it is evaluated (KEEP_MODELS=1 keeps it).
- On mps, empty the allocator's cache as you go (empty_cache in common.py; train does it after every micro-batch): batches differ in length, and without it memory grows until the Mac swaps.

## Library notes
- transformers 5.x: check the installed API instead of recalling 4.x. Use dtype= (not torch_dtype=) and always pass it explicitly. Call tokenizer(...) rather than encode_plus. apply_chat_template returns a BatchEncoding when tokenize=True; we use tokenize=False and tokenize the text ourselves.
