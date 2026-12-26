# Constrained DPO

Course project code: DPO with a constraint that stops preferred answers from losing likelihood, enforced by a learned Lagrange multiplier.

## Rules
- Minimal and readable: the smallest code that does the job. No speculative features, options, abstractions or dependencies.
- Functions over classes; flat modules in cdpo/. Each file starts with a short docstring and stays under about 200 lines.
- Dependencies: torch, transformers, datasets, numpy, matplotlib, pytest. Ask before adding anything.
- No TRL, accelerate, Lightning, Hydra, wandb, notebooks, logging frameworks or progress bars. Print one line every N steps.
- Each script uses argparse and saves its full arguments to runs/<name>/config.json.
- Outputs: data/ for datasets and caches, runs/<name>/ for each run (config.json, train.jsonl, eval.json, model/), figures/ for plots.
- One --seed argument seeds python, numpy and torch.
- Device: cuda if available, else mps, else cpu. bfloat16 on cuda, float32 elsewhere. On a Mac, set PYTORCH_ENABLE_MPS_FALLBACK=1.
- Every script has --smoke: smoke paths (data/smoke/, and runs/sft_smoke/model as the reference model), the model 'tiny' wherever a base model is loaded, and a few steps. A smoke run finishes on a laptop in about a minute.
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
  - sft_penalty: DPO loss + w * mean(-pc / nc).
  - dpop: DPO-Positive; the margin becomes m - beta * lam_dpop * relu(rc - pc).
  - avg (Problem 1): DPO loss + lam * (mean(D) - eps); dual step lam = max(0, lam + lam_lr * (mean(D) - eps)).
  - cvar (Problem 2): t = (1 - alpha) quantile of a rolling buffer of recent drops; loss = DPO loss + lam * (t + mean(relu(D - t)) / alpha - eps), with t a constant; dual step lam = max(0, lam + lam_lr * (cvar_est - eps)), where cvar_est = t + mean(relu(buffer - t)) / alpha.
  - eq: like avg, but lam is not clipped at 0 (equality constraint).
- Dual steps happen once per optimizer step, on detached values.

## Library notes
- transformers 5.x: check the installed API instead of recalling 4.x. Use dtype= (not torch_dtype=) and always pass it explicitly. Call tokenizer(...) rather than encode_plus. apply_chat_template returns a BatchEncoding when tokenize=True; we use tokenize=False and tokenize the text ourselves.
