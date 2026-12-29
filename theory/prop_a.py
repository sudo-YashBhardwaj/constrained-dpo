"""Proposition A, numerically: with free logits DPO never lowers a preferred answer's probability; with shared
parameters it can, even for pairs whose own margin rose. Run from the repository root: python -m theory.prop_a"""
import torch

from cdpo.objectives import dpo_loss

SEEDS, PROMPTS, ANSWERS, DIM, STEPS = 20, 200, 20, 8, 500


def train(params, logits, chosen, rejected):
    """Run Adam on the DPO loss; return the preferred probabilities, (STEPS + 1, PROMPTS), and the final margins."""
    params = params.clone().requires_grad_()
    optimizer = torch.optim.Adam([params], lr=0.01)
    prompts = torch.arange(PROMPTS)
    probs = []
    for step in range(STEPS + 1):
        logp = logits(params).log_softmax(-1)
        pc, pr = logp[prompts, chosen], logp[prompts, rejected]
        probs.append(pc.detach().exp())
        if step == 0:
            rc, rr = pc.detach(), pr.detach()
        loss, margin = dpo_loss(pc, pr, rc, rr, beta=0.1)
        if step < STEPS:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return torch.stack(probs), margin.detach()


def main():
    torch.set_default_dtype(torch.float64)
    rises, free, shared, strict = [], [], [], []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        # One pair per prompt: two different answers, so none is both preferred and rejected.
        chosen, rejected = torch.rand(PROMPTS, ANSWERS).argsort(dim=1)[:, :2].T
        features = torch.randn(PROMPTS, ANSWERS, DIM)

        probs, _ = train(torch.randn(PROMPTS, ANSWERS), lambda z: z, chosen, rejected)
        rises.append((probs[1:] > probs[:-1]).all().item())
        free.append((probs[-1] < probs[0]).double().mean().item())

        probs, margin = train(torch.randn(DIM), lambda theta: features @ theta, chosen, rejected)
        fell = probs[-1] < probs[0]
        shared.append(fell.double().mean().item())
        strict.append((fell & (margin > 0)).double().mean().item())  # every margin starts at 0

    print(f'free logits: every preferred probability rises at every step in {sum(rises)} of {SEEDS} seeds; '
          f'displaced {min(free):.1%} to {max(free):.1%}')
    print(f'shared parameters: displaced {min(shared):.1%} to {max(shared):.1%}; '
          f'displaced although their margin rose {min(strict):.1%} to {max(strict):.1%}')
    print('PASS' if all(rises) and max(free) == 0 and min(strict) > 0 else 'FAIL')


if __name__ == '__main__':
    main()
