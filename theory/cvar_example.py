"""Ten drops whose mean satisfies the average constraint while the worst 20% lose likelihood.
Run from the repository root: python -m theory.cvar_example"""
from math import isclose
from statistics import fmean

from cdpo.objectives import Buffer

DROPS = [-0.05, -0.04, -0.03, -0.02, -0.01, 0, 0, 0.01, 0.04, 0.06]


def main():
    mean, cvar = fmean(DROPS), Buffer(DROPS).cvar(0.2)
    print(f'mean {mean:.3f}, CVaR at alpha 0.2 {cvar:.3f}')
    print('PASS' if isclose(mean, -0.004) and isclose(cvar, 0.05) else 'FAIL')


if __name__ == '__main__':
    main()
