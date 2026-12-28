"""Tests for cleaning GSM8K solutions and corrupting their numbers."""
import random
import re

import pytest

from cdpo.data import clean, corrupt

RAW = ('He sold 48/2 = <<48/2=24>>24 clips for $1,250.50 each.\n'
       'That is 0 + 1 = <<0+1=1>>1 day, or .5 of 2 days.\n'
       '#### 1,080')
SOLUTION = ('He sold 48/2 = 24 clips for $1250.50 each.\n'
            'That is 0 + 1 = 1 day, or .5 of 2 days.\n'
            '#### 1080')
N_BODY = 9
SEEDS = range(200)


def edits(corrupted):
    """Map the position of each changed number to its new value, checking that only numbers changed."""
    pattern = r'\d*\.\d+|\d+'
    assert re.sub(pattern, 'N', corrupted) == re.sub(pattern, 'N', SOLUTION)
    pairs = zip(re.findall(pattern, SOLUTION), re.findall(pattern, corrupted))
    return {i: new for i, (old, new) in enumerate(pairs) if new != old}


def test_clean():
    assert clean(RAW) == (SOLUTION, '1080')
    assert clean('On days 4,5,6 he lost 7.\n#### -7 ') == ('On days 4,5,6 he lost 7.\n#### -7', '-7')


@pytest.mark.parametrize('k', [1, 2, 4, 8])
def test_corrupt_changes_final_answer_and_exactly_k_numbers(k):
    for seed in SEEDS:
        corrupted, n_changed = corrupt(SOLUTION, k, random.Random(seed))
        assert corrupted != SOLUTION
        assert N_BODY in edits(corrupted)  # the final answer comes after the body numbers
        assert len(edits(corrupted)) == n_changed == k


def test_corrupt_changes_everything_when_k_is_too_large():
    corrupted, n_changed = corrupt(SOLUTION, 50, random.Random(0))
    assert len(edits(corrupted)) == n_changed == N_BODY + 1


def test_corrupt_never_makes_a_number_negative():
    for seed in SEEDS:
        corrupted, _ = corrupt('0 and 1 and 2\n#### 0', 4, random.Random(seed))
        assert '-' not in corrupted


def test_corrupt_is_deterministic():
    for seed in SEEDS:
        assert corrupt(SOLUTION, 4, random.Random(seed)) == corrupt(SOLUTION, 4, random.Random(seed))


@pytest.mark.parametrize('k', [1, 2, 4])
def test_edits_for_k_are_inside_edits_for_2k(k):
    for seed in SEEDS:
        small = edits(corrupt(SOLUTION, k, random.Random(seed))[0])
        large = edits(corrupt(SOLUTION, 2 * k, random.Random(seed))[0])
        assert small.items() <= large.items()
