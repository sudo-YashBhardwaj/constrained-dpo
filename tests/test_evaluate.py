"""Tests for reading the predicted answer out of generated text."""
import pytest

from cdpo.evaluate import parse_answer


@pytest.mark.parametrize('text, answer', [
    ('#### 1,234', 1234),
    ('so 5 apples.', 5),
    ('answer: -3.5', -3.5),
    ('no number here', None),
    ('2 + 3 = 5\n#### 5 apples for 2 days', 5),  # the number right after ####, not the last one
    ('She pays $1,250.50 in total', 1250.5),
    ('He has 10-3', 3),  # a subtraction, not a negative answer
    ('#### 2/3', 2 / 3),
    ('#### 5 1/3', 5 + 1 / 3),
    ('#### 5/0', 5),  # not a fraction
])
def test_parse_answer(text, answer):
    assert parse_answer(text) == answer
