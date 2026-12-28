"""Tests for the reference log-probability cache, with the tiny model on CPU."""
import pytest
import torch

from cdpo.common import collate, encode, format_prompt, load_model, load_tokenizer, response_text, sequence_logps
from cdpo.ref_cache import add_ref_logps

MAX_LEN = 150
LONG = 'and one more ' * 100


def make_pair(i, chosen_body, rejected_body):
    return {'id': f'train-{i}', 'question': f'What is {i} + 4?', 'chosen': f'{chosen_body}\n#### {i + 4}',
            'rejected': f'{rejected_body}\n#### {i + 5}', 'k': 1, 'n_changed': 1}


PAIRS = [make_pair(0, 'It is 4.', 'It is 4.'),
         make_pair(1, 'Short.', LONG),
         make_pair(2, 'We add 2 and 4, which gives 6 in total.', 'We add.'),
         make_pair(3, LONG, 'Short.'),
         make_pair(4, 'So 4 + 4 = 8.', 'So 4 + 4 = 8, which is the sum of the two numbers.'),
         make_pair(5, 'Add 5 and 4.', 'Add 5 and 4.')]
KEPT = [PAIRS[0], PAIRS[2], PAIRS[4], PAIRS[5]]


@pytest.fixture(scope='module')
def tokenizer():
    return load_tokenizer('tiny')


@pytest.fixture(scope='module')
def model():
    return load_model('tiny', torch.device('cpu')).eval()


@pytest.fixture(scope='module')
def rows(model, tokenizer):
    return add_ref_logps(model, tokenizer, PAIRS, batch_size=3, max_len=MAX_LEN)


def test_long_pairs_are_skipped_and_the_rest_keep_order_and_fields(rows):
    new = {'rc', 'rr', 'nc', 'nr', 'rc_ans'}
    assert [{key: value for key, value in row.items() if key not in new} for row in rows] == KEPT
    assert all(new <= row.keys() for row in rows)


def test_cached_values_equal_direct_computation(model, tokenizer, rows):
    for row in rows:
        direct = {}
        for name in ('chosen', 'rejected'):
            batch = collate([encode(tokenizer, format_prompt(tokenizer, row['question']),
                                    response_text(tokenizer, row[name]), MAX_LEN)], tokenizer.pad_token_id)
            with torch.no_grad():
                direct[name] = sequence_logps(model, batch['input_ids'], batch['attention_mask'],
                                              [batch['resp_mask'], batch['ans_mask']])
        (rc, nc), (rc_ans, _) = direct['chosen']
        (rr, nr), _ = direct['rejected']
        assert (row['nc'], row['nr']) == (nc.item(), nr.item())
        assert [row['rc'], row['rr'], row['rc_ans']] == pytest.approx([rc.item(), rr.item(), rc_ans.item()], rel=1e-5)
