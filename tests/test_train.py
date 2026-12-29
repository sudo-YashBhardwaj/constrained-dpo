"""Two-step training runs of every method, with the tiny model on CPU."""
import json
import sys

import pytest
import torch

from cdpo import train
from cdpo.common import load_model, load_tokenizer
from cdpo.ref_cache import add_ref_logps

FIELDS = ['step', 'loss', 'dpo_loss', 'margin_mean', 'reward_acc', 'D_mean', 'displaced', 'cvar10', 'ans_drop',
          'rej_drop', 'lam', 't', 'lr', 'sec', 'mem_gb']


@pytest.fixture(scope='module')
def pairs_file(tmp_path_factory):
    pairs = [{'id': f'train-{i}', 'question': f'What is {i} + 4?', 'chosen': f'{i} + 4 = {i + 4}.\n#### {i + 4}',
              'rejected': f'{i} + 4 = {i + 4}.\n#### {i + 5}', 'k': 1, 'n_changed': 1} for i in range(8)]
    model = load_model('tiny', torch.device('cpu')).eval()
    rows = add_ref_logps(model, load_tokenizer('tiny'), pairs, batch_size=4, max_len=512)
    path = tmp_path_factory.mktemp('ref') / 'pairs.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


# eps = -0.1 is violated from the start, 0.1 is slack; only avg and cvar use it.
@pytest.mark.parametrize('method, eps', [(method, -0.1) for method in train.METHODS] + [('avg', 0.1), ('cvar', 0.1)])
def test_two_steps(method, eps, pairs_file, tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'get_device', lambda: torch.device('cpu'))
    monkeypatch.setattr(sys, 'argv', ['train', '--method', method, '--model', 'tiny', '--pairs', str(pairs_file),
                                      '--out', str(tmp_path), '--batch-size', '2', '--grad-accum', '2',
                                      '--lr', '1e-4', '--eps', str(eps), '--no-save'])
    train.main()
    rows = [json.loads(line) for line in (tmp_path / 'train.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == [1, 2]
    assert all(list(row) == FIELDS for row in rows)
    lams = [row['lam'] for row in rows]
    if method in ('avg', 'cvar') and eps < 0:
        assert 0 < lams[0] < lams[1]
    else:
        assert lams == [0, 0]
