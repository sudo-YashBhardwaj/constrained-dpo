"""Tests for encoding, batching and sequence log-probabilities, with the tiny model on CPU."""
import pytest
import torch

from cdpo.common import collate, encode, format_prompt, load_model, load_tokenizer, response_text, sequence_logps

QUESTION = 'Ann has 3 pens and buys 4 more. How many pens does she have?'
CHOSEN = 'She has 3 + 4 = 7 pens.\n#### 7'
REJECTED = 'She has 3 + 4 = 7 pens, so the number of pens is 12\n#### 12'


@pytest.fixture(scope='module')
def tokenizer():
    return load_tokenizer('tiny')


@pytest.fixture(scope='module')
def model():
    return load_model('tiny', torch.device('cpu'))


@pytest.fixture(scope='module')
def items(tokenizer):
    prompt = format_prompt(tokenizer, QUESTION)
    return [encode(tokenizer, prompt, response_text(tokenizer, solution), 512) for solution in (CHOSEN, REJECTED)]


def logps(model, batch):
    with torch.no_grad():
        return sequence_logps(model, batch['input_ids'], batch['attention_mask'],
                              [batch['resp_mask'], batch['ans_mask']])


def test_logps_match_token_by_token_computation(model, tokenizer, items):
    results = logps(model, collate(items, tokenizer.pad_token_id))
    for (logp_sum, n_tokens), name in zip(results, ('resp_mask', 'ans_mask')):
        for row, item in enumerate(items):
            ids = item['input_ids']
            with torch.no_grad():
                logits = model(torch.tensor([ids])).logits[0]
            expected = [logits[i - 1].log_softmax(-1)[ids[i]].item() for i in range(len(ids)) if item[name][i]]
            assert n_tokens[row] == len(expected)
            assert logp_sum[row].item() == pytest.approx(sum(expected), rel=1e-5)


def test_prompt_tokens_are_excluded(model, tokenizer, items):
    (_, n_tokens), _ = logps(model, collate(items, tokenizer.pad_token_id))
    for row, (item, solution) in enumerate(zip(items, (CHOSEN, REJECTED))):
        response_ids = [i for i, on in zip(item['input_ids'], item['resp_mask']) if on]
        assert tokenizer.decode(response_ids) == response_text(tokenizer, solution)
        assert n_tokens[row] == len(response_ids)


def test_extra_padding_does_not_change_logps(model, tokenizer, items):
    batch = collate(items, tokenizer.pad_token_id)
    fill = {'input_ids': tokenizer.pad_token_id}
    padded = {name: torch.nn.functional.pad(x, (0, 40), value=fill.get(name, 0)) for name, x in batch.items()}
    for (logp_sum, n_tokens), (padded_sum, padded_n) in zip(logps(model, batch), logps(model, padded)):
        assert torch.equal(n_tokens, padded_n)
        # Per token, the unit of D: a float32 sum this large is itself only accurate to about 1e-5.
        assert ((logp_sum - padded_sum) / n_tokens).abs().max() < 1e-5


def test_chosen_and_rejected_share_prompt_tokens(tokenizer, items):
    prompts = [[i for i, on in zip(item['input_ids'], item['resp_mask']) if not on] for item in items]
    assert prompts[0] == prompts[1]
    assert tokenizer.decode(prompts[0]) == format_prompt(tokenizer, QUESTION)


@pytest.mark.parametrize('line', ['#### 7', '#### -12', '#### 1080'])
@pytest.mark.parametrize('body', ['So 3 + 4 = 7.', 'The total is 12', 'It costs $5 (#### is a mark)'])
def test_ans_mask_covers_exactly_the_answer_line(tokenizer, body, line):
    item = encode(tokenizer, 'Q', response_text(tokenizer, f'{body}\n{line}'), 512)
    assert tokenizer.decode([i for i, on in zip(item['input_ids'], item['ans_mask']) if on]) == line


def test_encode_returns_none_past_max_len(tokenizer, items):
    prompt, response = format_prompt(tokenizer, QUESTION), response_text(tokenizer, CHOSEN)
    length = len(items[0]['input_ids'])
    assert encode(tokenizer, prompt, response, length) == items[0]
    assert encode(tokenizer, prompt, response, length - 1) is None
