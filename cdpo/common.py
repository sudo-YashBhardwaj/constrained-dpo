"""Shared helpers: JSON lines, device, tokenizer and model loading, encoding, batching and log-probabilities."""
import contextlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(row) + '\n' for row in rows))


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def autocast(device):
    """bfloat16 autocast on cuda, nothing elsewhere."""
    if device.type == 'cuda':
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def empty_cache(device):
    """On mps, empty the allocator's cache; return the memory in GB before that (on cuda, the peak so far).

    Every batch has a different length, so without this the mps cache fills with blocks of many sizes and swaps.
    """
    if device.type == 'cuda':
        return torch.cuda.max_memory_allocated() / 1e9
    if device.type == 'mps':
        mem_gb = torch.mps.driver_allocated_memory() / 1e9
        torch.mps.empty_cache()
        return mem_gb
    return 0.0


def load_tokenizer(name):
    return AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct' if name == 'tiny' else name)


def load_model(name_or_path, device):
    """Load a causal LM in float32; 'tiny' builds a small random Qwen2 for smoke runs and tests."""
    if name_or_path == 'tiny':
        config = Qwen2Config(vocab_size=len(load_tokenizer('tiny')), hidden_size=64, intermediate_size=128,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             tie_word_embeddings=True)
        torch.manual_seed(0)
        model = Qwen2ForCausalLM(config)
    else:
        model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=torch.float32)
    dropouts = {key: value for key, value in model.config.to_dict().items() if 'dropout' in key}
    assert not any(dropouts.values()), dropouts
    return model.to(device)


def format_prompt(tokenizer, question):
    """The chat-formatted prompt, as text, up to where the assistant's answer starts."""
    content = f'Solve the problem step by step. End with a line #### <answer>.\n\n{question}'
    return tokenizer.apply_chat_template([{'role': 'user', 'content': content}],
                                         tokenize=False, add_generation_prompt=True)


def response_text(tokenizer, solution):
    return solution + tokenizer.eos_token


def encode(tokenizer, prompt, response, max_len):
    """Return input_ids, resp_mask and ans_mask as lists, or None if longer than max_len (never truncated)."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    encoded = tokenizer(response, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = prompt_ids + encoded['input_ids']
    if len(input_ids) > max_len:
        return None
    # The answer line runs from the last '####' to the end of the text, without the end-of-turn token.
    line_start = response.rindex('####')
    line_end = len(response.removesuffix(tokenizer.eos_token))
    on_line = [int(line_start <= start and end <= line_end) for start, end in encoded['offset_mapping']]
    return {'input_ids': input_ids,
            'resp_mask': [0] * len(prompt_ids) + [1] * len(on_line),
            'ans_mask': [0] * len(prompt_ids) + on_line}


def encode_pairs(tokenizer, pairs, max_len):
    """Return (pair, chosen, rejected) for the pairs that fit in max_len, in order; print how many do not."""
    kept = []
    for pair in pairs:
        prompt = format_prompt(tokenizer, pair['question'])
        chosen, rejected = (encode(tokenizer, prompt, response_text(tokenizer, pair[name]), max_len)
                            for name in ('chosen', 'rejected'))
        if chosen is not None and rejected is not None:
            kept.append((pair, chosen, rejected))
    print(f'skipped {len(pairs) - len(kept)} of {len(pairs)} pairs longer than {max_len} tokens', flush=True)
    return kept


def collate(items, pad_id):
    """Right-pad encoded items into input_ids, attention_mask, resp_mask and ans_mask tensors."""
    width = max(len(item['input_ids']) for item in items)

    def pad(rows, value):
        return torch.tensor([row + [value] * (width - len(row)) for row in rows])

    return {'input_ids': pad([item['input_ids'] for item in items], pad_id),
            'attention_mask': pad([[1] * len(item['input_ids']) for item in items], 0),
            'resp_mask': pad([item['resp_mask'] for item in items], 0),
            'ans_mask': pad([item['ans_mask'] for item in items], 0)}


def sequence_logps(model, input_ids, attention_mask, masks):
    """Return one (logp_sum, n_tokens) per mask, each of shape (batch,)."""
    with autocast(input_ids.device):
        hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    # Position i predicts token i + 1. Full-precision logits, and only where some mask needs them:
    # bfloat16 logits would add rounding noise, and logits at every position would waste gigabytes.
    targets = input_ids[:, 1:]
    masks = [mask[:, 1:] for mask in masks]
    needed = torch.stack(masks).any(dim=0)
    logits = model.lm_head(hidden[:, :-1][needed].float())
    token_logps = torch.zeros(targets.shape, device=targets.device)
    token_logps[needed] = logits.log_softmax(-1).gather(-1, targets[needed].unsqueeze(-1)).squeeze(-1)
    return [((token_logps * mask).sum(1), mask.sum(1)) for mask in masks]


def pair_logps(model, tokenizer, chosen, rejected):
    """Return pc, pr, nc, nr and pc_ans (names as in CLAUDE.md) for a batch of encoded pairs."""
    batch = {name: x.to(model.device) for name, x in collate(chosen + rejected, tokenizer.pad_token_id).items()}
    (logp, n), (ans, _) = sequence_logps(model, batch['input_ids'], batch['attention_mask'],
                                         [batch['resp_mask'], batch['ans_mask']])
    return *logp.view(2, -1), *n.view(2, -1), ans[:len(chosen)]
