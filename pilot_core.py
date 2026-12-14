"""Study 06 training and paired comparison extracts; local inputs only."""

import json
from collections import Counter, defaultdict
import math
import random
import statistics
import time
from grounding import ABSTAIN, match, normalize

MODELS = {
    "8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "06b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
}
UPDATES = 128
MICRO = 4
BATCH = 8


def collate(samples, tok, device):
    import torch

    mx = max(len(ids) for ids, _ in samples)
    mx = ((mx + 7) // 8) * 8

    def tensor(rows):
        return torch.tensor(rows, dtype=torch.long, device=device)

    return {
        "input_ids": tensor([ids + [tok.pad_token_id] * (mx - len(ids)) for ids, _ in samples]),
        "labels": tensor([labels + [-100] * (mx - len(labels)) for _, labels in samples]),
        "attention_mask": tensor([[1] * len(ids) + [0] * (mx - len(ids)) for ids, _ in samples]),
    }


def configure(size):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    spec, rev = MODELS[size]
    print(f"Loading pinned {size} at {rev}", flush=True)
    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if size == "8b"
        else None
    )
    m = AutoModelForCausalLM.from_pretrained(
        spec,
        revision=rev,
        local_files_only=True,
        device_map={"": "cuda:0"},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        **({"quantization_config": quant} if size == "8b" else {}),
    )
    if size == "8b":
        m = prepare_model_for_kbit_training(
            m,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.config.use_cache = False
    m = get_peft_model(
        m,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0,
            bias="none",
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    if not trainable or not all("lora_" in n for n, p in m.named_parameters() if p.requires_grad):
        raise ValueError("unfrozen parameter outside the adapter")
    return m, trainable


def fit(m, tok, ordered, size):
    import torch
    from transformers import get_cosine_schedule_with_warmup

    m.train()
    p = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(p, lr=1.2e-4, weight_decay=0.01, fused=True)
    sched = get_cosine_schedule_with_warmup(opt, 12, UPDATES)
    losses = []
    counts = Counter()
    input_tokens = answer_tokens = 0
    start = time.monotonic()
    for i in range(UPDATES):
        chunk = ordered[i * BATCH : (i + 1) * BATCH]
        if len(chunk) != BATCH:
            raise ValueError("unmatched stream length")
        total = sum(sum(a != -100 for a in lab) for _, (_, lab) in chunk)
        if total < BATCH * 2:
            raise ValueError("missing supervised response tokens")
        opt.zero_grad(set_to_none=True)
        v = 0.0
        for j in range(0, BATCH, MICRO):
            micro = chunk[j : j + MICRO]
            weight = sum(sum(x != -100 for x in lab) for _, (_, lab) in micro) / total
            t = collate([pair for _, pair in micro], tok, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(**t, use_cache=False).loss * weight
            if not torch.isfinite(loss).item():
                raise ValueError("nonfinite training loss")
            loss.backward()
            v += loss.detach().item()
            for ex, (ids, _) in micro:
                counts[ex.stratum] += 1
                input_tokens += len(ids)
        grad = torch.nn.utils.clip_grad_norm_(p, 1.0, error_if_nonfinite=True).item()
        if i == 0 and not grad > 0:
            raise ValueError("zero initial gradient")
        opt.step()
        sched.step()
        answer_tokens += total
        losses.append(v)
        if i == 0 or (i + 1) % 4 == 0:
            print(
                json.dumps(
                    {
                        "event": "metric",
                        "name": "Response-only token cross entropy",
                        "series": size,
                        "step": i + 1,
                        "value": v,
                    }
                ),
                flush=True,
            )
    elapsed = time.monotonic() - start
    return {
        "updates": len(losses),
        "exposures": dict(counts),
        "input_tokens": input_tokens,
        "target_tokens": answer_tokens,
        "wall_seconds": elapsed,
        "input_tokens_per_second": input_tokens / elapsed,
        "mean_first16_loss": statistics.mean(losses[:16]),
        "mean_last16_loss": statistics.mean(losses[-16:]),
        "last_grad_norm": grad,
    }


def record(ex, out):
    text = normalize(out)
    abstain = text == ABSTAIN
    dequoted = (
        text[1:-1]
        if len(text) >= 2
        and (text[0], text[-1]) in {('"', '"'), ("'", "'"), ("「", "」"), ("“", "”")}
        else text
    )
    return {
        "correct": int(match(ex, text)),
        "dequoted_correct": int(match(ex, dequoted)),
        "abstain": int(abstain),
        "supported_string": int(bool(text) and not abstain and text in normalize(ex.passage)),
        "false_answer": int(not abstain and not ex.answers),
    }


def compare(a, b, keys):
    by_group = defaultdict(dict)
    for k in keys:
        if set(a[k]) != set(b[k]):
            raise ValueError("unpaired document support")
        l = k.split("_")[0]
        for article, original in a[k].items():
            edited = b[k][article]
            if len(edited) != len(original):
                raise ValueError("unpaired cluster counts")
            by_group[l, article][k] = (sum(edited) - sum(original), len(original))
    pools = [[v for key, v in sorted(by_group.items()) if key[0] == l] for l in ("en", "zh")]
    rng = random.Random(76240)
    draws = []
    for _ in range(1000):
        sums = Counter()
        nums = Counter()
        for pool in pools:
            for row in rng.choices(pool, k=len(pool)):
                sums.update({k: v[0] for k, v in row.items()})
                nums.update({k: v[1] for k, v in row.items()})
        if all(nums[k] for k in keys):
            draws.append(statistics.mean(sums[k] / nums[k] for k in keys))
    draws.sort()
    return {
        "low": draws[math.floor(0.025 * len(draws))],
        "high": draws[math.ceil(0.975 * len(draws)) - 1],
        "replicates": len(draws),
        "n_distinct_articles": len(by_group),
    }
