"""Train on local JSONL or evaluate local predictions; never downloads data."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import statistics

from grounding import Example, STRATA, train_item
from pilot_core import MODELS, UPDATES, configure, fit, record

PRIMARY = ("en_pos", "en_neg", "zh_pos")


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def example(row):
    return Example(
        str(row["key"]),
        str(row["article"]),
        row["passage"],
        row["question"],
        tuple(row["answers"]),
        (),
        row["stratum"],
    )


def evaluate(path):
    groups = {s: [] for s in STRATA}
    for row in rows(path):
        ex = example(row)
        groups[ex.stratum].append(record(ex, row["prediction"]))
    if any(not groups[s] for s in PRIMARY):
        raise ValueError("all three primary strata must be present")
    result = {
        s: {"n": len(v), "correct": sum(x["correct"] for x in v)} for s, v in groups.items() if v
    }
    result["macro_exact"] = statistics.mean(result[s]["correct"] / result[s]["n"] for s in PRIMARY)
    return result


def train(path, size, output):
    if output.exists():
        raise FileExistsError(output)
    import torch
    from transformers import AutoTokenizer

    spec, rev = MODELS[size]
    tok = AutoTokenizer.from_pretrained(spec, revision=rev, local_files_only=True)
    # Supply a preselected, interleaved and matched stream: 256 per stratum.
    data = []
    for row in rows(path):
        ex = example(row)
        item = train_item(ex, tok, 512)
        if item is None:
            raise ValueError("example exceeds pilot length limits")
        data.append((ex, item))
    if len(data) != UPDATES * 8 or Counter(x.stratum for x, _ in data) != {s: 256 for s in STRATA}:
        raise ValueError("expected exactly 1,024 examples, 256 per stratum")
    if any([x.stratum for x, _ in data[i : i + 4]] != list(STRATA) for i in range(0, len(data), 4)):
        raise ValueError("expected repeated en_pos, en_neg, zh_pos, zh_neg order")
    random.seed(43)
    torch.manual_seed(43)
    model, count = configure(size)
    metrics = fit(model, tok, data, size)
    output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output, safe_serialization=True)
    tok.save_pretrained(output)
    print(json.dumps({"trainable_parameters": count, **metrics}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("eval", help="score JSONL with prediction field")
    ev.add_argument("input", type=Path)
    tr = sub.add_parser("train", help="fit an adapter on a preselected JSONL stream")
    tr.add_argument("input", type=Path)
    tr.add_argument("--size", choices=MODELS, required=True)
    tr.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "eval":
        print(json.dumps(evaluate(args.input), indent=2))
    else:
        train(args.input, args.size, args.output)


if __name__ == "__main__":
    main()
