# Bilingual grounded question answering

Can a small adapter improve **passage-grounded, exact-quote answers and abstention** in English and Traditional Chinese? This standalone research showcase extracts the training and evaluation mechanics from study 06, a paired Qwen3 pilot. It publishes aggregate findings and code, not datasets, rendered study prompts, predictions, or adapters. Related work: [hadao.dev/projects](https://hadao.dev/projects/).

```text
Passage + question → Qwen3 (frozen or adapted) → quote or [NO_ANSWER]
                                                     ↓
              article-level paired bootstrap ← strict normalized match
```

## Results: one-seed development screening

Strict normalized exact response, 24 examples per stratum; primary macro is the unweighted mean of English answerable, English unanswerable and Chinese answerable. Chinese swapped-passage rejection is a separate artificial control.

| Arm | Primary macro | EN answerable | EN unanswerable | zh-Hant answerable | zh-Hant swap rejection |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B frozen | 61.11% | 10/24 | 14/24 | 20/24 | 23/24 |
| Qwen3-8B adapted | 80.56% | 14/24 | 22/24 | 22/24 | 24/24 |
| Qwen3-0.6B frozen | 33.33% | 0/24 | 23/24 | 1/24 | 24/24 |
| Qwen3-0.6B adapted | 70.83% | 12/24 | 18/24 | 21/24 | 24/24 |

```text
Primary macro (each █ ≈ 5 percentage points)
8B frozen     ████████████         61.11%
8B adapted    ████████████████     80.56%
0.6B frozen   ███████              33.33%
0.6B adapted  ██████████████       70.83%
```

Paired article-cluster bootstrap (1,000 replicates, 37 language/article clusters): 8B adapted minus frozen **+19.44 pp** (95% interval +9.20 to +29.79); 0.6B **+37.50 pp** (+26.73 to +48.05); adapted 8B minus adapted 0.6B **+9.72 pp** (0.00 to +19.00). The larger model's premium was not established by the pilot decision rule. These are screening estimates, not test-set or deployment claims.

## Protocol and failure analysis

* The source study used SQuAD 2.0 English and DRCD Traditional Chinese development slices, with train/dev article and exact-passage overlap filtered before selection, a deterministic pilot article tier, and an article cap of three per selected stratum. The 96 ordinary examples were paired across all four arms; the held-out test set was not accessed.
* English negatives were native unanswerable questions. Chinese negatives swapped in a different article's passage, selecting for question-character-bigram overlap and excluding known gold strings. They are **not human-verified impossible questions**. The artificial stratum is excluded from primary macro.
* Both models saw the same 1,024 length-qualified examples, 256 per stratum, in 128 updates at effective batch 8. Seed 43, response-only cross entropy, 512-token limit, LoRA rank 16 / alpha 32, all linear layers, AdamW 1.2e-4, 12 warmup steps and cosine decay. The 8B model used NF4 4-bit quantization; 0.6B used bfloat16. Adapters were reloaded and checked in the source run.
* 8B training response CE fell from 0.582 to 0.109; 0.6B from 0.926 to 0.158 (first vs last 16 updates). This is fit evidence, not generalization evidence. The frozen 0.6B arm largely abstained on answerable questions (19/24 English and 20/24 Chinese), and even after tuning English answerable was only 12/24. Adapted 8B still missed 10/24 English answerable. Exact matching penalizes alternate valid spans.
* Numeric counterfactual evaluation was **not admitted**: 12 English pairs were selected but zero Chinese pairs were eligible, and the protocol required both language denominators. Edits can also create inconsistencies; they do not demonstrate memorization. One seed, small clustered slice, differing negative constructions, and no fresh test evaluation limit conclusions. Provisioning failures preceded the completed fit; they are not scientific failures or extra independent trials.

## Contents and offline usage

`grounding.py` contains genuine source extracts for prompts, response masking, selection and counterfactual construction. `pilot_core.py` contains the source fit, LoRA configuration, scoring and paired bootstrap logic. `run_local.py` is a standalone local-data interface; `quotes.py` retains the original lightweight API. Training here saves an adapter but does **not** perform the original dataset admission, private model comparison, reload verification, or full protocol orchestration. Supplying new data produces a new experiment, not a reproduction of the reported scores.

Run fast standard-library tests without network or model packages:

```sh
python3 -m unittest discover -v
```

Try three invented examples. The Chinese prediction adds quotation marks and fails strict matching, giving a macro score of two thirds. Replace the example file with your own local JSONL for a full evaluation.

```sh
python3 run_local.py eval example.jsonl
```

Each line is an object with `key`, `article`, `passage`, `question`, `answers` (list of acceptable strings, empty for unanswerable), `stratum` (`en_pos`, `en_neg`, `zh_pos`, or `zh_neg`) and `prediction`. Input must contain all three primary strata; optional `zh_neg` is reported separately. Normalization is Unicode NFC plus whitespace collapse; strict output must equal an accepted answer or `[NO_ANSWER]`. Diagnostic dequoting is not the primary metric. Keep sensitive inputs and outputs outside this directory.

To fit an adapter, install compatible PyTorch, Transformers, PEFT, bitsandbytes and safetensors separately, and have the pinned Qwen model/tokenizer revisions available locally. A compatible CUDA bfloat16 GPU is required; 8B also needs working 4-bit bitsandbytes. The command uses local model files only and does not download them:

```sh
python3 run_local.py train /path/to/train.jsonl --size 06b --output /path/to/new-adapter
```

Training lines use the same schema without `prediction`: exactly 1,024 rows ordered in repeating `en_pos`, `en_neg`, `zh_pos`, `zh_neg` groups, with 256 per stratum. Prepare and validate your own data and splits; no corpus is bundled. The output directory must not exist. For the 8B arm use `--size 8b`. This interface does not enforce source-study dataset identity or deduplication. The extracted `compare` function accepts paired per-stratum mappings of article IDs to lists of correctness indicators; it resamples article clusters separately by language and requires matching article supports and within-article counts.
