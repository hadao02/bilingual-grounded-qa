"""Offline primitives extracted from the study 06 data pipeline."""

from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import random
import re
import unicodedata

STRATA = ("en_pos", "en_neg", "zh_pos", "zh_neg")
ABSTAIN = "[NO_ANSWER]"
SYSTEM = (
    "Answer using the passage, not outside knowledge. Output only a short exact contiguous quote from the passage "
    f"that answers the question. If the passage does not support an answer, output exactly {ABSTAIN}. Do not explain."
)


@dataclass(frozen=True)
class Example:
    key: str
    article: str
    passage: str
    question: str
    answers: tuple
    offsets: tuple
    stratum: str


def normalize(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def article_key(title):
    return normalize(title.replace("_", " ")).casefold()


def chinese_negatives(rows, seed):
    rng = random.Random(seed)
    passages = [
        (a, p, normalize(p)) for a, p in dict.fromkeys((x.article, x.passage) for x in rows)
    ]
    out = []
    for x in rows:
        # Harder than uniform swaps: choose among 12 alternatives by character-bigram overlap.
        question_tokens = set(zip(x.question, x.question[1:]))

        def overlap(p):
            return sum((a + b) in p for a, b in question_tokens)

        candidates = []
        gold = tuple(map(normalize, x.answers))
        for _ in range(12):
            article, p, p_norm = rng.choice(passages)
            if article != x.article and p != x.passage and not any(a in p_norm for a in gold):
                candidates.append(p)
        if candidates:
            out.append(
                replace(
                    x,
                    key=x.key + "~swap",
                    passage=max(candidates, key=overlap),
                    answers=(),
                    offsets=(),
                    stratum="zh_neg",
                )
            )
    return out


def counterfactual(x):
    # Restrict to single digit-only surface and one isolated occurrence; reject if queried explicitly or replacement exists.
    if len(x.answers) != 1:
        return None
    old = x.answers[0]
    if not re.fullmatch("[1-9][0-9]{1,5}", old) or old in x.question or x.passage.count(old) != 1:
        return None
    match = re.search(r"(?<![0-9.,])" + old + r"(?![0-9.,])", x.passage)
    if not match:
        return None
    n = int(old)
    for k in (3, -3, 5, -5):
        new = str(n + k)
        if (
            len(new) == len(old)
            and new not in x.passage
            and new not in x.question
            and (not 1800 <= n <= 2100 or 1800 <= n + k <= 2100)
        ):
            return replace(
                x,
                key=x.key + "~edit",
                passage=x.passage[: match.start()] + new + x.passage[match.end() :],
                answers=(new,),
                offsets=((new, match.start()),),
            )
    return None


def eligible_eval(x, tokenizer, limit):
    p = prompt_tokens(x, tokenizer)
    return len(p) <= limit and all(
        len(tokenizer.encode(a, add_special_tokens=False)) <= 16 for a in x.answers
    )


def prompt_tokens(x, tok):
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Passage:\n{x.passage}\n\nQuestion:\n{x.question}"},
    ]
    p = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
    )
    if not isinstance(p, list) or not p or type(p[0]) is not int:
        raise ValueError("chat template did not yield flat token IDs")
    return p


def train_item(x, tok, limit):
    src = prompt_tokens(x, tok)
    y = tok.encode(x.answers[0] if x.answers else ABSTAIN, add_special_tokens=False) + [
        tok.eos_token_id
    ]
    if len(src) + len(y) > limit or len(y) > 17:
        return None
    if tok.eos_token_id in src[-2:] or tok.eos_token_id in y[:-1]:
        raise ValueError("unexpected control token at target boundary")
    return src + y, [-100] * len(src) + y


def rank(rows, seed):
    return sorted(rows, key=lambda r: sha256(f"{seed}:{r.article}:{r.key}".encode()).digest())


def is_pilot_article(name):
    return int(sha256(("pilot:" + name).encode()).hexdigest()[:8], 16) % 100 < 63


def select(rows, seed, n, allowed, cap=3):
    chosen = []
    used = defaultdict(int)
    for x in rank(rows, seed):
        if used[x.article] < cap and allowed(x):
            used[x.article] += 1
            chosen.append(x)
            if len(chosen) == n:
                return chosen
    raise ValueError(f"need {n} eligible validation groups, found {len(chosen)}")


def manifest(rows):
    return sha256("\n".join(f"{x.article}:{x.key}:{x.stratum}" for x in rows).encode()).hexdigest()


def match(x, text):
    out = normalize(text)
    return out in {normalize(a) for a in x.answers} if x.answers else out == ABSTAIN
