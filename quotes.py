import unicodedata

ABSTAIN = "[NO_ANSWER]"


def normalize(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def match(x, text):
    out = normalize(text)
    return out in {normalize(a) for a in x.answers} if x.answers else out == ABSTAIN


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
