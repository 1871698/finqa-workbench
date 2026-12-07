import math
import re
from collections import Counter

def tokens(text):
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower().replace(",", ""))


def candidates(sample):
    texts = sample["pre_text"] + sample["post_text"]
    evidence = [(f"text_{i}", text) for i, text in enumerate(texts)]
    headers = sample["table"][0]
    for i, row in enumerate(sample["table"]):
        fields = [f"{headers[j]} {cell}" if i and j and j < len(headers) else cell
                  for j, cell in enumerate(row)]
        evidence.append((f"table_{i}", " ".join(fields)))
    return evidence


def percent_normalized_tokens(text):
    return ["percent" if token == "percentage" else token for token in tokens(text)]


def rank(question, evidence, *, tokenize=tokens):
    terms = [Counter(tokenize(text)) for _, text in evidence]
    lengths = [sum(row.values()) for row in terms]
    average = sum(lengths) / len(lengths) or 1
    frequencies = Counter(term for row in terms for term in row)
    query = set(tokenize(question))
    scores = []
    for i, row in enumerate(terms):
        normalization = 1.5 * (0.25 + 0.75 * lengths[i] / average)
        score = 0
        for term in sorted(query.intersection(row)):
            df = frequencies[term]
            idf = math.log1p((len(terms) - df + 0.5) / (df + 0.5))
            score += idf * row[term] * 2.5 / (row[term] + normalization)
        scores.append((i, score))
    return sorted(scores, key=lambda pair: -pair[1])
