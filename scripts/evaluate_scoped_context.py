"""Evaluate the frozen context-expansion rule on disjoint FinQA test records."""
import json
import re
from pathlib import Path
from statistics import mean

from finqa_workbench.retrieval import candidates, rank

DATASET = Path("data/raw/finqa/dataset")
INTRO = re.compile(r"\b(as follows|following table|table below)\b", re.I)
YEAR = re.compile(r"\s*(\d{4})\s*")
TEMPORAL = re.compile(r"\b(?:next|within|following)\b[^.?!]{0,30}\b(?:months?|years?|quarters?)\b", re.I)
TOTAL = re.compile(r"\b(?:sum|total|combined|aggregate)\b")
COUNTS = {name: n for n, name in enumerate(("two", "three", "four", "five", "six"), 2)}


def read(split):
    return json.loads((DATASET / f"{split}.json").read_text(encoding="utf-8"))


def requested_years(question):
    years = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", question)]
    forward = re.search(r"\bnext\s+(two|three|four|five|six|[2-6])\s+years\b", question)
    if forward and len(years) == 1 and "as of" in question:
        token = forward.group(1)
        count = COUNTS[token] if token in COUNTS else int(token)
        return set(range(years[0] + 1, years[0] + count + 1))
    if len(years) == 2 and re.search(
        r"\b(?:from|between)\s+(?:19|20)\d{2}\s+(?:to|through|and)\s+(?:19|20)\d{2}\b", question
    ):
        return set(range(min(years), max(years) + 1))
    return set(years)


def annual_rows(record, question, top):
    if not TOTAL.search(question) or YEAR.fullmatch(record["table_ori"][0][0]):
        return []
    body = record["table"][1:]
    if not 2 <= len(body) <= 6:
        return []
    years = [YEAR.fullmatch(line[0]) if len(line) == 2 else None for line in body]
    if not all(years):
        return []
    values = [int(year.group(1)) for year in years]
    if len(set(values)) != len(values) or any(abs(b - a) != 1 for a, b in zip(values, values[1:])):
        return []
    requested = requested_years(question)
    return [
        f"table_{index}" for index, year in enumerate(values, 1)
        if year in requested and f"table_{index}" not in top
    ]


def expansion(record, question, top):
    before = record["pre_text"]
    if not before or f"text_{len(before) - 1}" not in top[:3] or not INTRO.search(before[-1]):
        return []
    table = annual_rows(record, question.casefold(), top)
    if table:
        return table
    after = f"text_{len(before)}"
    if record["post_text"] and TEMPORAL.search(question) and after not in top:
        return [after]
    return []


def evaluate(records):
    rows = []
    for record in records:
        question = record["qa"]["question"]
        source = candidates(record)
        top = [source[i][0] for i, _ in rank(question, source)[:10]]
        added = expansion(record, question, top)
        gold = set(record["qa"].get("gold_inds", ()))
        by_key = dict(source)
        assert gold <= by_key.keys()
        rows.append(dict(id=record["id"], question=question, gold=sorted(gold), top10=top,
                         added={key: by_key[key] for key in added},
                         hits_before=len(gold.intersection(top)), hits_after=len(gold.intersection(top + added))))
    return rows


def main():
    public = read("dev") + read("test")
    seen_ids = {row["id"] for row in public}
    seen_questions = {row["qa"]["question"].strip().casefold() for row in public}
    held_out = read("private_test")
    overlap = {row["id"] for row in held_out
               if row["id"] in seen_ids or row["qa"]["question"].strip().casefold() in seen_questions}
    private = evaluate(row for row in held_out if row["id"] not in overlap)
    for row in private:
        for key in ("gold", "hits_before", "hits_after"):
            del row[key]
    tuned = json.loads(Path("artifacts/bm25-dev50.json").read_text(encoding="utf-8"))["samples"]
    excluded_ids = {row["id"] for row in tuned} | {row["id"] for row in read("test")}
    excluded_questions = {row["question"].strip().casefold() for row in tuned}
    excluded_questions.update(row["qa"]["question"].strip().casefold() for row in read("test"))
    rows = evaluate(row for row in read("dev") if row["id"] not in excluded_ids
                    and row["qa"]["question"].strip().casefold() not in excluded_questions)
    assert all(row["gold"] for row in rows)
    metrics = dict(sample_count=len(rows), changed=sum(bool(row["added"]) for row in rows),
                   added_count=sum(len(row["added"]) for row in rows),
                   improved=sum(row["hits_after"] > row["hits_before"] for row in rows))
    for phase in ("before", "after"):
        recalls = [row[f"hits_{phase}"] / len(row["gold"]) for row in rows]
        metrics[phase] = dict(mean_recall=mean(recalls), all_hit=sum(value == 1 for value in recalls))
    output = Path("artifacts/private-test-scoped-context.json")
    private_summary = dict(source_count=len(held_out), excluded=sorted(overlap), sample_count=len(private),
                           changed=sum(bool(row["added"]) for row in private), samples=private)
    page_disjoint = {}
    for label, group, reference in (
        ("private_unlabelled", private, public),
        ("unused_development", rows, read("test") + tuned),
    ):
        pages = {row["id"].rsplit("-", 1)[0] for row in reference}
        disjoint = [row for row in group if row["id"].rsplit("-", 1)[0] not in pages]
        summary = dict(count=len(disjoint), triggered=[row["id"] for row in disjoint if row["added"]])
        if label == "unused_development" and disjoint:
            for phase in ("before", "after"):
                recalls = [row[f"hits_{phase}"] / len(row["gold"]) for row in disjoint]
                summary[phase] = dict(mean_recall=mean(recalls), all_hit=sum(value == 1 for value in recalls))
        page_disjoint[label] = summary
    output.write_text(json.dumps(dict(private_unlabelled=private_summary, unused_development=dict(
        metrics=metrics, samples=rows), page_disjoint=page_disjoint), indent=2), encoding="utf-8")
    print(len(held_out), len(overlap), len(private), private_summary["changed"], metrics)
    for group in (rows, private):
        for row in group:
            if row["added"]:
                print(row["id"], row["question"], row["added"], row.get("hits_before"), row.get("hits_after"))


if __name__ == "__main__":
    main()
