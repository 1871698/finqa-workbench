"""Compare a total-answer instruction with the current prompt on sum questions."""
import argparse
import json
import re
from datetime import datetime
from time import perf_counter
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from finqa_workbench import model_client
from finqa_workbench.paths import ROOT
from finqa_workbench.retrieval import candidates, rank

REPLAY_ID = "AWK/2018/page_146.pdf-1"
INSTRUCTION = (
    " When the question asks for a combined total across periods or categories, "
    "give the combined value explicitly. Include a breakdown if useful."
)


def total_request(sample, model):
    payload = original_request(sample, model)
    content = payload["messages"][0]["content"]
    payload["messages"][0]["content"] = content.removesuffix(INSTRUCTION) + INSTRUCTION
    return payload


def baseline_request(sample, model):
    payload = original_request(sample, model)
    content = payload["messages"][0]["content"]
    payload["messages"][0]["content"] = content.removesuffix(INSTRUCTION)
    return payload


original_request = model_client.build_request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed", action="store_true")
    args = parser.parse_args()
    model_client.settings.validate()
    eligible = json.loads((ROOT / "artifacts/test-retrieval-comparison.json").read_text(encoding="utf-8"))
    complete = {row["id"] for row in eligible["samples"] if row["hits"]["bm25_top10"] == row["gold"]}
    records = json.loads((ROOT / "data/raw/finqa/dataset/test.json").read_text(encoding="utf-8"))
    selected = [row for row in records if row["id"] == REPLAY_ID]
    selected.extend(
        row for row in records
        if row["id"] != REPLAY_ID and row["id"] in complete
        and re.search(r"\b(total|combined|sum)\b", row["qa"]["question"], re.I)
        and re.fullmatch(r"add\([^)]*\)(?:,\s*add\([^)]*\))*", row["qa"]["program"])
    )
    if args.mixed:
        previous = {row["id"] for row in selected[:5]}
        for path in (ROOT / "artifacts").glob("test-qa-paired-*.json"):
            previous.update(json.loads(path.read_text(encoding="utf-8"))["selected"])
        rules = {
            "sum": r"add\([^)]*\)(?:,\s*add\([^)]*\))*",
            "ratio": r"divide\([^)]*\)",
            "difference": r"subtract\([^)]*\)",
            "lookup": r"(?:table_max|table_min)\([^)]*\)",
        }
        groups = {group: [] for group in rules}
        for row in records:
            if row["id"] in previous or row["id"] not in complete:
                continue
            qa = row["qa"]
            for group, pattern in rules.items():
                if len(groups[group]) == 2 or not re.fullmatch(pattern, qa["program"]):
                    continue
                if group == "sum" and not re.search(r"\b(total|combined|sum)\b", qa["question"], re.I):
                    continue
                groups[group].append({**row, "group": group})
        assert all(len(group) == 2 for group in groups.values())
        selected = [row for group in groups.values() for row in group]
    else:
        selected = selected[:5]
        assert len(selected) == 5
    mode = "mixed" if args.mixed else "sum"
    output = ROOT / "artifacts" / f"test-qa-{mode}-{datetime.now():%Y%m%d-%H%M%S}.json"
    results = {"instruction": INSTRUCTION.strip(), "samples": []}
    for number, row in enumerate(selected, 1):
        qa = row["qa"]
        source = candidates(row)
        evidence = [
            {"key": source[i][0], "text": source[i][1], "source_anchor": f"sum{number}-{source[i][0]}"}
            for i, _ in rank(qa["question"], source)[:10]
        ]
        result = {"id": row["id"], "question": qa["question"], "reference": qa["answer"],
                  "execution_answer": qa["exe_ans"], "group": row.get("group", "sum"),
                  "evidence": evidence, "runs": {}}
        results["samples"].append(result)
        sample = {"question": qa["question"], "retrieved": evidence}
        variants = [("baseline", baseline_request), ("explicit_total", total_request)]
        if number % 2 == 0:
            variants.reverse()
        for name, builder in variants:
            start = perf_counter()
            run = {}
            with patch.object(model_client, "build_request", builder):
                try:
                    run["response"] = model_client.ask_model(sample)
                except HTTPError as exc:
                    run["error"] = f"HTTP {exc.code}"
                except (URLError, TimeoutError, ValueError, KeyError, TypeError, IndexError) as exc:
                    run["error"] = type(exc).__name__
            run["elapsed_ms"] = round((perf_counter() - start) * 1000)
            result["runs"][name] = run
            output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(number, name, run.get("response", {}).get("status", run.get("error")), flush=True)
    print(output)


if __name__ == "__main__":
    main()
