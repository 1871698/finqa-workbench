"""Run a paired model comparison on a fixed public FinQA test sample."""
import json
import random
from datetime import datetime
from time import perf_counter
from urllib.error import HTTPError, URLError

from finqa_workbench.model_client import ask_model, settings
from finqa_workbench.paths import ROOT
from finqa_workbench.retrieval import candidates, rank


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def main():
    settings.validate()
    eligible = read("artifacts/test-retrieval-comparison.json")["samples"]
    test = {row["id"]: row for row in read("data/raw/finqa/dataset/test.json")}
    seed = 42
    selected = random.Random(seed).sample(sorted(row["id"] for row in eligible), 10)
    output = ROOT / "artifacts" / f"test-qa-paired-{datetime.now():%Y%m%d-%H%M%S}.json"
    payload = {"split": "test", "seed": seed, "selected": selected, "samples": []}
    for number, sample_id in enumerate(selected, 1):
        record = test[sample_id]
        qa = record["qa"]
        source = candidates(record)
        ranked = rank(qa["question"], source)
        retrieved = [
            {"key": source[i][0], "text": source[i][1], "source_anchor": f"test{number}-{source[i][0]}"}
            for i, _ in ranked[:10]
        ]
        row = {"id": sample_id, "question": qa["question"], "reference": qa["answer"],
               "execution_answer": qa.get("exe_ans"), "gold_keys": sorted(qa["gold_inds"]), "runs": {}}
        payload["samples"].append(row)
        order = (5, 10) if number % 2 else (10, 5)
        for k in order:
            evidence = retrieved[:k]
            run = {"evidence": evidence}
            start = perf_counter()
            try:
                run["response"] = ask_model({"question": qa["question"], "retrieved": evidence})
            except HTTPError as exc:
                run["error"] = f"HTTP {exc.code}"
            except (URLError, TimeoutError, ValueError, KeyError, TypeError, IndexError) as exc:
                run["error"] = type(exc).__name__
            run["elapsed_ms"] = round((perf_counter() - start) * 1000)
            row["runs"][str(k)] = run
            output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            status = run.get("response", {}).get("status", run.get("error"))
            print(f"{number}/10 Top-{k}: {status}, {run['elapsed_ms']} ms", flush=True)
    print(output, flush=True)


if __name__ == "__main__":
    main()
