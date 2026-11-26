import json
import random
from collections import Counter
from finqa_workbench.paths import ROOT
from finqa_workbench.retrieval import candidates, rank

TOP_K = 5

def main():
    records = json.loads((ROOT / "data/raw/finqa/dataset/dev.json").read_text(encoding="utf-8"))
    selected = sorted(random.Random(42).sample(records, 50), key=lambda row: row["id"])
    totals = Counter()
    results = []
    for number, sample in enumerate(selected, 1):
        qa = sample["qa"]
        gold = set(qa["gold_inds"])
        source = candidates(sample)
        keys = {key for key, _ in source}
        assert len(keys) == len(source) and gold and gold <= keys
        ranked = rank(qa["question"], source)
        hits = [(index, score, source[index][0]) for index, score in ranked]
        top = {key for _, _, key in hits[:TOP_K]}
        totals["recall_at_5"] += len(top & gold) / len(gold)
        totals["any_hit_at_5"] += bool(top & gold)
        totals["all_hit_at_5"] += gold <= top
        totals["mrr"] += next(1 / position for position, (_, _, key) in enumerate(hits, 1) if key in gold)
        results.append({
            "id": sample["id"], "question": qa["question"], "candidate_count": len(source),
            "gold_keys": sorted(gold), "missing_gold_at_5": sorted(gold - top),
            "retrieved": [
                {"key": key, "score": round(score, 6), "text": source[i][1],
                 "source_anchor": f"s{number}-{key}"}
                for i, score, key in hits[:TOP_K]
            ],
        })
    metrics = {name: round(value / len(results), 6) for name, value in totals.items()}
    payload = {"split": "dev", "seed": 42, "scope": "sample context", "k": TOP_K,
               "sample_count": len(results), "metrics": metrics, "samples": results}
    output = ROOT / "artifacts/bm25-dev50.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metrics)
    print("candidate range", min(x["candidate_count"] for x in results),
          max(x["candidate_count"] for x in results))


if __name__ == "__main__":
    main()
