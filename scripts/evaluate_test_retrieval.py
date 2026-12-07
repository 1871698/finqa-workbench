"""Compare BM25 configurations on public test questions disjoint from development."""
import json
from statistics import mean

from finqa_workbench.paths import ROOT
from finqa_workbench.retrieval import candidates, percent_normalized_tokens, rank


def read_split(name):
    path = ROOT / "data/raw/finqa/dataset" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    dev = read_split("dev")
    test = read_split("test")
    dev_ids = {row["id"] for row in dev}
    dev_questions = {row["qa"]["question"].strip().casefold() for row in dev}
    samples = []
    overlap = []
    for row in test:
        question = row["qa"]["question"]
        if row["id"] in dev_ids or question.strip().casefold() in dev_questions:
            overlap.append(row["id"])
            continue

        source = candidates(row)
        gold = set(row["qa"]["gold_inds"])
        if not gold or not gold <= {key for key, _ in source}:
            raise ValueError(f"Invalid reference evidence for {row['id']}")
        original = [source[i][0] for i, _ in rank(question, source)[:10]]
        normalized = [
            source[i][0]
            for i, _ in rank(question, source, tokenize=percent_normalized_tokens)[:10]
        ]
        configurations = {
            "bm25_top5": original[:5],
            "bm25_top10": original,
            "normalized_top10": normalized,
        }
        samples.append({
            "id": row["id"],
            "gold": sorted(gold),
            "hits": {name: sorted(gold.intersection(keys)) for name, keys in configurations.items()},
        })

    metrics = {}
    for name in ("bm25_top5", "bm25_top10", "normalized_top10"):
        scores = [len(row["hits"][name]) / len(row["gold"]) for row in samples]
        metrics[name] = {
            "mean_recall": mean(scores),
            "any_hit": sum(score > 0 for score in scores),
            "all_hit": sum(score == 1 for score in scores),
        }
    changes = dict(gained_full=0, lost_full=0, improved_recall=0, reduced_recall=0)
    for row in samples:
        before = len(row["hits"]["bm25_top10"])
        after = len(row["hits"]["normalized_top10"])
        total = len(row["gold"])
        changes["gained_full"] += before < after == total
        changes["lost_full"] += after < before == total
        changes["improved_recall"] += after > before
        changes["reduced_recall"] += after < before

    payload = {
        "split": "test", "source_count": len(test), "excluded_dev_overlap": overlap,
        "sample_count": len(samples), "metrics": metrics, "changes": changes, "samples": samples,
    }
    output = ROOT / "artifacts/test-retrieval-comparison.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
