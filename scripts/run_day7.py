"""Run the Day 7 HTTP evaluation against the local FinQA API."""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000"


def run_sample(sample, top_k):
    request = Request(
        f"{BASE_URL}/qa",
        data=json.dumps({"sample": sample, "top_k": top_k}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    row = dict(sample=sample, top_k=top_k, http_status=None, response=None, error=None)
    start = perf_counter()
    try:
        with urlopen(request, timeout=180) as response:
            row["http_status"] = response.status
            row["response"] = json.load(response)
    except HTTPError as exc:
        row["http_status"] = exc.code
        row["error"] = exc.read().decode("utf-8", errors="replace")
    except (URLError, TimeoutError, ValueError) as exc:
        row["error"] = str(exc)
    row["elapsed_ms"] = round((perf_counter() - start) * 1000)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, choices=(5, 10), default=5)
    args = parser.parse_args()
    try:
        entered = input("Enter 10 sample IDs separated by spaces or commas: ").strip()
        samples = [int(value) for value in re.split(r"[\s,]+", entered)]
    except ValueError:
        raise SystemExit("Sample IDs must be integers.")
    if len(samples) != 10 or len(set(samples)) != 10 or not all(1 <= sample <= 50 for sample in samples):
        raise SystemExit("Provide 10 distinct sample IDs between 1 and 50.")

    try:
        with urlopen(f"{BASE_URL}/health", timeout=10) as response:
            health = json.load(response)
    except (URLError, TimeoutError, ValueError) as exc:
        raise SystemExit(f"Health check failed: {exc}")
    if not health.get("model_configured"):
        raise SystemExit("Model API is not configured.")

    results = []
    output = Path(__file__).resolve().parents[1] / "artifacts" / f"day7-http-top{args.top_k}-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    for sample in samples:
        row = run_sample(sample, args.top_k)
        results.append(row)
        output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Sample {sample}: HTTP {row['http_status']}, {row['elapsed_ms']} ms", flush=True)
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
