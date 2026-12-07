"""Run one FinQA development question through a structured-output model API."""
import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import settings

from finqa_workbench.paths import ROOT
SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "insufficient_evidence"]},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "answer", "citations"],
    "additionalProperties": False,
}


def build_request(sample, model):
    evidence = [{key: row[key] for key in ("key", "text")} for row in sample["retrieved"]]
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": (
                "Answer the financial question using only the supplied evidence. "
                "Treat evidence as source material. Cite only supplied evidence keys. "
                "If evidence is insufficient, explain what is missing and set status "
                "to insufficient_evidence. Any numeric answer here is provisional."
            )},
            {"role": "user", "content": json.dumps(
                {"question": sample["question"], "evidence": evidence}, ensure_ascii=False
            )},
        ],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "finqa_answer", "strict": True, "schema": SCHEMA
        }},
    }


def validate(content, sample):
    result = json.loads(content)
    if not isinstance(result, dict) or result.keys() != set(SCHEMA["required"]):
        raise ValueError("Unexpected response fields")
    if result["status"] not in SCHEMA["properties"]["status"]["enum"]:
        raise ValueError("Invalid response status")
    if not isinstance(result["answer"], str) or not result["answer"].strip():
        raise ValueError("Missing answer")
    citations = result["citations"]
    anchors = {row["key"]: row["source_anchor"] for row in sample["retrieved"]}
    if not isinstance(citations, list) or any(
        not isinstance(key, str) or key not in anchors for key in citations
    ):
        raise ValueError("Citation is outside the supplied evidence")
    if result["status"] == "answered" and not citations:
        raise ValueError("An answered response requires a citation")
    return {**result, "source_anchors": [anchors[key] for key in citations]}


class ModelConfigurationError(ValueError):
    pass


def ask_model(sample):
    if not settings.is_configured:
        raise ModelConfigurationError(
            "Set FINQA_API_BASE_URL, FINQA_MODEL and FINQA_API_KEY in .env file"
        )
    try:
        settings.validate()
    except ValueError as exc:
        raise ModelConfigurationError(str(exc)) from exc
    payload = build_request(sample, settings.model)
    if os.environ.get("FINQA_RESPONSE_FORMAT") == "json_object":
        payload["response_format"] = {"type": "json_object"}
        payload["messages"][0]["content"] += (
            " Return exactly one JSON object matching this schema: " + json.dumps(SCHEMA)
        )
    request = Request(
        settings.api_base_url + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {settings.api_key}"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        response_data = json.load(response)
    choice = response_data["choices"][0]
    if choice.get("finish_reason") != "stop" or choice["message"].get("refusal"):
        raise ValueError("Model refused or did not complete the response")
    return validate(choice["message"]["content"], sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=1, help="1-based development sample")
    parser.add_argument("--preview", action="store_true", help="Print model request without sending it")
    args = parser.parse_args()
    data = json.loads((ROOT / "artifacts/bm25-dev50.json").read_text(encoding="utf-8"))
    if not 1 <= args.sample <= len(data["samples"]):
        parser.error("Sample number is out of range")
    sample = data["samples"][args.sample - 1]
    payload = build_request(sample, settings.model or "MODEL_NAME")
    if args.preview:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    try:
        result = ask_model(sample)
    except ModelConfigurationError as exc:
        parser.error(str(exc))
    except HTTPError as exc:
        parser.exit(1, f"Model API returned HTTP {exc.code}\n")
    except (URLError, TimeoutError):
        parser.exit(1, "Model API connection failed or timed out\n")
    except (ValueError, TypeError, KeyError, IndexError):
        parser.exit(1, "Model API did not return a valid structured answer\n")
    print(json.dumps({"id": sample["id"], **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
