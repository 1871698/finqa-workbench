"""Minimal HTTP entry point for the FinQA development prototype."""
import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from .config import settings
from .calculator import CELL, calculate, calculate_text_amounts
from .model_client import HAN, ModelConfigurationError, ask_calculation_plan, ask_model, translate_query
from .retrieval import candidates, rank
from typing import Literal

from finqa_workbench.paths import ROOT
app = FastAPI(title="FinQA 问答原型")


@app.get("/", include_in_schema=False)
def workbench():
    return FileResponse(Path(__file__).with_name("workbench.html"), media_type="text/html")


class Calculation(BaseModel):
    operation: Literal["add", "subtract", "multiply", "divide", "percent_change", "percent_of"]
    cells: tuple[str, str]
    unit_source: str | None = None


class AnswerOptions(BaseModel):
    calculation: Calculation | None = None
    top_k: Literal[5, 10] = 5
    plan_only: bool = False
    auto_calculate: bool = False
    fallback_to_answer: bool = False


class QuestionRequest(AnswerOptions):
    sample: int = Field(ge=1)


class FreeQuestionRequest(AnswerOptions):
    question: str = Field(examples=["By what percentage did total stock-based compensation expense increase from 2009 to 2010?"])

    @field_validator("question", check_fields=False)
    @classmethod
    def nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("字段不能为空")
        return value


class FragmentQuestionRequest(FreeQuestionRequest):
    fragment_id: str = Field(examples=["AON/2010/page_115.pdf-4"])
    _nonblank_fragment = field_validator("fragment_id")(FreeQuestionRequest.nonblank)


class SearchQuestionRequest(FreeQuestionRequest):
    company: str | None = None
    year: int | None = None


@lru_cache(maxsize=1)
def load_fragments():
    records = json.loads((ROOT / "data/raw/finqa/dataset/dev.json").read_text(encoding="utf8"))
    return {row["id"]: row for row in records}


@lru_cache(maxsize=1)
def load_samples():
    retrieved = json.loads((ROOT / "artifacts/bm25-dev50.json").read_text(encoding="utf8"))
    return retrieved["samples"], load_fragments()


def fragment_metadata(fragment_id):
    company, year, _ = fragment_id.split("/", 2)
    return {
        "fragment_id": fragment_id,
        "company": company,
        "year": int(year),
        "source": fragment_id.rsplit("-", 1)[0],
    }


@app.get("/fragments")
def list_fragments(
    company: str | None = None,
    year: int | None = None,
    fragment_id: str | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
):
    company = company.strip().casefold() if company else ""
    fragment_id = fragment_id.strip().casefold() if fragment_id else ""
    matches = []
    for key in sorted(load_fragments()):
        metadata = fragment_metadata(key)
        if company and metadata["company"].casefold() != company:
            continue
        if year is not None and metadata["year"] != year:
            continue
        if fragment_id and fragment_id not in key.casefold():
            continue
        matches.append(metadata)
    return {"total": len(matches), "offset": offset, "limit": limit, "items": matches[offset:offset + limit]}


@app.get("/fragments/preview")
def preview_fragment(fragment_id: str = Query(min_length=1)):
    record = load_fragments().get(fragment_id)
    if record is None:
        raise HTTPException(404, "财报片段不存在")
    text = (record["pre_text"] + record["post_text"])[:2]
    table = record["table"][:4]
    return {**fragment_metadata(fragment_id), "text": text, "table": table}


@app.get("/fragments/companies")
def list_companies():
    companies = {}
    for fragment_id in load_fragments():
        metadata = fragment_metadata(fragment_id)
        companies.setdefault(metadata["company"], set()).add(metadata["year"])
    return {"items": [{"company": company, "years": sorted(years, reverse=True)}
                      for company, years in sorted(companies.items())]}


def validate_options(request: AnswerOptions):
    if sum((request.plan_only, request.auto_calculate, request.calculation is not None)) > 1:
        raise HTTPException(422, "plan_only、auto_calculate 与 calculation 只能选用一种")
    if request.fallback_to_answer and not request.auto_calculate:
        raise HTTPException(422, "fallback_to_answer 只能与 auto_calculate 一起使用")


def retrieve(question, record, top_k, anchor_prefix, required_key=None):
    source = candidates(record)
    selected = [source[index] for index, _ in rank(question, source)[:top_k]]
    if required_key and all(key != required_key for key, _ in selected):
        selected[-1] = next(item for item in source if item[0] == required_key)
    return [
        {"key": key, "text": text, "source_anchor": f"{anchor_prefix}-{key}"}
        for key, text in selected
    ]


@app.post("/qa")
def answer(request: QuestionRequest):
    validate_options(request)
    samples, dev = load_samples()
    if request.sample > len(samples):
        raise HTTPException(404, "开发样本编号不存在")
    item = samples[request.sample - 1]
    record = dev[item["id"]]
    if request.top_k == 10:
        item = {**item, "retrieved": retrieve(item["question"], record, 10, f"s{request.sample}")}
    return answer_with_evidence(request, item, record)


@app.post("/qa/fragment")
def answer_fragment(request: FragmentQuestionRequest):
    validate_options(request)
    record = load_fragments().get(request.fragment_id)
    if record is None:
        raise HTTPException(404, "财报片段不存在")
    return answer_from_fragment(request, request.fragment_id, record, retrieval_query(request.question))


def retrieval_query(question):
    if HAN.search(question):
        try:
            return translate_query(question)
        except ModelConfigurationError as exc:
            raise HTTPException(503, "模型 API 未配置或配置无效") from exc
        except HTTPError as exc:
            raise HTTPException(503 if exc.code == 429 else 502, "中文查询翻译请求失败") from exc
        except TimeoutError as exc:
            raise HTTPException(504, "中文查询翻译超时") from exc
        except URLError as exc:
            status = 504 if isinstance(exc.reason, TimeoutError) else 502
            raise HTTPException(status, "中文查询翻译服务连接失败") from exc
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            raise HTTPException(502, "模型未返回有效英文查询") from exc
    return question


def answer_from_fragment(request, fragment_id, record, query, required_key=None):
    item = {"id": fragment_id, "question": request.question,
            "retrieved": retrieve(query, record, request.top_k, fragment_id, required_key),
            "retrieval_query": query}
    if HAN.search(request.question):
        item["language"] = "zh"
    result = answer_with_evidence(request, item, record)
    if "language" in item:
        result["retrieval_query"] = query
    return result


@app.post("/qa/search")
def answer_search(request: SearchQuestionRequest):
    validate_options(request)
    if request.calculation is not None:
        raise HTTPException(422, "手动单元格计算需要指定片段")
    company = (request.company or "").strip().casefold()
    records = load_fragments()
    evidence = []
    evidence_metadata = []
    for fragment_id, record in sorted(records.items()):
        metadata = fragment_metadata(fragment_id)
        if company and metadata["company"].casefold() != company:
            continue
        if request.year is not None and metadata["year"] != request.year:
            continue
        for key, text in candidates(record):
            evidence.append((fragment_id, text))
            evidence_metadata.append((key, metric_label(record, key, text)))
    if not evidence:
        raise HTTPException(404, "筛选范围内没有财报片段")

    query = retrieval_query(request.question)
    requires_net_revenue = NET_REVENUE.search(request.question) or NET_REVENUE.search(query)
    ranked = rank(query, evidence)
    selected = next((index for index, score in ranked
                     if score > 0 and (not requires_net_revenue or NET_REVENUE.search(evidence_metadata[index][1]))), None)
    if selected is None:
        message = "没有找到和问题匹配的财报证据。" if HAN.search(request.question) else "No matching financial evidence was found."
        return {"id": None, "question": request.question, "evidence": [], "status": "insufficient_evidence",
                "answer": message, "citations": [], "source_anchors": [], "retrieval_query": query}
    fragment_id = evidence[selected][0]
    required_key = evidence_metadata[selected][0] if requires_net_revenue else None
    result = answer_from_fragment(request, fragment_id, records[fragment_id], query, required_key)
    return {**result, "fragment": fragment_metadata(fragment_id)}


NET_REVENUE = re.compile(r"\bnet[\s-]+revenues?\b|净营收|净营业收入|净收入", re.I)


def net_revenue_evidence(record, evidence):
    return {item["key"] for item in evidence
            if NET_REVENUE.search(metric_label(record, item["key"], item["text"]))}


def metric_label(record, key, text):
    if key.startswith("table_"):
        row = record["table"][int(key.removeprefix("table_"))]
        return row[0] if row else ""
    return text


def unsupported_net_revenue(response, question):
    message = ("所选证据没有为这项计算提供可核对的净营收数据。" if HAN.search(question)
               else "The selected evidence does not establish the net revenue values needed for this calculation.")
    return {**response, "status": "insufficient_evidence", "answer": message,
            "citations": [], "source_anchors": []}


def answer_with_evidence(request: AnswerOptions, item, record):
    evidence = [
        {key: row[key] for key in ("key", "text", "source_anchor")}
        for row in item["retrieved"]
    ]
    response = {"id": item["id"], "question": item["question"], "evidence": evidence}
    if request.calculation:
        plan = request.calculation
        try:
            result = calculate(plan.operation, plan.cells, record, evidence, plan.unit_source)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {**response, "status": "calculated", "calculation": result}
    try:
        if request.plan_only or request.auto_calculate:
            question = item["question"]
            metric_keys = None
            if NET_REVENUE.search(question) or NET_REVENUE.search(item.get("retrieval_query", "")):
                metric_keys = net_revenue_evidence(record, evidence)
                if not metric_keys:
                    return unsupported_net_revenue(response, question)
            planned = ask_calculation_plan(item, record)
            if planned["status"] == "no_plan":
                if request.auto_calculate and request.fallback_to_answer:
                    return {**response, **ask_model(item), "calculation_fallback": planned}
                return {**response, **planned}
            plan = planned["plan"]
            if metric_keys is not None:
                if plan["operation"] in ("sum", "average"):
                    keys = [reference.split(":", 1)[0] for reference in plan["references"]]
                else:
                    keys = [CELL.fullmatch(cell)[1] for cell in plan["cells"]]
                accepted = [key in metric_keys for key in keys]
                if not any(accepted) or (plan["operation"] in ("add", "subtract", "percent_change", "sum", "average")
                                         and not all(accepted)):
                    return unsupported_net_revenue(response, question)
            if request.plan_only:
                return {**response, **planned}
            try:
                if plan["operation"] in ("sum", "average"):
                    result = calculate_text_amounts(plan["operation"], plan["references"], evidence)
                else:
                    result = calculate(plan["operation"], plan["cells"], record, evidence, None, infer_units=True)
            except ValueError as exc:
                raise HTTPException(502, f"模型生成的计算计划无法执行：{exc}") from exc
            return {**response, **planned, "status": "calculated", "calculation": result}
        return {**response, **ask_model(item)}
    except ModelConfigurationError as exc:
        raise HTTPException(503, "模型 API 未配置或配置无效") from exc
    except HTTPError as exc:
        raise HTTPException(503 if exc.code == 429 else 502, "模型服务请求失败") from exc
    except TimeoutError as exc:
        raise HTTPException(504, "模型服务超时") from exc
    except URLError as exc:
        status = 504 if isinstance(exc.reason, TimeoutError) else 502
        raise HTTPException(status, "模型服务连接失败或超时") from exc
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise HTTPException(502, "模型服务未返回有效的结构化答案") from exc


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_configured": settings.is_configured,
        "model": settings.model if settings.model else None,
        "api_base_url": settings.api_base_url if settings.api_base_url else None,
    }
