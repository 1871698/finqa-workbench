"""Minimal HTTP entry point for the FinQA development prototype."""
import json
from functools import lru_cache
from urllib.error import HTTPError, URLError

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .config import settings
from .calculator import calculate, calculate_text_amounts
from .model_client import HAN, ModelConfigurationError, ask_calculation_plan, ask_model, translate_query
from .retrieval import candidates, rank
from typing import Literal

from finqa_workbench.paths import ROOT
app = FastAPI(title="FinQA 问答原型")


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


class FragmentQuestionRequest(AnswerOptions):
    fragment_id: str = Field(examples=["AON/2010/page_115.pdf-4"])
    question: str = Field(examples=["By what percentage did total stock-based compensation expense increase from 2009 to 2010?"])

    @field_validator("fragment_id", "question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("字段不能为空")
        return value


@lru_cache(maxsize=1)
def load_fragments():
    records = json.loads((ROOT / "data/raw/finqa/dataset/dev.json").read_text(encoding="utf8"))
    return {row["id"]: row for row in records}


@lru_cache(maxsize=1)
def load_samples():
    retrieved = json.loads((ROOT / "artifacts/bm25-dev50.json").read_text(encoding="utf8"))
    return retrieved["samples"], load_fragments()


def validate_options(request: AnswerOptions):
    if sum((request.plan_only, request.auto_calculate, request.calculation is not None)) > 1:
        raise HTTPException(422, "plan_only、auto_calculate 与 calculation 只能选用一种")
    if request.fallback_to_answer and not request.auto_calculate:
        raise HTTPException(422, "fallback_to_answer 只能与 auto_calculate 一起使用")


def retrieve(question, record, top_k, anchor_prefix):
    source = candidates(record)
    return [
        {"key": key, "text": text, "source_anchor": f"{anchor_prefix}-{key}"}
        for index, _ in rank(question, source)[:top_k]
        for key, text in [source[index]]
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
    item = {
        "id": request.fragment_id,
        "question": request.question,
    }
    if HAN.search(request.question):
        item["language"] = "zh"
        try:
            query = translate_query(request.question)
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
    else:
        query = request.question
    item["retrieved"] = retrieve(query, record, request.top_k, request.fragment_id)
    result = answer_with_evidence(request, item, record)
    if "language" in item:
        result["retrieval_query"] = query
    return result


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
            planned = ask_calculation_plan(item, record)
            if request.plan_only:
                return {**response, **planned}
            if planned["status"] == "no_plan":
                if request.fallback_to_answer:
                    return {**response, **ask_model(item), "calculation_fallback": planned}
                return {**response, **planned}
            plan = planned["plan"]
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
