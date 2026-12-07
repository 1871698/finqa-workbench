"""Minimal HTTP entry point for the FinQA development prototype."""
import json
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import settings
from .calculator import calculate, calculate_text_amounts
from .model_client import ModelConfigurationError, ask_calculation_plan, ask_model
from .retrieval import candidates, rank
from typing import Literal

from finqa_workbench.paths import ROOT
app = FastAPI(title="FinQA 问答原型")


class Calculation(BaseModel):
    operation: Literal["add", "subtract", "multiply", "divide", "percent_change", "percent_of"]
    cells: tuple[str, str]
    unit_source: str | None = None


class QuestionRequest(BaseModel):
    sample: int = Field(ge=1)
    calculation: Calculation | None = None
    top_k: Literal[5, 10] = 5
    plan_only: bool = False
    auto_calculate: bool = False
    fallback_to_answer: bool = False


@lru_cache(maxsize=1)
def load_samples():
    retrieved = json.loads((ROOT / "artifacts/bm25-dev50.json").read_text(encoding="utf8"))
    dev = json.loads((ROOT / "data/raw/finqa/dataset/dev.json").read_text(encoding="utf8"))
    return retrieved["samples"], {row["id"]: row for row in dev}


@app.post("/qa")
def answer(request: QuestionRequest):
    if sum((request.plan_only, request.auto_calculate, request.calculation is not None)) > 1:
        raise HTTPException(422, "plan_only、auto_calculate 与 calculation 只能选用一种")
    if request.fallback_to_answer and not request.auto_calculate:
        raise HTTPException(422, "fallback_to_answer 只能与 auto_calculate 一起使用")
    samples, dev = load_samples()
    if request.sample > len(samples):
        raise HTTPException(404, "开发样本编号不存在")
    item = samples[request.sample - 1]
    if request.top_k == 10:
        source = candidates(dev[item["id"]])
        ranked = rank(item["question"], source)
        item = {
            **item,
            "retrieved": [
                {"key": key, "text": text, "source_anchor": f"s{request.sample}-{key}"}
                for index, _ in ranked[:10]
                for key, text in [source[index]]
            ],
        }
    evidence = [
        {key: row[key] for key in ("key", "text", "source_anchor")}
        for row in item["retrieved"]
    ]
    response = {"id": item["id"], "question": item["question"], "evidence": evidence}
    if request.calculation:
        plan = request.calculation
        try:
            result = calculate(plan.operation, plan.cells, dev[item["id"]], evidence, plan.unit_source)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {**response, "status": "calculated", "calculation": result}
    try:
        if request.plan_only or request.auto_calculate:
            record = dev[item["id"]]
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
