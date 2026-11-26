"""Calculate a FinQA result from retrieved table cells using a fixed operation set."""
import argparse
import json
import re
from decimal import Decimal, localcontext
from pathlib import Path

from finqa_workbench.paths import ROOT
OPERATIONS = ("add", "subtract", "multiply", "divide", "percent_change")
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
CELL = re.compile(r"(table_[1-9]\d*):([1-9]\d*)")


def parse_cell(raw):
    value = raw.strip()
    if value.startswith("(") and value.endswith(")"):
        value = "-" + value[1:-1].strip()
    if len(value) > 60 or not NUMBER.fullmatch(value):
        raise ValueError(f"单元格不是无歧义的普通数值：{raw!r}")
    return Decimal(value.replace(",", ""))


def calculate(operation, cells, sample, retrieved, unit_key):
    if operation not in OPERATIONS or len(cells) != 2:
        raise ValueError("请选择白名单运算并提供两个单元格")
    sources = {item["key"]: item for item in retrieved}
    operands = []
    for cell in cells:
        location = CELL.fullmatch(cell)
        if not location or location[1] not in sources:
            raise ValueError(f"单元格不在已检索的表格行中：{cell}")
        key, column = location[1], int(location[2])
        row = sample["table"][int(key.split("_")[1])]
        headers = sample["table"][0]
        if column >= min(len(row), len(headers)):
            raise ValueError(f"列坐标越界：{cell}")
        operands.append({
            "value": str(parse_cell(row[column])), "raw": row[column],
            "cell": cell, "column_header": headers[column], "row_label": row[0],
            "source_anchor": sources[key]["source_anchor"],
        })
    unit = "未确认"
    unit_anchor = None
    if unit_key:
        if unit_key not in sources:
            raise ValueError("单位出处必须来自检索结果")
        match = re.search(r"\bin (thousands|millions|billions)\b", sources[unit_key]["text"], re.I)
        if not match:
            raise ValueError("单位出处未明确标注千、百万或十亿")
        unit = match[1].lower()
        unit_anchor = sources[unit_key]["source_anchor"]

    a, b = (Decimal(op["value"]) for op in operands)
    if operation in ("divide", "percent_change") and b == 0:
        raise ValueError("分母为零")
    with localcontext() as context:
        context.prec = 28
        if operation == "add":
            result, formula = a + b, f"({a}) + ({b})"
        elif operation == "subtract":
            result, formula = a - b, f"({a}) - ({b})"
        elif operation == "multiply":
            result, formula = a * b, f"({a}) × ({b})"
        elif operation == "divide":
            result, formula = a / b, f"({a}) ÷ ({b})"
        else:
            result, formula = (a - b) / b * 100, f"(({a}) - ({b})) ÷ ({b}) × 100"
    result_unit = {
        "divide": "比值", "percent_change": "%", "multiply": f"({unit})²",
    }.get(operation, unit)
    return {
        "operation": operation, "operands": operands, "formula": formula,
        "result": format(result, "f"), "result_unit": result_unit,
        "operand_scale": unit, "scale_source_anchor": unit_anchor,
        "unit_scope": "同表且口径一致的操作数；币种及单位适用范围需按来源核对",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, required=True)
    parser.add_argument("--operation", choices=OPERATIONS, required=True)
    parser.add_argument("--cells", nargs=2, required=True, metavar="ROW:COLUMN")
    parser.add_argument("--unit-source", help="Retrieved evidence key containing the scale")
    args = parser.parse_args()
    evaluation = json.loads((ROOT / "artifacts/bm25-dev50.json").read_text(encoding="utf-8"))
    if not 1 <= args.sample <= len(evaluation["samples"]):
        parser.error("样本编号越界")
    item = evaluation["samples"][args.sample - 1]
    dev = json.loads((ROOT / "data/raw/finqa/dataset/dev.json").read_text(encoding="utf-8"))
    sample = next(row for row in dev if row["id"] == item["id"])
    try:
        result = calculate(args.operation, args.cells, sample, item["retrieved"], args.unit_source)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"id": item["id"], "question": item["question"], **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
