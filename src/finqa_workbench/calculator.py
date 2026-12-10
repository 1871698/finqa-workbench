"""Calculate a FinQA result from retrieved table cells using a fixed operation set."""
import argparse
import json
import re
from decimal import Decimal, localcontext
from pathlib import Path

from finqa_workbench.paths import ROOT
OPERATIONS = ("add", "subtract", "multiply", "divide", "percent_change", "percent_of")
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
CELL = re.compile(r"(table_[1-9]\d*):([1-9]\d*)")
TEXT_AMOUNT = re.compile(
    r"(?<![\w.,+(-])(?P<parenthesis>\(\s*)?(?P<currency>\$\s*)?"
    r"(?P<value>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s+(?P<scale>thousand|million|billion)s?\b(?(parenthesis)\s*\))",
    re.I,
)


def parse_cell(raw):
    value = raw.strip()
    negative = value.startswith("(") and value.endswith(")")
    if negative:
        value = value[1:-1].strip()
    amount = re.fullmatch(r"([+-]?)\s*\$\s*(.+)", value)
    if amount:
        sign, digits = amount.groups()
        if digits.startswith(("+", "-")):
            raise ValueError(f"金额符号不明确：{raw!r}")
        value = sign + digits
    if negative:
        if value.startswith(("+", "-")):
            raise ValueError(f"数值符号不明确：{raw!r}")
        value = "-" + value
    if len(value) > 60 or not NUMBER.fullmatch(value):
        raise ValueError(f"单元格不是无歧义的普通数值：{raw!r}")
    return Decimal(value.replace(",", ""))


def numeric_table_cell(sample, row, column):
    raw = sample["table"][row][column]
    value = parse_cell(raw)
    if "$" in raw and "table_ori" in sample:
        original = sample["table_ori"][row][column]
        if parse_cell(original) != value:
            raise ValueError(f"金额与原表不一致：{raw!r}")
    return value


def text_amounts(retrieved):
    """Index explicit amounts by their spans in retrieved text."""
    amounts = {}
    for evidence in retrieved:
        key = evidence["key"]
        if not key.startswith("text_"):
            continue
        text = evidence["text"]
        for match in TEXT_AMOUNT.finditer(text):
            start, end = match.span()
            if text[:start].rstrip().endswith(("$", "+", "-", "(")):
                continue
            if match["parenthesis"] and match["value"].startswith(("+", "-")):
                continue
            raw_value = f"({match['value']})" if match["parenthesis"] else match["value"]
            try:
                value = parse_cell(raw_value)
            except ValueError:
                continue
            reference = f"{key}:{start}-{end}"
            scale = match["scale"].lower()
            currency = "dollars" if match["currency"] else None
            amounts[reference] = {
                "reference": reference,
                "evidence_key": key,
                "start": start,
                "end": end,
                "raw": text[start:end],
                "value": str(value),
                "scale": scale,
                "currency": currency,
                "source_anchor": evidence["source_anchor"],
            }
    return amounts


def calculate_text_amounts(operation, references, retrieved):
    if operation not in ("sum", "average"):
        raise ValueError("正文金额仅支持求和与算术平均")
    amounts = text_amounts(retrieved)
    if not 2 <= len(references) <= 8 or len(set(references)) != len(references):
        raise ValueError("正文计算需要 2 至 8 个不同的金额位置")
    if any(reference not in amounts for reference in references):
        raise ValueError("金额位置未出现在本次检索正文中")
    operands = [amounts[reference] for reference in references]
    first = operands[0]
    if any(
        (op["evidence_key"], op["scale"], op["currency"])
        != (first["evidence_key"], first["scale"], first["currency"])
        for op in operands
    ):
        raise ValueError("正文计算要求同一证据中的金额使用同一规模与币种标记")
    values = [Decimal(op["value"]) for op in operands]
    with localcontext() as context:
        sum_precision = max(value.adjusted() for value in values) - min(
            value.as_tuple().exponent for value in values
        ) + 3
        context.prec = max(28, sum_precision)
        total = sum(values, Decimal(0))
        result = total / len(values) if operation == "average" else total
    scale = first["scale"] + "s"
    unit = f"{scale} of dollars" if first["currency"] else scale
    formula = " + ".join(f"({value})" for value in values)
    response = {
        "operation": operation,
        "operands": operands,
        "formula": formula,
        "result": format(result, "f"),
        "result_unit": unit,
        "unit_status": "verified" if first["currency"] else "unconfirmed",
        "scale_source_anchor": first["source_anchor"],
    }
    if operation == "average":
        response["formula"] = f"({formula}) ÷ {len(values)}"
        response["steps"] = [
            {"operation": "sum", "result": format(total, "f")},
            {"operation": "divide", "divisor": len(values), "result": format(result, "f")},
        ]
    return response


AMOUNT_SCALE = re.compile(r"\b(?:in\s+(thousands|millions|billions)(\s+of\s+dollars)?|"
                          r"(thousands|millions|billions)\s+of\s+dollars)\b", re.I)


def automatic_units(operation, operands, sample):
    """Infer only units explicitly supported by a selected cell or its header."""
    count_headers = {op["row_label"]: op for op in operands
                     if re.match(r"number of \w", op["column_header"], re.I)}
    units = []
    before = sample.get("pre_text", [])
    caption = before[-1] if before else ""
    caption_scale = AMOUNT_SCALE.search(caption)
    if not re.search(r"\b(?:as follows|following table|table below)\b", caption, re.I):
        caption_scale = None
    for op in operands:
        header = op["column_header"]
        anchor = op["source_anchor"]
        count = re.match(r"number of (.+)", header, re.I)
        scale_text = f"{header} {op['row_label']}"
        scale = AMOUNT_SCALE.search(scale_text)
        count_peer = count_headers.get(op["row_label"])
        source_text = None
        if count:
            unit = ("count", count[1].casefold(), count[1])
        elif "$" in op["raw"] and count_peer and re.search(
            r"\bweighted average grant date fair value\b", header, re.I
        ) and op["cell"].split(":")[0] == count_peer["cell"].split(":")[0]:
            entity = count_peer["column_header"][len("number of "):].casefold()
            unit = ("unit_price", entity, f"dollars per {entity}")
        elif scale or caption_scale:
            if not scale:
                scale = caption_scale
                scale_text = caption
                anchor = f"{anchor.rsplit('-', 1)[0]}-text_{len(before) - 1}"
                source_text = caption
            label = (scale[1] or scale[3]).casefold()
            dollars = bool(scale[2] or scale[3] or "$" in op["raw"]
                           or re.search(r"\bdollars\s+in\s+(?:thousands|millions|billions)\b", scale_text, re.I))
            unit = ("money", label, f"{label} of dollars") if dollars else ("scale", label, label)
        else:
            unit = None
        units.append(unit)
        op["unit"] = unit[2] if unit else None
        op["unit_source_anchor"] = anchor if unit else None
        if source_text is not None:
            op["unit_source_text"] = source_text

    first, second = units
    common = first and second and first[:2] == second[:2]
    common_scale = (first and second and first[0] in ("money", "scale")
                    and second[0] in ("money", "scale") and first[1] == second[1])
    if first and second and not (common or common_scale) and operation != "multiply":
        raise ValueError("两个操作数的单位或金额规模不一致")

    if operation in ("percent_change", "percent_of", "divide"):
        return ("比值" if operation == "divide" else "%", bool(common))
    if operation in ("add", "subtract") and common:
        return first[2], first[0] != "scale"
    if operation in ("add", "subtract") and common_scale:
        return first[1], False
    if operation == "multiply" and first and second:
        by_dimension = {unit[0]: unit[1] for unit in units}
        if "count" in by_dimension and by_dimension["count"] == by_dimension.get("unit_price"):
            return "dollars", True
    return "未确认", False


def calculate(operation, cells, sample, retrieved, unit_key, *, infer_units=False):
    if operation not in OPERATIONS or len(cells) != 2:
        raise ValueError("请选择白名单运算并提供两个单元格")
    sources = {item["key"]: item for item in retrieved}
    operands = []
    for cell in cells:
        location = CELL.fullmatch(cell)
        if not location or location[1] not in sources:
            raise ValueError(f"单元格不在已检索的表格行中：{cell}")
        key, column = location[1], int(location[2])
        row_index = int(key.split("_")[1])
        row = sample["table"][row_index]
        headers = sample["table"][0]
        if column >= min(len(row), len(headers)):
            raise ValueError(f"列坐标越界：{cell}")
        operands.append({
            "value": str(numeric_table_cell(sample, row_index, column)), "raw": row[column],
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

    inferred = automatic_units(operation, operands, sample) if infer_units else None
    a, b = (Decimal(op["value"]) for op in operands)
    if operation in ("divide", "percent_change", "percent_of") and b == 0:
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
        elif operation == "percent_of":
            result, formula = a / b * 100, f"({a}) ÷ ({b}) × 100"
        else:
            result, formula = (a - b) / b * 100, f"(({a}) - ({b})) ÷ ({b}) × 100"
    result_unit = {
        "divide": "比值", "percent_change": "%", "percent_of": "%", "multiply": f"({unit})²",
    }.get(operation, unit)
    response = {
        "operation": operation, "operands": operands, "formula": formula,
        "result": format(result, "f"), "result_unit": result_unit,
        "operand_scale": unit, "scale_source_anchor": unit_anchor,
        "unit_scope": "同表且口径一致的操作数；币种及单位适用范围需按来源核对",
    }
    if inferred is not None:
        response["result_unit"], verified = inferred
        response["unit_status"] = "verified" if verified else "unconfirmed"
    return response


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
