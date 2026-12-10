# FinQA Workbench

面向英文财报片段的问答原型。当前支持 50 条固定开发样本的 BM25 证据检索结果、来源定位和显式计算计划。自然语言回答需要兼容结构化输出的模型服务。

## 本地运行

安装 Git 和 Python 3.10 或以上版本，从仓库根目录运行。以下命令适用于 PowerShell。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/fetch_finqa.py
python scripts/build_sample_review.py
python scripts/evaluate_bm25.py
python -m pytest
python -m uvicorn finqa_workbench.api:app --reload
~~~

打开 http://127.0.0.1:8000/docs ，在 POST /qa 中提交以下 JSON 即可复现 AON 计算案例。生成的 artifacts/sample-review.html 可按返回的锚点定位证据。

~~~json
{"sample":6,"calculation":{"operation":"percent_change","cells":["table_5:1","table_5:2"],"unit_source":"text_8"}}
~~~

模型问答请复制 .env.example 为 .env，填写模型服务地址、模型名和密钥后重新启动，再提交 {"sample":6}。计算案例可以离线运行。数据或产物在其他位置时，可通过 FINQA_ROOT 指向包含 data 和 artifacts 的工作目录。

## 查找财报片段

启动服务后，打开 http://127.0.0.1:8000/ 进入网页工作台。可以直接用中文或英文提问，也可以从下拉列表选择公司和已收录的财报年份来缩小范围。点击列表中的片段可以预览，并把后续提问限定在该片段。

`POST /qa/search` 接收问题和可选的 `company`、`year`。系统在筛选范围内对正文与表格证据运行 BM25，取最高分证据所在的片段作答。响应里的 `fragment` 记录自动选中的来源，具体证据和计算过程随回答返回。

在 Swagger 中调用 `GET /fragments`，例如填入 `company=AON` 和 `year=2010`。也可以用 `fragment_id` 匹配部分 ID。用 `offset` 和 `limit` 翻页。将结果中的完整 `fragment_id` 传给 `GET /fragments/preview`，可查看正文和表格摘录。

## 自由提问与自动计算

在 Swagger 的 `POST /qa/fragment` 可对已导入的 FinQA 开发集片段自由提问。使用数据中的完整 `id` 作为 `fragment_id`，接口按提交的问题在指定片段内实时检索。默认取前 5 条证据，也可指定 `top_k: 10`。

中文问题会先翻译成英文用于匹配英文财报。响应中的 `retrieval_query` 提供译文，`question` 保留中文原文，模型用中文回答或说明计算计划。引用指向财报原文。

~~~json
{
  "fragment_id": "AON/2010/page_115.pdf-4",
  "question": "By what percentage did total stock-based compensation expense increase from 2009 to 2010?",
  "auto_calculate": true
}
~~~

配置模型服务后，可以在 `POST /qa` 中开启 `auto_calculate`。模型选择运算和证据，后端校验操作数并执行计算。

~~~json
{"sample": 6, "auto_calculate": true}
~~~

第 6 题计算表格中的百分比变化，预期约为 5.74%。将 `sample` 改为 36 或 45，可以验证正文金额的平均值，预期分别为 232 和 86.5 百万美元。正文合计与平均支持同一条已检索正文中 2–8 个不同位置、规模和货币标记一致的金额。响应包含操作数出处和公式，平均值还会返回求和与相除的中间步骤。

只查看计划时使用 `{"sample":6,"plan_only":true}`。`auto_calculate`、`plan_only` 和手动 `calculation` 三种模式每次选一种。模型无法给出受支持的计划时，响应状态为 `no_plan`。

如果希望在 `no_plan` 时继续普通问答，提交 `{"sample":2,"auto_calculate":true,"fallback_to_answer":true}`。回退使用同一份检索证据，并在 `calculation_fallback` 中保留无计划原因。请求或计划校验出错时仍返回原来的错误状态。

## 复现实验

完成上面的数据准备后，在仓库根目录运行以下命令。前两条为离线检索评估，后面三条通过本地配置调用模型服务。

~~~powershell
python scripts/evaluate_test_retrieval.py
python scripts/evaluate_scoped_context.py
python scripts/evaluate_test_qa.py
python scripts/evaluate_sum_qa.py
python scripts/evaluate_sum_qa.py --mixed
~~~

混合题实验读取已保存的配对问答结果，以排除之前使用过的样本。所有评估产物写入 `artifacts/`。如果已运行本地 API，可在另一终端复测开发集的同批 10 题。省略 `--top-k` 时使用 Top-5。

~~~powershell
'1 2 3 5 7 8 9 6 4 11' | python scripts/run_day7.py --top-k 10
~~~

兼容仅支持 JSON 对象输出的模型服务时，可以在本地 `.env` 中设置 `FINQA_RESPONSE_FORMAT=json_object`。

[研究方案](docs/research/proposal.md) · [检索基线](docs/evaluation/baseline.md) · [开发日志](docs/development-log.md)
