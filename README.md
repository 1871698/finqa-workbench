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
