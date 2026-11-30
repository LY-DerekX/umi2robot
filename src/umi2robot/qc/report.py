"""Self-contained QC HTML, JSON and machine-readable per-check tables."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path

from ..configuration import atomic_json, jsonable


def render(result: dict, out_dir: str) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = jsonable(result)
    atomic_json(out / "qc.json", result)
    rows = []
    for item in result.get("results", []):
        rows.append({"id": str(item.get("id", "")), "status": str(item.get("status", "")),
                     "summary": str(item.get("summary", "")),
                     "facts_json": json.dumps(item.get("facts", {}), ensure_ascii=False, allow_nan=False),
                     "level": str(item.get("level", "format"))})
    schema = pa.schema([(k, pa.string()) for k in ("id", "status", "summary", "facts_json", "level")])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out / "qc_table.parquet")
    body = "".join(f'<tr><td>{escape(r["id"])}</td><td>{escape(r["status"])}</td>'
                   f'<td>{escape(r["summary"])}</td><td><pre>{escape(r["facts_json"])}</pre></td></tr>' for r in rows)
    html = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Umi2Robot QC</title>
<style>body{font:16px/1.6 system-ui;max-width:1200px;margin:40px auto;padding:0 24px;color:#172b3a}
table{border-collapse:collapse;width:100%}td,th{padding:12px;border:1px solid #dce4e8;text-align:left;vertical-align:top}
th{background:#edf4f7}pre{white-space:pre-wrap;overflow-wrap:anywhere}h1{color:#194f6a}</style>'''
    html += f'<h1>{escape(str(result.get("level", "QC")))} 质检</h1>'
    html += f'<p>结论：<b>{escape(str(result.get("verdict", "incomplete")))}</b> · 去向：{escape(str(result.get("decision", "hold")))}</p>'
    html += f'<p>规则版本：{escape(str(result.get("rule_version", "unknown")))}</p>'
    html += '<p>格式放行不能替代物理语义、离线泛化或真机收益验证。</p>'
    html += '<table><tr><th>检查</th><th>状态</th><th>结果</th><th>指标</th></tr>' + body + '</table></html>'
    target = out / "report.html"
    target.write_text(html, encoding="utf-8")
    return str(target)
