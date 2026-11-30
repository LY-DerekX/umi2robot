"""Self-contained reports: no positive claim is asserted unless its layer passes."""
from __future__ import annotations

import html
import json
from pathlib import Path

from ..configuration import atomic_json, jsonable
from ..labels import PASS_L

TITLES={1:"工程报告",2:"语义与质量报告",3:"离线学习报告",4:"真机增益报告"}


def cover_markdown(c):
    title="已支持的结论" if c.label==PASS_L else "待检验主张（本次未获通过）"
    lines=[f"# {TITLES[c.layer]}（第 {c.layer} 层）","",
        f"- 验收配置版本：{c.acceptance_version}",f"- 结论：**{c.label}**",
        f"- {title}：{c.claim or '未下结论'}"]
    for heading,items in (("依据与原因",c.reasons),("结论范围与限制",c.limits)):
        if items:
            lines += ["",f"## {heading}",""]+[f"- {x}" for x in items]
    return "\n".join(lines)+"\n"


def write_json(conclusions,path):
    atomic_json(path,[c.to_dict() for c in conclusions])


def write_reports(conclusions,output_dir):
    root=Path(output_dir); root.mkdir(parents=True,exist_ok=True)
    paths={}
    write_json(conclusions,root/"acceptance.json")
    parts=[]
    for c in conclusions:
        body=cover_markdown(c)
        details=json.dumps(jsonable(c.details),ensure_ascii=False,indent=2,allow_nan=False)
        md=root/f"layer{c.layer}.md"
        md.write_text(body+"\n## 实测明细\n\n```json\n"+details+"\n```\n",encoding="utf-8")
        paths[str(c.layer)]=str(md)
        parts.append(f"<section><h2>{html.escape(TITLES[c.layer])} — {html.escape(c.label)}</h2>"
            f"<pre>{html.escape(body)}</pre><details><summary>实测明细</summary><pre>{html.escape(details)}</pre></details></section>")
    page="<!doctype html><meta charset='utf-8'><title>四层验收</title><style>body{max-width:1100px;margin:40px auto;font:16px system-ui}section{border-top:1px solid #bbb;padding:20px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>四层验收结果</h1>"+"".join(parts)
    (root/"index.html").write_text(page,encoding="utf-8")
    return {"json":str(root/"acceptance.json"),"html":str(root/"index.html"),"layers":paths}
