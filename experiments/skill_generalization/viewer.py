"""Render the paired A800 results as a single offline, read-only HTML file."""

import csv
import gzip
import json
import sys
from pathlib import Path

NAMES = [
    "文字操作",
    "阅读理解",
    "日常对话",
    "意图与情感",
    "语言",
    "信息抽取",
    "分类与标注",
    "长上下文",
    "知识问答",
    "逻辑推理",
    "数学",
    "诗词",
    "事实核查",
    "写作",
    "创意组合",
    "结构化输出",
    "指令遵循",
    "计划",
    "工具调用",
    "编程",
    "记忆",
    "自我校验",
    "隐私",
]

PAGE = """<!doctype html><html lang="zh"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1">
<title>23 项能力实测 · nanochat</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1250px;background:#f5f6f4;color:#172f39;font:15px/1.55 system-ui,'Microsoft YaHei',sans-serif;padding:25px}
header{border-top:4px solid #163840;padding:18px 0}small,p{color:#516872}h1,h2,p{margin:6px 0}h1{font-size:28px}h2{font-size:20px}
main{display:grid;grid-template-columns:355px minmax(0,1fr);gap:22px}
section,nav{background:white;padding:18px;border:1px solid #d7dfde;border-radius:12px;align-self:start}
nav{padding:10px;max-height:77vh;overflow:auto}button,select,input{font:inherit;color:inherit;cursor:pointer;border:1px solid #d7dfde;background:white;padding:6px 10px;border-radius:6px}
nav button,nav div{display:grid;width:100%;grid-template-columns:auto 54px 54px;font-size:14px;text-align:left;border:0;padding:9px 8px}
nav div{font-size:12px;background:white;position:sticky;top:0;border-bottom:1px solid #dae4e2}
nav b{text-align:right;font-variant-numeric:tabular-nums}nav button:hover{background:#e9f3f1}nav button[aria-current=true]{background:#153d46;color:#fff}
figure{margin:17px 0}figure div{display:grid;grid-template-columns:105px auto 55px;align-items:center;margin-bottom:10px}
i{display:block;height:10px;border-radius:3px;background:#73889c}i.new{background:#00856b}
aside{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:15px 0}input{width:170px;cursor:auto}
article{border-top:1px solid #e1e9e7;padding:12px 0;overflow-wrap:anywhere}
pre{font:inherit;white-space:pre-wrap;margin:4px 0 10px;font-weight:600}article div{display:grid;grid-template-columns:100px minmax(0,1fr);margin-top:6px;white-space:pre-wrap}
.ok{color:#00715d}.bad{color:#ab3f21}#num{flex:1;font-size:14px}button:disabled{opacity:.35}
@media(max-width:830px){main{grid-template-columns:1fr}nav{max-height:265px}body{padding:14px}h1{font-size:23px}section{padding:12px}}
</style>
<header><small>NANOCHAT　 /　A800 BF16　 /　2026.12.25</small>
<h1>换个问法，模型还会吗？</h1>
<p>23 项代表任务 · 同一联合模型架构 · 每组 8,832 条训练样本 · 只改变训练指令的说法</p>
<p>改写题整答正确率从 <b>17.9%</b> 升至 <b>57.6%</b>。左侧和横条显示三个种子的汇总，逐题输出展示固定种子 127。每个任务只测一种具体操作。</p></header>
<main><nav id="list"></nav><section>
<h2 id="title"></h2>
<p>训练集、新内容和改写题分别计分。答案必须逐字相等并生成结束符。</p>
<figure id="bars"></figure>
<aside><select id="split" aria-label="题集"><option value="rewrite">改写题</option><option value="same">同问法新内容</option><option value="far" id="far">20 条查值</option></select>
<select id="filter" aria-label="筛选"><option value="all">全部结果</option><option value="fix">由错变对</option><option value="fail">多样组答错</option><option value="drop">由对变错</option></select>
<input type="search" placeholder="搜索题面" id="search" aria-label="搜索题面"></aside>
<aside><span id="num"></span><button id="prev">上一页</button><button id="next">下一页</button></aside>
<div id="rows"></div></section></main>
<script>
const D=__DATA__,el=x=>document.getElementById(x);
let t=0,page=0;
function add(parent,tag,value='',cls=''){let node=document.createElement(tag);node.textContent=value;node.className=cls;parent.append(node);return node}
let head=add(el('list'),'div');for(const h of ['任务 · 改写题 %','基础','多样'])add(head,'b',h);
D.forEach((m,i)=>{let b=add(el('list'),'button');add(b,'span',m.id+' '+m.task);add(b,'b',m.data[7]);add(b,'b',m.data[10]);b.onclick=()=>{t=i;page=0;el('search').value='';el('filter').value='all';if(i!==7&&el('split').value==='far') el('split').value='rewrite';show()}});
function show(){
 const m=D[t];el('far').disabled=t!==7;
 [...el('list').querySelectorAll('button')].forEach((b,i)=>b.setAttribute('aria-current',String(i===t)));
 el('title').textContent=m.id+'　'+m.name+' · '+m.task;
 el('bars').replaceChildren();
 ['基础组训练','基础组新内容','基础组改写','多样组训练','多样组新内容','多样组改写'].forEach((txt,i)=>{let row=add(el('bars'),'div'),v=m.data[i+5];add(row,'span',txt);let track=add(row,'span');add(track,'i','',i<3?'':'new').style.width=v+'%';add(row,'b',v+'%')});
 const filter=el('filter').value,q=el('search').value;
 let items=m.groups[el('split').value].filter(([text,ans,a,b])=>text.includes(q)&&(filter==='all'||filter==='fail'&&b!==true||filter==='fix'&&a!==true&&b===true||filter==='drop'&&a===true&&b!==true));
 el('num').textContent=items.length+' 题　'+(items.length?page+1:0)+' / '+Math.ceil(items.length/6)+' 页';
 el('next').disabled=(page+1)*6>=items.length;el('prev').disabled=page===0;el('rows').replaceChildren();
 for (let [text,ans,a,b] of items.slice(page*6,page*6+6)){
 let r=add(el('rows'),'article');add(r,'pre',text);
 for(let [key,v] of [['标准答案',true],['基础组',a],['多样组',b]]){
 let line=add(r,'div');add(line,'small',key+(key==='标准答案'?'':v===true?' ✓':' ×'));
 add(line,'span',v===true?ans:(v[0]||'〈空〉')+(v[1]?'':' 〔未结束〕'),key==='标准答案'?'':v===true?'ok':'bad')}}
}
for(let id of ['split','filter','search'])el(id).oninput=()=>{page=0;show()};
el('prev').onclick=()=>{page--;show()};el('next').onclick=()=>{page++;show()};show();
</script></html>"""


def render(root):
    with gzip.open(root / "evidence/demo.json.gz") as file:
        demo = json.load(file)
    metrics = json.loads((root / "evidence/overview.json").read_text(encoding="utf8"))[
        "paired"
    ]
    with (root / "modules.csv").open(encoding="utf-8-sig") as f:
        summary = list(csv.reader(f))[1:]
    data = []
    for row, name in zip(summary, NAMES, strict=True):
        groups = {}
        for k in ["same", "rewrite", "far"] if row[0] == "08" else ["same", "rewrite"]:
            key = row[0] + "-" + k
            examples = [
                json.loads(x)
                for x in (root / "datasets" / row[0] / (k + ".jsonl"))
                .read_text(encoding="utf8")
                .splitlines()
            ]
            for arm, items in demo[key].items():
                assert [items.count(True), len(items)] == metrics[arm + "-s127"][
                    "scores"
                ][key]
            groups[k] = [
                [r["prompt"], r["answer"], a, b]
                for r, a, b in zip(
                    examples, demo[key]["base"], demo[key]["varied"], strict=True
                )
            ]
        data.append(
            {"id": row[0], "name": name, "task": row[1], "data": row, "groups": groups}
        )
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    (root / "能力实测.html").write_text(PAGE.replace("__DATA__", blob), encoding="utf8")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
