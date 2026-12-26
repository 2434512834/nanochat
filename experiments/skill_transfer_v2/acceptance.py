"""Combine final node identities, never add duplicate pytest jobs or hide an initial failure."""
import sys,json
from pathlib import Path
from xml.etree import ElementTree as ET
from collections import Counter

root=Path(sys.argv[1])
def tests(file):
    items={}
    for v in ET.parse(root/file).iter("testcase"):
        k=v.attrib["classname"]+'::'+v.attrib["name"]
        value=next((t for t in ['failure','error','skipped'] if v.find(t) is not None),'passed')
        if k in items:assert value==items[k]=="passed" and "test_muon_policy_scope" in k
        items[k]=value
    return items
old=tests("final.xml")
new=tests("validated.xml")
extra=set(old)-set(new)
assert len(extra)==4 and all("base_four_step_resume" in k for k in extra)
selected={**old,**new}
failed=[k for k in old if old[k]=='failure']
assert len(failed)==3 and all("test_muon_cuda_vs_svd" in k and new[k]=='passed' for k in failed)
assert all(selected[k]=='passed' for k in extra)
counts=Counter(selected.values())
assert counts['failure']==counts['error']==0
assert len(tests('highfixed.xml'))==14 and set(tests("highfixed.xml").values())=={"passed"}
j=lambda p:json.loads((root/p).read_text())
assert j('numeric4/numerical_validation.json')['passed']
assert j('numeric4/numerical_validation.json')['batch_sha256']==j('numeric2/numerical_validation.json')['batch_sha256']
(root/'pytest_status.json').write_text(json.dumps(dict(initial=old,retested=new,latest=selected,totals=counts),indent=1))
print(counts)
(root/'engineering.md').write_text(f"""### 工程修复补充和复现入口

- **P0，Muon 的 FP32 极分解受进程级 TF32 策略影响。** 推理加载 CUDA 权重后，进程矩阵乘精度从 highest 变为 high。独立默认运行的三个 SVD 对照通过，按原顺序运行则全部失败。强制 high 独立复现得到 0.002555、0.004239、0.002596，阈值均为 0.00003。nanochat/optim.py 中新增 _polar_with_precision，仅在 CUDA FP32 极分解调用时恢复完整尾数并通过 finally 恢复调用方策略。原顺序重跑及单独 high 环境下 14 项均通过。进程级设置对同时进行的多线程计算仍有影响风险，本轮未做并发线程和多卡验收。
- [最终去重清单](pytest_status.json) 记录 {len(selected)} 个相关测试，其中 {counts['passed']} 通过、0 失败、{counts['skipped']} 跳过。已执行项通过率 100%，全部收集项中通过比例 {100*counts['passed']/len(selected):.2f}%。并非全仓回归。17 个未执行项包括 15 个缺少 flash_attn、1 个 FA3 精度条件不符和 1 个要求两张卡。未将跳过项计为通过。
- [初次整批](final.xml) 含上述 3 项旧失败。[复验](validated.xml) 报告 318 次通过和 17 次跳过。其中 test_muon_policy_scope 既被显式指定也被通配符收录，去重后有 317 项通过，另有初批 4 项 BASE 入口测试通过，按用例标识取最新状态。BASE 在 CPU 子进程验证普通、DSA 和预热三种 4 步对 2+2 步及多种恢复故障，未将其计为 CUDA 入口验收。CUDA 恢复对照使用独立研究训练器。其余历史诊断和重复运行不叠加。
- [本轮源码补丁](fixes/changes.patch) 相对启动时快照，未混入工作树中原有的 CPU 梯度范数修复。修复前的 DSA 错误用冻结代码、现有 lccc 快照和 numeric.py 的 dsa-only 参数可重现。BF16 选词错误用冻结版 numeric.py 所调用的原始推理测试和种子 42、211 复现。脚本使用绑定快照与当前实现各跑一次，切换时须另选空输出目录。Muon 复现用冻结代码执行 probe_precision.py high tests/test_muon_chunk_oracle.py -k cuda_vs_svd。逐项命令和退出码在 logs 内，原始失败均保留。
- **研究工具检查。** 初版审计按网络开关名识别实验，把使用 A5 的双任务误当主组。新增挑战审核还曾把所有加法都当演算组。已分别按实验目录及保存的真实监督开关核对，保留主实验 4,848 条原题和加法全文比较的原判据。最终对照页包含 76 份模型、5,188 道不同题目与 233,880 条末步记录。浏览器已实测筛选、切换、分页和关键词搜索。另有独立重载记录 [ask.log](logs/ask.log)。""")
