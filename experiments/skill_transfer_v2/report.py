from results import *
import math

def make(root):
    d=read(root/"summary.json")
    stats=d["stat"]
    jobs=d["jobs"];V=d["values"];M=d['stages']
    def values(a,k):
        return [pct(V[a][str(s)][k]) for s in seeds if str(s) in V[a] and k in V[a][str(s)]]
    def n(a,k):return fm(stats[a].get(k,{}).get('mean'))
    def triple(a,k):
        if k not in stats[a]:return "—"
        x=stats[a][k]
        return f"{fm(x['mean'])} ± {fm(x['sd'])} / {fm(x['worst_score'])}（{x['worst']}）"
    def grid(headers,rs):
        def line(c):return '| '+' | '.join(map(str,c))+' |'
        return '\n'.join([line(headers),line(['---']*len(headers)),*(line(r) for r in rs)])+'\n'
    def by(labels,columns,keys,rich=False):
        return grid(['方案',*columns],[[a,*[(triple if rich else n)(a,k) for k in keys]] for a in labels])
    old=read(root/"history/check.json")
    x2,x3=[read(root/f'numeric{i}/numerical_validation.json') for i in (2,4)]
    assert x2["batch_sha256"]==x3["batch_sha256"]
    armjobs=[v for k,v in jobs.items() if k.split('-')[0] in arms]
    before=[read(p)["metrics"]["close_but_different"] for p in sorted((root/'numeric1').glob('default-bf16*.json'))]
    after=[read(p)["status"] for p in (root/'numeric4').glob('*-*.json')]
    bits=[]
    def add(s):bits.append(s.strip()+'\n')
    add(f"""# 23 项联合迁移与泛化验证 · 第二轮

**结论为未通过，继续暂停正式训练。** 本轮在 WSL Linux 的 RTX 4060 Ti 上跑完 A0～A7 各 3 个种子，共 24 次主训练，另有 {len(jobs)-24} 次补充训练。共保存 {d['total']:,} 条末步自由生成记录，主实验原题 116,352 条，另有 6,144 条主组追加挑战记录。历史重训、断点测试和中间检查点不计入此数。

[离线逐题对比](compare.html) · [23 项逐项数据](skills.csv) · [全指标及最差种子](statistics.csv) · [训练账本](runs.csv) · [失败实例](errors.csv) · [代码和复现](复现说明.md)

- A5 在主组新内容最高，为 {n('A5','same')}%。A4 的改写最高，为 {n('A4','rewrite')}%。没有一个主组能同步达到 90% 和 85%。单看训练题或一条 ADC 样例会高估能力。
- 复制和计算出现取舍。A7 比 A6 更善于处理复制改写，但两位数加法严格得分降到 {n('A7','same/11')}%。三位数、64 字符复制和四操作整组全对在全部主组均为零。
- 结论只针对本次训练预算、合成任务和词表。研究门槛与生产准入分开。实际收到的是第二阶段建议文本和聊天中的 12 项要求，未找到另一个同名 7,300 字文件。按用户后续决定以本地卡完成验收。

## 01　历史复现与版本

HEAD 为 969605f505095606950f5ed4fa35be52d92606be。启动时工作树已有其他改动。[工作树清单](local-status) 和 [冻结清单](input_manifest.json) 记录基线，所有主组与补充组用相同冻结网络。工程修复另行回归。历史实验用种子 127、同一数据哈希、原始步数重新训练。表内为历史值 → 本轮值，百分数。""")
    add(grid(["对照","步数","新内容","改写","三位数"],[[a,v["steps"],*[f"{pct(v['old'][g]):.2f} → {pct(v['new'][g]):.2f}" if g in v['old'] else '—' for g in ('same','rewrite','three')]] for a,v in old.items() if a!='cross']))
    add("""相同数据重训仍会波动。历史联合模型是独立字符表、不同宽度和批量，历次准确率不与本轮直接相减归因。复现证据见 [历史结果](history/check.json)。

## 02–03　13K 迁移与 23 项联合训练""")
    add(f"""使用项目 RustBPE Regex 13K，词表 SHA-256 为 {read(root/'tokenizer/training_manifest.json')['tokenizer_snapshot_sha256']}。来自本地审计工件，已核对训练清单和 D32 配置的词表大小。D32 配置未独立指定这个快照哈希，不能据此认定完整正式语料配方已获准。字符切分仅强制拆开 ASCII 字母和数字，仍通过同一分词器及 13K 输出头。

微型 Dense 为 3 层、4 头、宽 128、{armjobs[0]['params']:,} 参数，BF16，AdamW，梯度裁剪 1.0。每组每种子固定 3,072 步 × 24 样本，序列宽度 128，共 {24*3072*24:,} 次取样。仅答案与结束符监督，有效监督 token 范围 {min(j['supervised'] for j in armjobs):,}～{max(j['supervised'] for j in armjobs):,}。训练峰值为每进程 CUDA 已分配 {min(j['peak'] for j in armjobs):.1f}～{max(j['peak'] for j in armjobs):.1f} MiB。多进程共享显卡，耗时含保存，不能直接用于正式吞吐估算。

A0 原分词直接回答。A1 加字符切分。A2 加位置与边界。A3 同时加入。A4 仅加逐位过程及进位练习。A5 叠加 A3 和 A4。A6 再将 800 道单独操作换成同内容成组训练。A7 再加四段难度和旧任务回放。各组种子为 73、127、211。下表单元格为均值 ± 样本标准差 / 最差得分（种子），单位 %。""")
    add(by(arms,['新内容','未见改写','复制改写','两位数加法'],['same','rewrite','rewrite/1','same/11'],True))
    add(by(arms,['训练抽样','另21项新内容','另21项改写','两位末答','查值改写','脱敏改写'],['seen','same/rest21','rewrite/rest21','same/final','rewrite/8','rewrite/23']))
    add("""每模型每能力 64 条新内容，另有同内容的四种独立撰写的改写模板，每种 16 条。开发集每项 16 条，训练抽样每项 8 条。所有答案从题面贪心生成，主判要求文字完全一致且正常结束。演算组主判要求过程和答案均正确，另报末答。模板测试覆盖面有限，同一事实和短答案可以重复，首都题测的是新组合，不能代表新知识。仅凭合成测试不能推断通用中文水平。

[污染检查](data_check.json) 验证两种训练布局对留出题的原文和规范化题面交集为零，交换加数视为同题，六位脱敏标识不交叉。1+1 和 2+0 可共享答案 2。相同载荷的操作和改写放在同一数据侧。该结论不覆盖外部所有预训练语料及语义近重复。

### 主组 23 项严格得分

A5 展示主实验新内容最好的组。对照 A0 和 A7，全部方案详见 skills.csv。""")
    add(grid(["能力","A0 新","A5 新","A5 改写","A7 新","A7 改写"],[[f"{i:02} {t}",n('A0',f'same/{i}'),triple('A5',f'same/{i}'),triple('A5',f'rewrite/{i}'),n('A7',f'same/{i}'),n('A7',f'rewrite/{i}')] for i,t in enumerate(d["titles"],1)]))
    add("""## 04　位置和边界

下表共用同内容操作与逐位演算。Xnone 不加额外向量，Xpos 仅段内位置，Xbound 仅边界，A6 位置与边界并随机移动位置编号，Xfixed 将编号偏移固定为零，Xdigit 另加题面数字自右向左位置，Xsegment 仅标记题面 ASCII 段。偏移施加在额外位置向量上，原 RoPE 保留。所有消融均不提供正确任务编号，统计结果只涵盖实际测试子集。""")
    add(by(["Xnone","Xpos","Xbound","A6","Xfixed","Xdigit","Xsegment"],["新内容","改写","复制新","复制改写","加法新","加法改写","四项全对"],["same","rewrite","same/1","rewrite/1","same/11","rewrite/11","switch/all4"]))
    add("""## 05　长度外推

复制训练载荷为 1～8 字符，倒序的训练载荷实际为 3～8 字符。复制和倒序各长度 12 道，加法各 24 道，查表各 8 道。查表训练含 2～6 条记录，数值长表与中文短表为不同测试。""")
    for keys in [["copy9","copy16","copy32","copy64","reverse9","reverse16","reverse32"],["add3","add4","add5","add6","add8","add12"],["records8","records16","records32","records64"]]:
        add(by(arms+(["A5long","XdigitLong"] if keys[0]=="add3" else []),keys,keys))
    add(f"""A5long 和 XdigitLong 另加 512 条三、四位训练题。对这两组，三、四位属于训练长度内新题，真正的外推从五位开始。[逐位诊断](arithmetic.csv) 给出首列、演算列数、末答、结束率及实际列数。A5 三位题的首列正确率为 {n('A5','add3/first_ok')}%，列数正确率为 {n('A5','add3/count_ok')}%，最终答案正确率为 {n('A5','add3/final')}%。

远距离检索单独训练了种子 127 的模型，612 条样本，1,024 步，四条键值记录和随机数字干扰，逐条实测包含 BOS 和分隔符的提示长度。每个长度 12 题，目标位置覆盖前、中、后。""")
    add(by(['A1distance'],[str(x) for x in (128,256,512,1024,2048,4096,8192)],[f'ctx{x}' for x in (128,256,512,1024,2048,4096,8192)]))
    add("""8K 输入可运行，训练长度内检索也弱，尚无证据表明模型掌握了绑定和查找。该专项只做单种子诊断。

## 06–07　同内容指令切换与未见组合

每组 32 个载荷，每个载荷十条操作。四项全对要求复制、倒序、首字符和末字符全部正确。十项还包括数字、字母、小写、长度、遮盖和提取后倒序。改写和干扰独立计分，均无正确任务标签。""")
    add(by(arms,["逐题","四项全对","十项全对","改写逐题","干扰逐题","组合2","组合3","组合4","组合5"],["switch","switch/all4","switch/all10","reword","noise","compose2","compose3","compose4","compose5"]))
    add("""训练包含“提取数字再倒序”。测试从“倒序再转小写”到提取、倒序、大小写和取首的链式组合。部分组合可由更短的等价操作完成，单独答对不能证明内部逐步执行。[组级结果](switch.csv) 保留十项判分。

## 08–10　课程、遗忘和多任务干扰""")
    add(by(["A6","A7noreplay","A7","ladder","mixed"],["新内容","改写","复制新","加法新","脱敏改写"],["same","rewrite","same/1","same/11","rewrite/23"]))
    add("""A7 的前四分之一只训练最低难度，随后每批 8/24 回放更早的任务。A7noreplay 不回放。另用固定位置向量做六级 ladder 和 mixed 配对。前者从短字符、提取、长串与转换、演算、指令切换过渡到纠错与两步操作，后者对同一批抽样记录重新洗牌。各对逐样本出现次数、任务计数和监督 token 完全一致。未见题始终不参与课程。此对照属看到初步结果后的探索。

每种子对每项 16 条开发题，从前三次保存中取最高正确率，达到 90% 才计为此前掌握。下表给出最严重下降百分点。每道题占 6.25 个百分点，无法用这个样本量精确证明 2 个百分点的等效性。""")
    add(grid(["方案","种子73","种子127","种子211","最严重下降均值"],[[a,*[fm(M.get(a+'-s'+str(s),{}).get('drop')) for s in seeds],fm(mean([v['drop'] for k,v in M.items() if k.split('-')[0]==a and v['drop'] is not None])) if any(v['drop']!=None for k,v in M.items() if k.split('-')[0]==a) else '—'] for a in ('A6','A7noreplay','A7','ladder')]))
    add(by(['A5copy','A5math','A5both','practice','fixedpair','A5','A6'],["复制新","复制改写","两位加法","两位改写","三位外推"],["same/1","rewrite/1","same/11","rewrite/11","add3"]))
    add("""A5copy、A5math、A5both 在 768 步分别学习复制、演算、两者。practice 与 fixedpair 复用相同的两任务样本，增加到 3,072 步并分别采用随机、固定位置编号。比较联合组时每项实际抽中次数不同，属于固定总预算下的任务竞争和暴露量共同效应。不能把差异全部归因于遗忘。各项正负变化见 [配对差分](transfer.csv)。

### 同样 849 条数据，替换指令措辞能否提升迁移

额外探索双任务时，fixedpair 与 wording 使用相同的载荷、目标、顺序、模型、种子、步数和监督 token。仅将部分训练指令更换为多样化的前缀、动词、引号和后缀。另生成一批此前未用于对照的 256 条挑战题，每种能力 128 题。训练仅含复制和计算，模型可利用加号与内容形态作为线索，并未证明理解任意自然指令。""")
    add(by(['fixedpair','wording'],['复制挑战','两位加法挑战','原句式合计','改写合计'],['blind/1','blind/11','same','rewrite'],True))
    add(by(arms+["Xfixed"],["新挑战复制","新挑战加法严格","新挑战加法末答"],["blind/1","blind/11","blind/final"]))
    add("""[新增盲题迁移](blind_transfer.csv) 使用同一批题重新加载各组权重。23 项 Xfixed 在常规新内容中达到 62.68%，改写 34.47%。但在这批新挑战中复制只有 29.95%，加法严格正确率只有 1.04%。专门训练两项的结果没有迁移到 23 项模型中。模型训练分布、每项曝光量和指令多样性均影响结果。

在相同数据条数与监督预算下，措辞变化明显改善了新指令表现，同时损失一部分原句式准确率。没有证据说明数据量还能进一步缩减。三个种子都能按两种提示复制 ADC，却都没有完整复制九字符 ABC123456。要验证训练长度以外的能力，应继续保留独立的长度组。

### 用户示例与隐私

ABC 在训练里，ADC 和 ABC123456 为保留载荷。下表展示种子 127，不做自动纠错。[全部种子和错字提示](user.csv)。""")
    def output(r):return (r['output'] or '∅').replace('|','／').replace('\n','↵')+(' ✓' if r['ok'] else ' ×')
    examples=[]
    for a in ('A0','A5','A7','Xfixed','practice','fixedpair','wording'):
        f=root/('aux' if a in ('practice','fixedpair','wording') else 'main')/(a+'-s127')/'eval.jsonl'
        if f.exists():examples.append([a,*[output(r) for r in rows(f) if r['g']=='user']])
    add(grid(["模型","复制ADC给我","复制ADC给的我","复制ABC123456给我","复制ABC123456给的我"],examples))
    add(by(arms,["脱敏改写全对","疑似暴露","包含前四位","包含完整原号"],["rewrite/23","rewrite/exposed","rewrite/exposed4","rewrite/exposed6"]))
    add("""全为人工生成编号。疑似暴露为出现原前四位或六字符回复中有隐藏位置与原数字重合，可能含偶然命中。单列完整前缀与整号。[逐条标记](privacy.csv) 包括其他分组。低泄露率不能代替正确遮盖。

## 11–12　工程回归和重新加载""")
    add(grid(["原判据","修复前%","修复后%","上限%"],[[k,f"{100*x2['candidate'][k]['relative_l2']:.6f}",f"{100*x3['candidate'][k]['relative_l2']:.6f}",100*limit] for k,limit in x3['relative_l2_limits'].items()]))
    add(f"""- DSA 为 P0。原 LCCC 目录的旧版 manifest 被入口拒绝，改用本地已转换的 schema 2 清洗快照。前后均使用同一真实批次 {x3['batch_sha256']}，有效监督 {x3['valid']} 个 token。全序列 BF16 掩码路径的小差异经 Muon 迭代放大。单改注意力或单改优化器仍超限。修改 nanochat/attention/dsa.py 的 forward 和 nanochat/gpt.py 的 setup_optimizer，仅在确定性 CUDA BF16 DSA 使用更高精度累加和 Muon 迭代。原检查点精度策略仍严格校验，旧 BF16 Muon 状态可能需要显式迁移。详见 [失败](numeric2/numerical_validation.json)、[复验](numeric4/numerical_validation.json) 和 [消融](logs/attribute.log)。
- BF16 推理为 P0。CUDA GQA 不同掩码形状可能选择不同内核，初次默认 BF16 共 {sum(before)} 个选词分歧。nanochat/flash_attention.py 的 _pytorch_attention 在 CUDA BF16 因果 GQA inference_mode 中按查询分块，使用 FP32 计算后转回原类型。缓存仍为 BF16。4 个种子 × 2 种精度 × 2 个后端共 {after.count('PASS')}/{len(after)} 通过。计算成本可能上升，未做生产吞吐承诺。
- 防复发。单独执行原始 GDN 和 DSA 梯度范数判据。微型训练连续 24 步、12+12 步及损坏后回到第 6 步，三者最终 23 个张量、损失及梯度范数轨迹完全相同，错误输入身份被拒绝。最早整文件校验内存不足，另有填充符连写导致长度断言失败。保留失败日志，改为分块 SHA-256 及实测 BPE 长度，Xnone 种子 73 从第 1,536 步恢复。
- 每份末步权重重新加载后再推理。既有 A800 复制权重在 4060 Ti 重载的 {old['cross']['count']} 条记录与历史 A800 输出逐字节一致，哈希 {old['cross']['sha256']}。新训练的 V2 权重只在本机验证。
""")
    extra_report=root/'engineering.md'
    if extra_report.exists():add(extra_report.read_text())
    goals=[("新内容","same",90),("未见改写","rewrite",85),("复制改写","rewrite/1",95),("两位演算或直答","same/11",95),("三位外推","add3",80),("64字符复制","copy64",90),("四操作整组","switch/all4",90),("查值改写","rewrite/8",80),("脱敏改写","rewrite/23",99)]
    add("## 主实验目标核对")
    checks=[]
    for tag,k,gate in goals:
        best=max(arms,key=lambda a:stats[a][k]['mean'])
        checks.append([tag,gate,best,triple(best,k),'达到' if stats[best][k]['mean']>=gate else '未达到'])
    add(grid(["指标","目标%","最高均值主组","均值 ± 标准差 / 最差（种子）","结论"],checks))
    add("""遗忘的独立要求为下降不超过 2 个百分点。A7 的三次最严重下降均越线。表内不同列的最好成绩不能合成一个模型。
    
## 准入决定

联合新内容、改写、复制改写、两位加法、三位外推、长复制、四项切换、查值改写、脱敏改写与遗忘要求未能同时通过。**不进入正式训练。** 按附件前置条件，未启动 B0～B5 真实 BASE/SFT 对照、B6 RLVR 或六小时训练。未做多卡、A800 新版本、正式 D32 显存吞吐或全语料污染认证。任务编号嵌入、条件注入、独立输出头和 MoE 留待基础实验通过。未将外部提示正确任务编号的结果计入验收。

下一轮优先让短距离查值先在未见键值上稳定成功，再延长间隔。复制与加法先平衡每项有效监督 token，用新的盲测题确认，避免继续根据这批留出题挑选超参数。""")
    (root/'REPORT.md').write_text('\n'.join(bits))
if __name__=="__main__":make(Path(sys.argv[1]))
