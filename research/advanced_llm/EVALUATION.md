# 可重复评测与外部模型对照

[固定题包](benchmarks/questions.json) 包含固定历史的中文 15 题、网页 16 题、26 个推理问题的三种提问方式，共 109 个请求，不包含评分标签。消息中有作为输入的文章、草稿和既定历史。相同问题的不同表述和模式不能当作独立样本。另有 12K 位置任务，由本地 tokenizer 生成定长序列，不并入外部题包。

```bash
python -m advanced_llm.comparison --out outputs/prompts-new.json
python -m advanced_llm.comparison --local outputs/advanced_llm_v1/A9_extended --submission answers.json --out outputs/paired-new.json
```

第一条离线导出。第二条用于已有且获准使用的外部响应。输入 JSON 对象包含题包的 protocol_sha256、非空 model_version、带时区的 generated_at 和 answers 数组，每项有 suite、id、prediction、stop。stop 为 end、budget 或 error。调用方按题包的 512 token、温度零、无工具和 seed 781 生成，只给消息。外部服务不支持同一策略或模型版本不明时应另列非等价观察。不同词表上的 512 token 不等于相同计算量。评测器可检查记录和重算判分，无法从答案验证外部服务内部如何采样。

[比较工具](../../advanced_llm/comparison.py) 校验本地完整性、协议身份及请求唯一性。拒绝未知题或重复题。缺答和报错计失败，缺项组不输出差值。完整组的差值是外部正确率减本地正确率，单位百分点。每题保留原文、停止原因和结果。最初将 A9 本地实答送入相同判分器做自一致校验，109 条均重算一致，无任何外部发送。GPT 与 Claude 实答尚缺，**差距未知**。

[判分边界](../../advanced_llm/evaluation.py) 包括固定规则中文、网页结论和逐事实引文、推理结果和步骤、长题严格匹配。人工抽查发现 A9 直答反复给出同一数值，推导出现加非零量后数值不变，网页输出重复 JSON 片段。未进行多人盲评。规则化任务不能代表自由摘要、风格、知识或规划能力。

|待测方向|当前证据|推进条件|
|---|---|---|
|中文、对话、指令、多语言|固定中文小集，上一轮另有多轮题|C-Eval、CMMLU 与中文写作，独立语言和主题切片|
|数学、推理、常识|可核算受控题与过程审计|GSM8K、MATH、GPQA、BBH、ARC、MMLU-Pro，按许可准备并排查污染|
|代码、工具、规划|受控代码阅读和有限规划|HumanEval、MBPP、LiveCodeBench、真实工具轨迹，隔离执行和版本冻结|
|文章、多来源、知识|固定事实和引文任务|人工双盲摘要、来源覆盖率、无据陈述率、矛盾与未知处理|
|长上下文|单针、双针、跨段关联|LongBench、RULER、多文档实体跟踪和分段困惑度|

以上标准套件未在本轮统一跑完，不能把空缺记作零分或通过。对可变版本需锁定题包、标准答案、判分器和运行参数，公开示例只用于开发，不参与最终晋级。

## 后续独立实测

完成本地自校验后，使用已缓存的 [Qwen3-0.6B 快照](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) 作为第二个模型。以下为外部架构在本机的离线推理。训练量与权重来源不同，属于行为对照，不能用于架构消融。Qwen4 的本地下载记录只有 5/33 分片通过核对，未做完整教师推理。

|任务|本地 A9 延长训练|Qwen3-0.6B|备注|
|---|---:|---:|---|
|固定中文|0/15|6/15|差 40 个百分点|
|直答|0/26|2/26|差约 7.69 个百分点|
|分步|0/26|0/26|按验证过的过程、答案和格式合计|
|结构化|0/26|0/26|对照有一个最终答案被识别为正确，完整标准未通过|
|网页|0/16|0/16|对照 1 题用尽预算，A9 15 题用尽预算|

[逐题输出](benchmarks/qwen3_answers.json) 与 [逐题评分](benchmarks/qwen3_comparison.json) 均保留。复查四道固定中文算术，Qwen3 给出的数值均正确，但带算式或说明，四题均未按要求只输出数字，故固定规则均判失败。此分数同时反映格式遵从，不能据此认定其算术全错。过程验证器也不等价于开放式自然语言推理判定。应在下一版独立增加内容和格式的分项报告，保持本版规则不变。

[生成器](../../advanced_llm/local_reference.py) 只读无标签题包，禁网络、禁远程代码，使用本机 Transformers 4.57.6、BF16、SDPA、原生模板关闭思考、左填充、批量 24。最初发现配置对象默认值被模型的采样默认值取代，首轮在 24 题后终止且未归档分数。新进程禁用默认覆盖、显式贪心并逐批确认 CUDA RNG 未改变。相同题面和预算，不同 tokenizer 及模型原生模板。以下路径分别使用预装该快照的独立解释器与项目环境，输出需为新路径。

```bash
b=research/advanced_llm/benchmarks
HF_HUB_OFFLINE=1 ~/.local/share/qwen3-fixed/qvenv/bin/python -m advanced_llm.local_reference "$b/questions.json" outputs/reference-new.json --batch 24
python -m advanced_llm.comparison --local outputs/advanced_llm_v1/A9_extended --submission outputs/reference-new.json --out outputs/paired-reference-new.json
```
