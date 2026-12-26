# 表六　回归与验收

历史基线 2707 项通过、4 项跳过。清理前已新增中文 22 项，本次新增 7 项，第一份冻结清理版为 2740 项，后续纳入并发工作增加的 31 项为 2771 项。再后到的分词器批处理新增 5 项由增量批次覆盖。比较基于 JUnit 的 classname 和 name，原用例没有缺失。各行有交集，不能相加。

|范围|结果|说明|
|---|---|---|
|原 547 个用例 ID|547/547|按历史 verified.xml 和 more3.xml 取并集复核。另有[逐项复跑日志](../../outputs/final_cleanup/regression/rerun547.log)|
|清理版主套件|2702 通过、38 跳过|干净隔离目录从头运行，源码前后校验一致|
|合并并发改动后主套件|2733 通过、38 跳过|完整运行 766.34 秒，源码运行前后校验一致|
|离线 Qwen 补测|26/26|本机独立依赖环境，3 步、64 个压力请求|
|FLA 前后向补测|8/8|独立 FLA 环境|
|合并版主测试按 ID 覆盖|2767 通过、4 跳过|仅把上述跳过后实际复跑通过的用例计入|
|最新分词、读取、文档边界、保存与开关等|209/209|另含 5 个新增分词器参数样例，最后到达的源码按影响范围复查|
|中文课程专项|93/93|启用真实文本链测试|
|主目录外|129 + 7 + 5 通过|data、实验、审计测试及 BF16 unittest，和主套件分开记录|
|恢复 SFT 导出、显式冲突和模型资格等复测|18/18|不替代全套|
|数值专项|全部通过|Muon 独立参考 13、D32 预检 13、优化器数值审计 16、梯度策略 35|
|CPU、CUDA、BASE、SFT、断点|通过对应测试|checkpoint_manager 47、BASE 四步恢复 2、SFT 轨迹 2、精度矩阵 2|
|MID、CPT、DPO、RL、RLVR、联合入口|通过对应测试|stage_training 13、chat_rl_entry_smoke 1、joint_control 6、文本课程 1。短任务和入口测试不等同于生产规模的完整串联|
|Shell、配置和硬件选择|通过|launch_text 36、gpu_profiles 12、gpu_required 10，两卡生成计划一致性检查，全部 Shell 语法检查|
|训练完整性|42/42|极小 LR、显式零学习率、梯度与状态有限、奖励和监督、配置重复键及快照、Unicode JSONL|
|纯模型生成|未达标|两份历史 D4 均 0/276，按预期返回非零退出码，保留失败明细|
|工具增强|270/276，复核后 276/276|工具结果单列|

4 个未执行项为 FA3 与 FP16 组合不适用 1 项、缺少适配硬件和缓存内核的 FA3 重载 2 项、未配置 ModelScope LongBench 的 HPRoPE 真实长文 1 项。没有把跳过记成通过。Qwen 和 FLA 复测使用单独环境，属于同名用例的补充证据。

## 失败与回退记录

- 第一次运行出现两个 SFT 失败。原因是误移除跨模块导出的 Supervised，执行到动态导入后才失败。恢复该文件原始内容，保留 [第一次日志](../../outputs/final_cleanup/regression/interrupted.log)。
- 中间运行有 5 个旧配置断言失败。四个断言要求所有卡型默认全开，另一个要求显式关闭分组时隐式相关开关必须报错。按新策略调整为严格检查 SM80 四项关闭、其他卡原默认、显式开启优先、附属默认关闭，以及两种显式矛盾均拒绝。[中间日志](../../outputs/final_cleanup/regression/final.log) 只用于排错。
- 未改数值容差。正式结论取重跑的 clean.xml 和 integrated.xml。后到的加载器、分词器和混合换行整理均按影响范围加测，没有把先前云端快照称作后到改动的性能验收。

## 九类历史问题

|风险|实测范围与限制|
|---|---|
|CUDA 异步与存储生命周期|预取、流复用、图行为和 CUDA 训练用例。未做所有卡型压力试验|
|数值稳定|FP64 参考、BF16/FP32、度量、学习率和非有限保护，常规完整批量另见数值报告|
|训练正确性|CPU/GPU 真实入口、有效监督、梯度、奖励、参数写入和恢复|
|采样与上下文|结束条件、前缀一致、真实空答和最大长度。D4 能力失败|
|注意力与 KV|前后向、缓存、RoPE、FLA。FA3 和长文缺口保留|
|断点完整性|模型、优化器、分词器快照、指纹、回退、显式读取及候选隔离|
|数据和分词器|JSONL、Unicode、文档边界、批次编码及数据游标|
|分布式优化器|双进程异常、通信与状态检查。没有生产多卡 NCCL 验收|
|性能与维护|A800 10 对、D32 两步、静态依赖复核。不能排除小幅退化|

## 复查

[机器汇总](../../outputs/final_cleanup/suite.json) · [原始日志和 JUnit](../../outputs/final_cleanup/regression/) · [最新源码指纹](../../outputs/final_cleanup/final-source.sha256)

```bash
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export NANOCHAT_RUN_SFT_TRAJECTORY=1 NANOCHAT_TEST_TEXT_CHAIN=1
export NANOCHAT_RUN_PRECISION_MATRIX=1 NANOCHAT_RUN_CAMPAIGN_SMOKE=1
python -m pytest -q -ra --tb=short
mapfile -t cases < outputs/final_cleanup/regression/547.list
python -m pytest -q -ra --tb=short "${cases[@]}"
```

在已安装本地项目依赖的 WSL 环境运行。补测需要独立的离线 Qwen 和 FLA 环境，不能只运行默认 pytest 复现这些项目。

另外，固定评分文件只调整两处新增行的换行符后，文本课程、质量路线、能力矩阵 28 项通过。主套件与最后 5 个新增分词器用例合并计为 2772 项不同测试通过、4 项跳过。这是分批验证的覆盖数，单次完整回归为 2733 项通过、38 项跳过。
