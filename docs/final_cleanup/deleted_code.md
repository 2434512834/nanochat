# 表一　删除与替换

以保留并发文件的 control 与交付版比较。按 git diff --no-index --numstat 统计删除行，含重排、替换和空行，不能把每行都解释成死代码。代码、调用点和校验和见 [逐文件清单](../../outputs/final_cleanup/inventory.json)。

|文件|函数或模块|删除原因|依赖核对|删行|验证|
|---|---|---|---|---:|---|
|muon_gdn_ab.py|整份旧 GDN 探针|在已拆分函数上执行源码替换，三处只有一处能命中|两份 LCCC 读取函数用真实 valid 样本调用过。脚本没有注册、导出或加载入口，旧 CSV 保留|89|[插桩复核](../../outputs/final_cleanup/probes.txt)，原测试 test_muon_gdn|
|muon_local_ab.py|整份旧倍率探针|读取函数源码后断言已不存在的表达式，无法执行原实验|同上，未见启动器、训练计划或导入依赖。历史行为由原 Git 版本和 CSV 留档|69|新优化器、数值参考及 D32 实测|
|data/cli.py、nanochat/training_generation.py|_positive_int、positive_int|两份参数校验改用 nanochat.validation，保留原导入名|argparse type、参数错误及入口|7+8|数据工具与生成回归|
|eval/fixed_scoring.py、nanochat/reasoning/verifier.py|局部 unique|两个 JSON object_pairs_hook 相同，改用 unique_keys|局部函数不序列化，嵌套重复键仍拒绝|7+7|固定评测与推理回归|
|scripts/fp8_numerics.py、scripts/optimization_preflight_worker.py|_write_report|合并为 probe_report.write_report，避免两个进程争用固定 .tmp|两处调用保留别名和拒绝非有限数的契约|9+7|探针、并发写入与回归|
|data/zh_skills/core.py、evaluate.py、free.py|摘要、读写、筛题|迁移公共 I/O，删除读取带答案 router 筛题的路径|检查导入、公开字段、题号、文件摘要和生成记录|8+17+7|独立公开题面推理，中文专项|
|data/zh_skills/intent.py、run.py|意图 GPT 构造|训练与预测调用同一构造器|严格加载，保留词表、层数、形状、执行器|13+13|重新训练、推理及工具复核|
|data/data_auditor/audit.py、experiments/text_skills/agent/test_agent.py、experiments/text_skills/control/test_control.py|未用导入|移除 RULES、training_row、json、SimpleNamespace 的未用绑定|保留原模块、注册流程和测试函数|1+1+2|目录外回归|
|nanochat/gpu_profiles/detect.py、moe.py|normalize、configure|卡名一次规范化，稠密模型不遍历专家，关闭分组时不建探针|保留显式错误，覆盖无 modules 的模型及兼容专家|1+6|GPU 必选项、A800 运行报告|
|nanochat/gpu_profiles/ampere_sm80.py、runs/ampere_base.sh|默认开关|替换原来默认开启的四个开关及多卡 CE 强制开启|保留显式 opt-in、卡型、SM、显存和通信约束|3+1|两卡生成计划、参数解析、D32|
|nanochat/checkpoint_manager.py|find_last_step|使用已验证的元数据排除失败 ID|显式步加载、resume 及标记发布分别检查|1|两份实物与自动选优测试|

上述源码口径合计删 277 行、增 230 行，净减 47 行，包含两个实验测试文件的导入整理。另有 tests/test_gpu_required.py 替换 3 行旧默认值断言。新测试和诊断脚本单独计数。未删除 Muon、CUDA 或 Triton 计算内核。没有证据证明分块和融合 CE 在全部可用场景只有负收益。

## 表四　规模

|指标|任务开始|纳入同期改动的对照|清理后|
|---|---:|---:|---:|
|Python 文件|866|867|874|
|Shell 文件|17|17|18|
|Python 物理行|127669|127976|128498|
|Shell 物理行|1486|1486|1499|
|合计|129155|129462|129997|
|重复函数组，去函数名和文档串后 AST 相同且至少 4 行|7|7|3|
|静态未引用的长参数目标名|0|0|0|
|本轮证实失效的实验入口|2|2|0|

统计纳入受审源码、测试和 docs 下的验证脚本，排除 outputs、二进制、虚拟环境和缓存。三组剩余重复为两个不同基准闭包和两组独立测试桩。选项名存在引用仅作初筛，无法证明每种组合都生效。计数不覆盖仓外用户自有脚本。

## 24 类排查结论

1–5　现生产 Muon 已由准备、缩放、回写共用，旧不准确实现只作历史对照。卡名和 SM80 策略集中管理。A100.sh 与 A800.sh 在开始前已删除，不重复计功。

6–9　意图初始化、JSON 严格解析和数值参数已复用。BASE、阶段训练和旧 post_train 的相位、预热和余弦端点契约不同，保留各自调度。两套独立数学参考不合并。

10–14　清掉两个不再工作的顶层实验。GPU 旧环境变量在 BASE 不控制新开关，保留其它入口使用和显式报错。未证实存在可无条件移除的算子、不可达生产分支或 CLI 选项。关闭专家分支不分配探针。

15–19　复核 AST、导入、属性、别名、注册、字符串、命令行、Shell、配置、断点元数据及测试引用。HTTP do_POST、令牌器公共方法、FP8 enable、GPT 重导出、FLA 实际符号导入、图捕获的闭包变量均有兼容或动态调用价值。首次试删 stage_prefetch.Supervised 导致 SFT 导入失败，原样恢复。保留失败日志，不把恢复计为删除。

20–24　公共入口和 GPU 文档按新默认值维护。历史报告内旧命令记录当时执行过程，不重写历史。当前单卡使用 bash runs/ampere.sh a800 --plan --no-teacher，多卡另见 runs/ampere_base.sh。统计脚本保留口径差异，合并重复报告输出。旧权重兼容路径保留。

最后并发到达的分词器、加载器及相关测试又增加 32 行。最终 874 个 Python 文件、128530 行，18 个 Shell 文件、1499 行，共 130029 行。此差额不计入本轮删除或新增。
