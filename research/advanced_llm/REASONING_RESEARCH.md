# 中文推理训练与评测

## 修改前记录

主调度已确认 advanced-llm 基准 f0e815c，保留 78 项改动、2 项删除、105 项未跟踪，暂存区为空。本子任务不再查询版本库。WSL Linux x86_64，Python 3.12.3、torch 2.9.1+cu128、pyarrow 21.0.0、tiktoken 0.11.0，禁用 GPU。已阅读 AGENTS、审计规范，参考 CALL_CHAIN_AUDIT、MODEL_BYPASS_AUDIT、NON_LLM_CODE_INVENTORY、TEST_REPORT 和优化审阅。已复核源码。

|本地基线|SHA256|
|---|---|
|nanochat/reasoning/protocol.py|8b4f0f77c85ee8cc5483aff2920594e7342d00be66fe5e368e7e88c1e80e4f72|
|nanochat/reasoning/scaling.py|89a582b9bddfaef6d89f5c70c43713587c3eae7eb374eba07bc23df976fbc143|
|scripts/chat_sft.py|1bc4b49639cb8b7f468fcdd34a02ff125c2727825743ec93cc8769502778d9e5|

已确认原协议支持 chat/direct/steps，steps 可省略计划和校验。原 data.reasoning_corpus 的强校验绑定已有任务，无法直接表示新任务证据。拟保持原协议与强校验完整，新增独立三模式中文监督与任务验证器，复用现有对话训练和协议解析。待证假设是多种格式训练可能改善可读性，是否提高正确率必须用留出题独立判定。

预期文件限于 advanced_llm/reason*.py、tests/test_advanced_reason*.py、本文与 reasoning/ 下实验记录。调用链为自建授权合成题与证据 → 逐步核验、去重和分集 → 问答 turns Parquet → scripts.chat_sft 的 LCCC、完整对话打包、GPT、优化器与检查点 → build_model 和 Engine.generate_steps → 生成完成后再做 parse_completion 和逐题评分。另供独立架构调用同一提示与评分 API。禁止把教师答案、评分反馈或测试训练记录交给解码器。

P0 风险是用标准答案回填、截断成功、错误过程被监督。P1 风险是题目跨集、训练推理模板漂移、不同预算冒充等价、空监督更新、误写已有权重。P2 风险是格式过严低估等价推导、短模板过拟合、个别样本过长。计划测试三模式互斥、失败过程和错误答案拆分、空值/异常/上下文/截断、隔离和泄漏检测、纠错不读答案、预算与种子、完全记录失败。实跑独立临时目录的 CPU FP32 SDPA 训练，核验有效监督数、梯度、参数变化、优化器、检查点重载和同题同预算生成。脚本默认拒绝复写历史产物。本次不改变稳定模型、CUDA Stream、KV 内核、分布式与优化器，相关全量验收不从 CPU 推断。

五次 SFT 后扩大验证范围。留出题出现答案碰巧正确但两条证据均错，拟新增 reason_stages.py 将自建训练、开发集分别导出为 scripts.reward_train 的前缀与结果标签、stage_train 的 DPO/蒸馏/RLVR 输入。训练入口仍走原始训练循环。错误过程只作负例。拒绝测试输入，按分集验证，实测奖励头、短步训练更新、无奖励差异拦截和独立留出评测。禁止用留出失败案例制作训练负例。

## 实际变更与边界

新增 [reasoning.py](../../advanced_llm/reasoning.py) 的 cases、prompt、target、score、audit。签名供独立模型共用。模型只收明文问题与格式指令。直答只监督结果，分步要求两条等式或两条有向关系和最终结果，结构化额外监督可见拆解及逆算或逆向路径校验。沿用现有标题和顺序。结果、每个步骤、校验、格式和综合成功分开记录。直答的过程指标为 null。当前采用规范证据精确匹配，等价但重排的证明可能被低估。步骤正确且最终数字错误也不得综合通过。

[reason_run.py](../../advanced_llm/reason_run.py) 构建训练集专用 BPE 和随机初始化 Dense GPT，使用原 scripts.chat_sft 的普通双轮 turns 接口、分段隔离和位置重置，预先核对监督掩码、整题长度和推理前缀。三种格式进入可学习的输出序列。拒绝多进程环境和已存在目录。环境变量禁用编译，子进程只替换本地版本号采集函数，训练循环未改。使用普通 token CE，未引入分段加权。此独立实验从随机初值开始，未使用已有大模型权重。

[reason_eval.py](../../advanced_llm/reason_eval.py) 先生成所有候选再对候选评分。题库预检会计算并验证合成标签，解码回调仅接收字符串、预算和种子。同题固定贪心、单样本、关闭工具，未生成完整 EOS、特殊控制字符、长度中止或上下文不足均保留并计失败。每条最多 64 个生成 token，含 EOS。双遍纠错将半数预算留给第一稿，未用额度转给第二稿，第二次只看原问题和实际草稿，最终一律取第二稿。此预算不含重新编码提示词的代价。

[reason_chat.py](../../advanced_llm/reason_chat.py) 为任意输入提供 respond。默认 direct，enabled=False 时拒绝非直答策略，支持 verification、self_correction、max_thinking_tokens。算式验证器只检查有界整数算式内部一致、前后衔接、最终输出和逆算，不执行任意代码，不替模型解题。关系链缺少独立题库时返回 unverifiable。错误或截断原文在 attempts 中。运行上限受模型上下文约束，未声称此 256 窗口模型满足 4096 步思考。

## 数据与隔离

[训练](reasoning/train.jsonl)、[开发](reasoning/dev.jsonl)、[测试](reasoning/test.jsonl) 分别 156、26、26 题。每条有题目、答案、步骤、验证式、任务、难度、来源、质量与核验标志。原创受控模板覆盖数学、数值逻辑、传递性、代码阅读、时钟常识、多跳、跨段查询、因果、规划、抽取、反事实、结构化读取和纠错。乘加等式由独立操作符重算，图任务从题面按边遍历。训练前拒绝质量非 1、拆解或校验错误、答案或步骤错误、跨集实例与重复题。质量分是二值规则，不代表人工质量评级。

各任务实例 1–12 训练，13–14 开发，15–16 留出。留出变化包括新数值和提示前缀，图题还改变边序。按 NFKC、小写折叠和去空白后的题目做字符三元组集合 Jaccard，对每题取训练集最大值。开发 12/26、测试 2/26 达 0.70，测试范围 0.429–0.805。精确题目无重叠，模板刻意共用。只能检验同类题实例迁移，不代表全新题型或跨语料泛化。跨段题用重复干扰句，远不到长上下文能力验收。未运行 GSM8K、MATH、GPQA、BBH、ARC、MMLU-Pro，未请外部人工复核。

## 对照结果

2026-12-23 UTC，WSL CPU 单线程、FP32、SDPA、深度 2、宽 64、2 个查询头和 1 个 KV 头、FFN 128、词表 1024、种子 42。五个试验初始参数 SHA 前缀 01e7711789，分词器 SHA 前缀 60fe664269。每组 240 步，批 2 × 256，标称输入 122880。实际非填充、监督量和样本遍数存在差异，不作等监督量或架构速度结论。学习率、完整模型配置、独立 checkpoint ID、时间、数据和源码 SHA 记录在各 summary.json。

|训练条件|有效监督 token|首末 CE|每十步梯度范数范围|参数变化 L2|更新秒|有效 token/s|留出 78 次生成秒|
|---|---:|---|---|---:|---:|---:|---:|
|[直答](reasoning/direct/summary.json)|10704|6.9357 → 0.0076|0.019–10.568|115.989|4.675|2290|0.168|
|[分步](reasoning/reasoning/summary.json)|38952|6.9319 → 0.0777|0.081–3.832|119.844|4.433|8788|0.826|
|[结构化](reasoning/structured_reasoning/summary.json)|47443|6.9318 → 0.0391|0.074–2.183|126.334|4.797|9890|1.567|
|[三模式](reasoning/mixed/summary.json)|41826|6.9314 → 0.0904|0.380–1.645|132.123|4.446|9407|0.811|
|[三模式加双遍](reasoning/correction/summary.json)|41826|6.9314 → 0.0904|0.380–1.645|132.123|5.257|7956|1.172|

每个模型均测全部三种模式，每个单元依次为 direct、reasoning、structured_reasoning 的题数，分母均为 26。训练内固定取各任务前两题，对照集独立保留为 controls.jsonl。

|训练条件与完整留出记录|训练内综合通过|留出格式合规|留出最终结果正确|留出综合通过|
|---|---|---|---|---|
|[直答](reasoning/direct/predictions.jsonl)|26 / 0 / 0|26 / 0 / 0|1 / 0 / 0|1 / 0 / 0|
|[分步](reasoning/reasoning/predictions.jsonl)|0 / 26 / 0|0 / 26 / 0|0 / 1 / 0|0 / 0 / 0|
|[结构化](reasoning/structured_reasoning/predictions.jsonl)|0 / 0 / 22|0 / 0 / 26|0 / 0 / 0|0 / 0 / 0|
|[三模式](reasoning/mixed/predictions.jsonl)|13 / 19 / 18|26 / 26 / 26|0 / 0 / 0|0 / 0 / 0|
|[三模式加双遍](reasoning/correction/predictions.jsonl)|6 / 0 / 0|26 / 0 / 0|0 / 0 / 0|0 / 0 / 0|

三模式平均用量 3.00、21.62、36.88 token，模型学到了格式和部分训练集规律。人工抽检候选仍有关键失败。分步模型在 transitivity.16 猜对选手 17，却断言自己早于自己，两步证据均无效。混合模型在 math.16 的结构化输出错误计算 18×3，逆算与自己的错误结果也不一致。双遍版本的首稿在 32 token 截断，次稿变为单个数字。仅直答在 multi_hop.15 命中梨村，不能据此推断学会了关系组合。不得根据这批留出结果继续挑选超参后仍称盲测。

## 追加独立探针

[reason_stages.py](../../advanced_llm/reason_stages.py) 仅导出训练和开发输入。过程负例交换步骤，保持最终结果，结果负例使用相邻错误值或起点实体。分步样本重验后产生偏好对。拒绝采样仅取三模式训练对照的实际贪心输出，重新校验证据与 EOS 后收录 50/78，未读取留出候选。属于单候选过滤基线。各阶段从同一混合模型独立出发。见[输入哈希](reasoning/post/manifest.json)、[训练事件与评测](reasoning/post/results.json)。

|方法|独立探针|结果与限制|
|---|---|---|
|过程奖励|冻结特征，624 个前缀训练样本，20 轮|最佳开发准确 46.15%，线性头范数 0.080，低于一半|
|结果奖励|冻结特征，312 个直答样本，20 轮|最佳开发准确 57.69%，线性头范数 0.113|
|[DPO](reasoning/post/dpo.jsonl)|156 对，3 步|开发偏好 50% → 61.54%，参数变化 0.004028|
|[拒绝采样后 SFT](reasoning/post/reject.jsonl)|重验通过样本做响应 CE，3 步|开发 CE 1.73076 → 1.73126，变化 0.004582|
|[在策略蒸馏](reasoning/post/kd.jsonl)|教师为仅分步实训模型，学生采样比例与软权重均 1，3 步|开发目标 1.11030 → 1.10929，变化 0.004760|
|[RLVR](reasoning/post/center.jsonl)|精确直答，组均值中心化，3 步|开发验证正确率保持 0，变化 0.003729|
|[GRPO](reasoning/post/grpo.jsonl)|同上改用组标准化，单次在策略更新，3 步|开发验证正确率保持 0，变化 0.003737|

各 RL 试验每步采 12 组，每组 4 个回答，16 token，三个更新中有奖励差异的组分别为 6、9、4。原训练器拒绝全零信号，未另做无差异组故障注入。五个改变模型的探针重载后按同一 64 token 贪心策略各跑 78 个留出回答，全部未通过。两个奖励头只测开发，未接入在线决策。没有证据表明这些短训练提高了泛化。

## 公开依据与本地差距

- Hunter Lightman 等 2023 年 [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) 与 [OpenAI 的公开研究说明](https://openai.com/index/improving-mathematical-reasoning-with-process-supervision/) 对比 MATH 的过程和结果监督。本地只用自建规则与小型线性头，负例窄，不能迁移论文收益。
- Xuezhi Wang 等 [Self-Consistency](https://arxiv.org/abs/2203.11171) 于 2022 年提交、ICLR 2023 发表，使用多样候选的答案一致性。当前实测为单样本及固定预算双遍修正，未把双遍当投票。后续可用 nanochat.reasoning.scaling.search 单独测试一致性及 Best-of-N，必须计入全部候选与重编码成本。
- [DeepSeek-R1 公开模型卡](https://huggingface.co/deepseek-ai/DeepSeek-R1) 可作大规模强化学习与蒸馏的参考，未导入其权重、轨迹或假定完整训练配方。[Hugging Face TRL 的 GRPOTrainer 源码](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py) 在组归一化前将无法评分的样本隔离。此处沿用本仓精确验证器，未复制外部源码。GPT、Claude 内部方案未知，未测 PPO、工具推理、开放域长推导。

## 复现

在仓库根目录用已安装依赖的 WSL 环境运行。所有训练产物在新建临时目录，仓库仅保存 JSON 与 JSONL 记录。每个阶段独立，不将实验权重写入稳定目录。

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
p=$(mktemp -d /tmp/reasonexp.XXXXXXXX)
for arm in direct mixed reasoning structured_reasoning; do
  python -m advanced_llm.reason_run --run-dir "$p/r1_$arm" --steps 240 --arm "$arm"
done
python -m advanced_llm.reason_run --run-dir "$p/r1_correction" --steps 240 --arm mixed --self-correction
e=$p/export; src=$p/r1_mixed/chatsft_checkpoints/reason; teacher=$p/r1_reasoning/chatsft_checkpoints/reason; export NANOCHAT_BASE_DIR=$p TORCH_COMPILE_DISABLE=1 NANOCHAT_DTYPE=float32 NANOCHAT_OFFLINE=1; python -B -m advanced_llm.reason_stages --output "$e" --controls "$p/r1_mixed/controls.jsonl" || exit 1
for key in outcome process dpo reject kd center grpo; do
 mode=$key; add=""; prog=scripts.reward_train
 case "$key" in
  outcome|process) add="--kind $key --epochs 20 --output $p/$key.pt";;
  dpo) prog=scripts.chat_dpo;;
  reject) mode=distill; prog=scripts.distill_train;;
  kd) mode=distill; prog=scripts.distill_train; add="--teacher-dir $teacher --teacher-step 240 --on-policy-fraction 1 --soft-weight 1";;
  center|grpo) mode=rlvr; prog=scripts.rlvr_train; add="--advantage $key --accumulation-steps 12 --group-size 4 --reply-budget 16 --verifier exact";;
 esac
 if [ "$prog" != scripts.reward_train ]; then add="$add --output-dir $p/$key --steps 3 --attention-backend sdpa --cuda-graph off"; fi
 train=$e/$mode.train.jsonl; if [ "$key" = reject ]; then train=$e/rejection.train.jsonl; fi
 python -B -m $prog --source-dir $src --source-step 240 --train $train --validation $e/$mode.dev.jsonl --device cpu $add > $p/post$key.log 2>&1
done
python -m advanced_llm.reason_post_eval "$p"
python -m advanced_llm.reason_chat --checkpoint-dir "$src" --step 240 --mode structured_reasoning --question "有3盒球，每盒3个，送掉2个。还剩几个？"
python -B -m pytest -q -p no:cacheprovider tests/test_advanced_reasoning.py tests/test_reasoning_{corpus,protocol,loop,run}.py
```

## 审计结论

|风险|覆盖与结果|
|---|---|
|A CUDA 生命周期、H 多卡|仅单线程 CPU，未改变相关逻辑，未验证 CUDA、NCCL|
|B 数值、C 训练|五组 1200 个主对照更新均有有限损失和正监督量，梯度每 10 步采样非零有限，模型参数变化，重载检查 22 个优化器状态张量有限。未逐项对照全量梯度|
|D 生成、E KV|真实 Engine、显式预算、非法计费和长度中止回归通过，未改 KV 内核，未复测 GPU 分块|
|F 检查点|核验加载模型、优化器及分词器，混合与纠错两次独立训练终值指纹相同。新增包装器仅支持全新训练，不宣称中断续跑或跨环境确定性|
|G 数据|门禁、非法质量、虚假监督、重复与跨集候选、题目与归档复评分通过，近似题型重叠如上|
|I 性能|固定配置单次 CPU 计量，未测峰值显存、利用率或统计显著性，不据此选择模型|

定向测试 47 通过，0 失败，0 跳过，耗时 14.59 秒。聊天 CLI 在训练内例题真实生成 31 token，返回 7 和 consistent。P1 新发现为仅看结果会误收错误过程，通过逐步证据和监督门禁拦截。P2 双遍预算造成结构化首稿截断，完整保留并计失败，维持默认关闭，下一轮须在开发集单独比较更大预算和纠错训练。工程路径 **PASS WITH LIMITATIONS**。泛化能力晋级 **BLOCKED**。
