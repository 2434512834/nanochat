# 可验证的加法自训练实验

本仓库已有整数验算、对话模板、KD、DPO 与检查点验证。本次新增 rsi.controller，把它们接成有限轮次的顺序实验。它只搜索训练样本、训练方法和学习率。模型不能更改代码、评分规则、发布目录或测试集。没有实现 SEAL 的外层 RL、DGM 代码进化、结构搜索或在线改权重。

## 在 WSL 运行

在仓库根目录激活项目环境。选择已训练的聊天模型，指定现有通用保留集和一个不存在的新实验目录。保留集每行是含 text 的 JSON 对象，文本长度应在模型上下文内。不要使用最终测试集。实验目录会存放保留集副本、错题训练数据、候选模型和优化器，按候选数量预留空间。

~~~bash
python -m rsi.controller \
  --source "$NANOCHAT_BASE_DIR/chatsft_checkpoints/student-v1" --source-step 100 \
  --general general-dev.jsonl --output outputs/rsi-001 --device cuda \
  --seed 42 --rounds 2 --count 8 --steps 10 --lr 1e-5 3e-5 \
  --seconds 300 --max-bpb-increase 0.02
~~~

每种方法的每个候选用相同步数和同轮种子，DPO 的计算开销较大。seconds 是整个实验的软上限，在模型加载前、逐题生成、训练样本准备、更新和选优等边界检查。进行中的前向、验证、加载和写盘可能超时。超时或异常会保存状态并退出，不自动恢复。用新目录启动下一次实验。

## 一轮如何决定是否晋级

1. 用固定种子生成两位无进位、两位有进位、三位加法。操作数排序后去重。每个难度各有 count 道训练验证题、count 道选优题，以及每轮 count 道新诊断题。各集合互斥。控制器没有读取最终测试集的入口。既有预训练语料与这些题的重叠仍需另行排查。
2. 模型只接收形如 17+25= 的提示，不使用工具。最多生成 8 个 token，要求正常结束且正文严格等于十进制答案。按贪心错误数选最弱难度，并列优先较简单组。每道错题再采样一次。通过验算的答案标记父模型 ID，否则用 integer_answer 产生监督。两类数据走相同的回答监督训练器，后者属于规则监督。仅对完整、规范且算错的整数生成 DPO 负例。无负例时跳过 DPO，无错题时跳过本轮训练。
3. 在固定开发集上要求 KD 或 DPO 损失严格下降，并限制相对父模型的通用 BPB 增量。DPO 开发负例固定为正确答案加一，只衡量这类对比。进入选优后还必须相对初始模型满足累计 BPB 上限，各难度正确数均不下降且总正确数增加。按总正确数、较低 BPB 排序，同分保留先出现者。不同方法不直接比较损失值。
4. archive.json 的 best 是当前胜者，initial 是原始模型。history 记录每轮父模型、错题统计、尝试参数、SHA256、基线和结果。correct 依次记录三个难度的正确数，每组分母为 count。只通过第一道门禁的权重保留在实验目录，不能据文件存在判定晋级。未通过训练验证的候选仅保留指标和训练数据。要从已有分支继续，可用其 path 和 step 指定新实验源。不会覆盖现有模型。
5. 选优题会被重复使用，不能用来宣称最终泛化水平。冻结胜者后另行开展一次封存测试。小样本正确数仅用于筛选。

## 参考和验证

- [Karpathy autoresearch](https://github.com/karpathy/autoresearch/blob/master/program.md) 提供保留、淘汰和失败记录的思路。这里按训练步数对齐，并设置全局时间上限。
- [魔搭 ms-swift Sampling](https://swift.readthedocs.io/en/v4.1/Instruction/Sample.html) 提供多次生成及结果验证的思路。
- [Hugging Face TRL DPO](https://huggingface.co/docs/trl/dpo_trainer) 提供同一提示下的偏好对和参考策略计算方法。
- [SEAL](https://github.com/Continual-Intelligence/SEAL) 研究模型生成更新材料。本实现使用固定的生成和筛选规则。

~~~bash
OMP_NUM_THREADS=1 python -m pytest -q tests/test_{rsi,post_train,checkpoint_manager,chat_sft_offline,chat_rl_checkpoint,arithmetic_verifier,arithmetic_eval}.py
~~~

test_real_search 在 CPU 上真实训练随机初始化的小 GPT。test_promote_and_inherit 使用受控分数检查成功分支。通过这些测试不能证明模型能力提升。
