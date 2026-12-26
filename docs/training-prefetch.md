# 训练预取与在线采样审计

基线为 main 的 969605f 加本地工作区。审计前已记录工作树、全仓张量与预取调用点，原始副本和最小补丁见实验包。WSL Linux 运行，离线合成数据，未改模型结构、词表、训练目标、精度、优化器或数据隔离。基线的 test_base_to_sft 已使用不同的 train 和 validation 对话，复跑通过。保留该夹具。

## 调用链和分工

|阶段|读取与 CPU 预取|GPU 与公共接口|原有重复及处理|
|---|---|---|---|
|BASE|base_train → dataloader，Linux 进程环和消费者游标|prefetch.prefetch 私有流和 record_stream|保留专用回放及预算，沿用 --prefetch|
|CPT/MID|stage_train.offline_batches，私有 RNG 和采样快照|pair_plan → batches|离线任务复用，有在线决策时按当前步构建|
|SFT|chat_sft_core.training_batches，打包快照|Supervised → batches|mask、文档、区域随批移动，只有消费后提交|
|Reward|reward_train.features → readout.pooled_features|Matrix → batches|串行配对仍可用，批大小独立控制|
|DPO|离线 chosen/rejected 对，动态偏好在决策后准备|pair_plan → batches|沿用现有标签顺序与参考模型逻辑|
|RLVR|stream_groups 生成，simple 路径 backward_group|trajectory_plan → batches|advanced 的 old/ref/各 epoch 现在可共享一次输入|
|Joint/Agent|任务、验证、重试及并发仍归 policy_update|共享 advanced 轨迹路径|保留独立奖励、信用分配与版本边界|
|Replay|Continual.sample 按已接受步和压力采样|Transfer.stage|可提前准备一份 CPU 候选，师生共享，消费核对步、域、样本对象|
|蒸馏|离线输入沿 stage_train，在线候选由当前模型决定|复用已准备的行|保留教师打分和分块计算|
|Evaluation|Continual.evaluate 分段聚合，Reward 验证同 features|密集回放验证可选 batches|保留紧凑索引路径和其余逐样本评测|

### 配置与生命周期

- BASE 保持 Linux CUDA 自动选择专用环。下列公共开关作用于 stage_prefetch 消费者。NANOCHAT_PREFETCH_BATCHES 为 0 至 256，默认 CUDA 16、CPU 0。Linux 使用 stage_ring 和隔离的 CPU 打包进程，其他平台使用有界线程队列，后者也在后台转换 Matrix。调用方中断要 close 迭代器。可传入 stats 字典累计 batches 和 consumer_wait_s。
- NANOCHAT_PREFETCH_H2D 未设置时保留原先随深度启用的传输流。0 仅执行同步传输。1 启用页锁定内存、非阻塞传输和逐批 Event，深度为正时额外保留一个上传槽。消费流等待本批事件并登记张量生命周期。队列只处理 CPU 数据及复制，不运行模型。进程预算之外还需计入当前批、上传槽和 CUDA 分配器缓存。
- NANOCHAT_RLVR_REUSE_MIB 默认 0。按 int64 行总字节计费，超出预算整步回退。只缓存当前策略更新的输入，显存分配器额外开销不计入限额。保留 no_grad、打分顺序和动作索引。--prefetch-groups 默认 0。串行直接使用调用方 RNG。历史 v1 为每组另取 64 位种子，改变回复序列，仅用于原深度恢复。工作区 v2 已复制游标，现改为派发前按串行顺序预留确切种子，少取或多取报错，成功消费才发布组末状态。组间调度期间调用方独占 RNG，其他采样在组流外进行。每轮重试前关闭上一轮，退出线程池后才能更新策略。
- --feature-batch-size 默认 1。仅用于 reward_train。NANOCHAT_REPLAY_PREFETCH 和 NANOCHAT_PREFETCH_EVAL 默认 0，设 1 分别开启单候选 CPU 构造和密集回放验证预取。候选不进 checkpoint，恢复按接受步重建。回滚不提交下一步候选。

## 复现

实验包中 fixtures 包含微型 source checkpoint、tokenizer 和分离的数据集。将 fixtures 放在仓库根目录，用空目录保存结果。bench.sh 和 trace.sh 位于包根目录。trace 会有意在第 2 步以 75 退出一次。检查程序使用 torch.equal 递归核对。基线原始运行需在应用补丁前执行。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
archive=/path/to/extracted-evidence
d=$PWD
f=/home/dev/.venvs/nanochat-fa2-cu128/bin/python
b=$(mktemp -d)
uv pip install --offline --python "$f" --target "$b/deps" "jsonschema>=4.18"
export PYTHONPATH="$d:$b/deps:$PYTHONPATH"
NANOCHAT_PREFETCH_BATCHES=0 $f -m scripts.rlvr_train --source-dir fixtures/warm --source-step 100 --train fixtures/rlvr-train.jsonl --validation fixtures/rlvr-validation.jsonl --steps 4 --save-every 1 --lr 0.0001 --group-size 4 --reply-budget 6 --accumulation-steps 4 --policy-epochs 2 --kl-coef 0.01 --dynamic-retries 2 --device cuda --attention-backend sdpa --cuda-graph off --seed 42 --compute-dtype float32 --prefetch-groups 0 --output-dir "$b/original"
# 应用代码后，从解压目录加载两个脚本
(source "$archive/bench.sh")
(source "$archive/trace.sh")
for i in {1..5}; do $f -m scripts.profile_stage_prefetch >>"$b/profile.jsonl"; done
$f "$archive/summary.py" "$b"
PYTHONPATH="$d/tests:$PYTHONPATH" $f "$archive/twelve.py"
$f -m pytest -q tests/test_{stage_prefetch,rollout_prefetch_resume,cpu_prefetch,prefetch_budget,policy_algorithms,continual,online_reward,rollout_snapshot_memory,rollout_budget_contract}.py tests/test_{training_prefetch,agent_phase12,stage_training,stage_exact_restore,stage_input_integrity,stage_preflight_sampling,reward_system}.py
NANOCHAT_PREFETCH_H2D=1 NANOCHAT_REPLAY_PREFETCH=1 NANOCHAT_RLVR_REUSE_MIB=1 $f -m pytest -q tests/test_{stage_prefetch,rollout_prefetch_resume,cpu_prefetch,prefetch_budget,policy_algorithms,continual,online_reward,rollout_snapshot_memory,rollout_budget_contract}.py
```

## RTX 4060 Ti 16 GB 实测

WSL，Python 3.12.3，PyTorch 2.9.1+cu128，FP32 SDPA，单卡。固定 1 层 32 隐维的微型检查点、tokenizer、数据和 seed 42，4 个提示/步，4 回复/组，2 个 epoch，KL 0.01，AdamW。每配置独立启动 5 次，交错轮换，共 40 次。A 关闭队列及异步传输，B 仅 CPU 深度 2，C 增加异步 H2D，R 在 A 上按任务单独开启 1 MiB 轨迹复用、Reward 批 8 或 Replay 单候选。D 在 C 上开启对应的专用优化，数字是 rollout 深度。未把三个阶段串接成一条训练管线。

|配置|全程生成 token/s 均值|中位|样本标准差|CV %|全程有效 token/s|策略段生成/有效 token/s|组提示/s|回复/s|外层步/s|并发峰值|RLVR 峰值 MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A|134.58|133.33|10.63|7.90|94.60|176.67 / 120.46|13.77|78.01|3.44|1|76.92|
|B|125.24|126.73|9.32|7.44|88.04|165.54 / 112.87|12.90|73.10|3.22|1|76.92|
|C|127.50|127.12|7.28|5.71|89.63|166.36 / 113.43|12.96|73.46|3.24|1|77.43|
|R|143.52|146.27|7.74|5.39|100.89|190.32 / 129.76|14.83|84.04|3.71|1|76.92|
|D0|132.59|133.42|9.91|7.48|93.21|171.71 / 117.07|13.38|75.82|3.34|1|76.92|
|D1|123.06|127.61|14.98|12.17|86.51|164.45 / 112.12|12.81|72.61|3.20|1|107.06|
|D2|135.45|138.45|8.17|6.03|95.22|177.70 / 121.16|13.85|78.46|3.46|2|139.06|
|D4|129.26|129.32|5.40|4.18|90.86|165.06 / 112.54|12.86|72.88|3.22|4|203.06|

全程按日志中 RLVR 开始构建模型至发布第 4 步 checkpoint 的毫秒时间差计算，含参考模型、验证、全部训练及落盘，进程已完成前两个模块预热。分子为 202 个生成标签（含重试）或 142 个实际策略标签，每个只计一次。策略段为第 2 至 4 步 policy_update 两端同步的均值口径，包含生成与反传，外层最后一次 step、采样提示及存盘只计入全程。第 1 步预热。并发上限为当前待生成组数和预取深度的较小值，串行与深度 1 都只同时运行一组。

|配置|Reward 训练集特征 回复/s|含验证特征和拟合 对/s|Reward MiB|Replay mix 毫秒|含主任务、回放和验收 步/s|Replay MiB|整进程 GPU %|主进程 RSS MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|A|822.91|405.43|35.00|4.49|59.77|69.10|6.48|1994|
|B|725.38|361.97|35.00|4.93|55.77|69.10|5.92|1993|
|C|614.60|309.45|35.01|4.70|58.55|68.79|6.19|1992|
|R|4323.79|2081.67|37.58|4.49|58.72|69.09|6.28|1990|
|D0|2892.15|1407.34|37.59|4.88|55.91|68.97|9.06|1994|
|D1|2678.20|1317.16|37.59|5.25|51.93|68.97|7.14|1995|
|D2|2730.23|1331.90|37.59|4.79|57.06|68.97|6.56|1989|
|D4|2863.78|1415.50|37.59|4.74|57.62|68.97|6.39|1993|

Reward 先预热 8 对，拟合 4 轮。Replay 预热 4 步后计 20 步。D 各行的组深度只作用于 RLVR。显存为每段 torch.cuda.max_memory_allocated，GPU 利用率为 nvidia-smi 每 150 毫秒设备采样，含启动及系统其他负载。RSS 取进程高水位，未加子进程。summary.json 提供全部指标的均值、中位数、样本标准差和 CV。

独立 5 进程输入诊断，每批 8×1024 个 int64，前 16 批预热、后 80 批取均值。A/B/C 的 CPU 列表准备分别 0.071/0.074/0.074 ms，主机取批等待 0.255/0.688/0.724 ms，等量数据传输流 Event 跨度 0.069/0.065/0.090 ms，消费流取批前后 Event 间隔 0.383/0.853/0.001 ms。事件跨度包含发射间隔，异步流可能掩盖等待，不能推导纯 PCIe 时间或训练内 GPU 空闲率。

建议维持现有默认值。单独批量提取约 5.25 倍，含拟合约 5.13 倍。专用输入复用单独开启时全程均值高约 6.6%，小于基线 CV。D2 仅高约 0.6%，D4 明显增大峰值。小样本 Replay 未观察到稳定提升。部署前应对实际长度和模型复测。

## 一致性与回归

- WSL 环境初筛时，Python 3.10 缺少共享内存接口，83 通过、15 跳过。另一环境的 tiktoken 不匹配，保留 base312.log。使用仓库匹配的 tiktoken 0.11.0 后，基线及开启 H2D、输入复用、候选的原套件各 98 通过。扩展首轮 201 通过、10 项缺少 jsonschema，使用临时依赖目录重跑后 211 通过、0 失败、0 跳过（87.75 秒）。
- 独立 CUDA GPT 12 组，历史 v1 深度 2 与串行有 12 组种子和 12 组输出差异。v2 深度 1、2、4 均无差异，结束 RNG 完全一致。新增 9 个用例覆盖额外随机调用、乱序完成、超额和剩余种子、CPU 回退、预算和稠密/紧凑表示、异步提前关闭及错误、回放和验证。
- RLVR 原始串行 checkpoint 与改后串行逐步一致。改后串行对照优化深度 0、1、2、4 和深度 4 第 2 步退出后新进程以深度 0 恢复，全部 4 步精确一致。每步 5/7/5/5 个采样组，累计 88 回复。比较顺序、种子、含提示的轨迹和奖励、优势、old/ref 和 actor logps、反传损失、裁剪后梯度、学习率、模型、优化器、采样器、CPU/CUDA RNG。调度按更新数计算，无独立 scheduler 文件。早期记录器遗漏外层 step 导致计数检查失败，已改在保存后写跟踪，保持每步 64 次打分、32 次反传和 2 次更新的断言并重新生成。
- 40 个计时进程另做最终 checkpoint 和 Replay 权重、优化器、回放记录比较，全部相同。Reward 训练/验证特征、拟合头权重及所选验证损失最大绝对偏差均为 0。未降低数值要求。
- 未验证生产规模、跨机多卡、不同硬件和混合精度的等价性。未运行全仓所有测试或对 BASE、CPT、SFT、DPO、蒸馏分别做性能结论。原始结果仅适用于当前小模型与合成数据。正式训练仍需按目标负载复测。
