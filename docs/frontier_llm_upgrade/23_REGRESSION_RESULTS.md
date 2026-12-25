# 23 实际回归记录

**单卡原版短程 PASS WITH LIMITATIONS。候选替换 FAIL。正式训练 BLOCKED。**

[硬件与版本](../../outputs/frontier-1645/raw/env.txt) · [执行脚本](../../outputs/frontier-1645/commands/) · [原始结果](../../outputs/frontier-1645/raw/)。训练和项目测试均用云端 Linux，未取得本机 WSL 发行版。未运行任何分布式测试或配置验收。本轮不做正式训练、100 步、50+50、编译性能、外部评测服务或发布操作。每条训练轨迹最多 4 步，回放、对照与复测为独立轨迹。

## 回归与失败记录

|阶段|结果|证据及解释|
|---|---|---|
|原单进程定向基线|80 过、2 跳|[pre](../../outputs/frontier-1645/raw/pre.log)，改前正式计划只读生成。早期内联中文传输异常以 Unicode 转义重跑，[规则复核](../../outputs/frontier-1645/raw/pre-fact.log)|
|合成与严格评测|末次独立组 30 过|[eval3](../../outputs/frontier-1645/raw/eval3.log)。其后最终版含封存周期并入 CPU 套件。[规则命中](../../outputs/frontier-1645/raw/facts1.log) 2000 → 312，非模型|
|CPU 定向总组|134 过、4 跳|[finalcpu](../../outputs/frontier-1645/raw/finalcpu.log)。含正式预算、SFT、生命周期、严格回执和边界。跳过 1 个显式开启的子进程与 3 个 CUDA 后续分项|
|CPU 专项|9 容量、16 故障、1 配方均过|[capacity](../../outputs/frontier-1645/raw/capacity.log) · [36 项 meta](../../outputs/frontier-1645/raw/scale.json) · [onefault](../../outputs/frontier-1645/raw/onefault.log) · [sftrepeat](../../outputs/frontier-1645/raw/sftrepeat.log)|
|CPU 离线入口复跑|134/4、9、16、1，退出 0|[offline](../../outputs/frontier-1645/raw/offline.log) · [状态](../../outputs/frontier-1645/raw/offline.rc)。不累加重复项|
|CPU 集成版本|同组 134 过 4 跳、9 过、16 过、1 过，另 BASE 4 对 2+2 过|[workcpu](../../outputs/frontier-1645/raw/workcpu.log)。起始 FAILED 为等待增量包写完时的 SHA 校验，随后连续两次 OK 才解包，suite=0 与 status=0。GPU 已结束，禁用 CUDA。与单卡数值不跨设备比较|
|扩展 CPU|252 过、23 跳、6 个子测试过、3 失败|[other](../../outputs/frontier-1645/raw/other.log)。缺研究归档一项在恢复隔离副本后[单独通过](../../outputs/frontier-1645/raw/midfresh.log)。test_reward_system.py 的 test_all_rewards 与 test_code_isolation 因 /usr/bin/bwrap 缺失仍失败，未绕过|
|原单卡定向|63 过，另 2 过|[DSA、delta、GDN/QSA、优化器](../../outputs/frontier-1645/raw/base_unit.log) · [MHA 与 DSA 严格重放](../../outputs/frontier-1645/raw/base_four.log)|
|MID / SFT|末组 3 过，12.68 s|[prod_mid](../../outputs/frontier-1645/raw/prod_mid.log)。MID 用例涵盖 CPU 和 CUDA 两种设备，1 次真实更新与超额拒绝。SFT CUDA 为 4 次真实更新|
|注意力与 MoE|13 过、47 过|[专用注意力](../../outputs/frontier-1645/raw/attention.log) · [MoE 和 SwiGLU](../../outputs/frontier-1645/raw/moe.log)。含 CPU 用例|
|KV|37 过 1 跳后，38 过|[初次](../../outputs/frontier-1645/raw/cache.log) 缺 kernels。指定既有 kernels 0.11.7 和离线 FA3 缓存后 [重跑](../../outputs/frontier-1645/raw/cache_final.log)，未改断言|
|整序列及 FLA|15 个不同节点有通过记录|[组合 210s 超时](../../outputs/frontier-1645/raw/finalmid.log) 后拆分。[单组](../../outputs/frontier-1645/raw/prod.log) 108s 超时，[详细 319s 重试](../../outputs/frontier-1645/raw/fullseq2.log) 见 13 个 PASSED，[packed 91s](../../outputs/frontier-1645/raw/packed.log) 再超时，余下两个分别[显式重跑通过](../../outputs/frontier-1645/raw/packed_final.log)。没有一次整组全绿记录|
|DSA 查询块|基本测试过，跨路径失败|[CPU 13 过 3 跳](../../outputs/frontier-1645/raw/dsacpu-unit.log) · [单卡可见 6 过 1 警告](../../outputs/frontier-1645/raw/blockunits.log) · [4097 实际更新差异](../../outputs/frontier-1645/raw/update_compare.log)。小测试不足以准入|

## 数值证据

原版 CUDA DSA 8 位置 FP32，[逐步实测](../../outputs/frontier-1645/raw/prod_base.log)。BPB 是元数据内最近一次验证值。两次验证之间会沿用上次值。

|成功步|累计监督|原始 Loss|全梯度范数|全参数变更范数|LR 倍数|最近 BPB|
|---|---|---|---|---|---|---|
|1|11|5.575394891|3.89642079|0.04101395|0.5|8.0419460|
|2|21|5.571800041|3.90802865|0.06983927|1|8.0247082|
|3|32|5.562020389|4.02794359|0.03404834|0.525|8.0247082|
|4|42|5.554226875|3.89636981|0.00325606|0.05|8.0181272|

严格与普通 eager 各自跨进程逐位比较，含随机流、样本、完整状态与优化器。跨模式张量数值亦同。混合 SFT 共 324 个真实输入、244 个有效目标、4 个提交，CE 从 5.587881 至 5.558985，验证 BPB 8.0131，峰值 65.40 MiB allocated / 68 MiB reserved。与 BASE 样本不同。未证明在独立任务上学会目标能力。

## 资源与兼容性

[开始](../../outputs/frontier-1645/raw/gpu0.log) 16:49:56，[末项](../../outputs/frontier-1645/raw/endfla.log) 17:17:32，UTC+8，共 1656 秒，包含间歇，按整段占用折合约 0.46P，实际计费依平台。预算 30 分钟、上限 0.5P。没有追加资源。[结束检查](../../outputs/frontier-1645/raw/end.txt) 17:18:09 时无 tmux 任务、显存空闲 81046 MiB、利用率 0%。后续 CPU 复核也已退出。WSL、本地其他显卡、整模 D32、跨机、FP16 全路径和质量试训未验。工作簿仅使用本地表格工具排版，核对 1443 个表格单元格和筛选范围 B5:N115。未在 Windows 运行仓库 Python。
