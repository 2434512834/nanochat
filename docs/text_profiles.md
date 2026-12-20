# 纯文本训练架构配置

在现有 WSL 训练命令上追加下列参数即可启用对应配置。训练深度、宽度、词表、语料和步数仍由当前运行决定。

| 配置 | 追加到 `python -m scripts.base_train` 的参数示例 |
|---|---|
| Qwen4 | `--text-profile=qwen4 --window-pattern=L --qwen-gated-streams --qsa-budget=2048 --qsa-tie-policy=upstream --experts=4 --expert-top-k=2 --shared-expert --ngram-buckets=4096 --mtp` |
| Kimi K3.1 Pro | `--text-profile=kimi-pro --window-pattern=L --experts=4 --expert-top-k=2 --shared-expert` |

示例使用 4 个路由专家。训练器会把所选架构写入 checkpoint。已有的 native 模型继续使用其原有布局。改变架构时请启动新的训练运行。

## Qwen4

- GDN 的 V 头数为 K 头数的两倍。QSA 支持独立投影宽度、可学习的 Q/K 与索引归一化、部分旋转位置编码。以隐藏维度 2048、16 查询头、2 KV 头为例，QSA 头宽为 256，默认索引头宽为 128，旋转维度为 64。用 `--qsa-kv-heads` 选择 KV 头数，`--qsa-budget` 以 token 数指定预算。
- 默认使用单路残差。追加 `--qwen-gated-streams` 可启用四路残差流，注意力和 FFN 分别计算读写门。已有四路 checkpoint 按原架构加载。启用共享专家时，按 token 对共享输出加权。
- `--ngram-buckets` 启用第二个解码层的二元和三元嵌入，包含分头哈希、流门控及因果膨胀卷积。该参数为每个哈希头的基础桶数。需要根据 EOS 切断词组时，用 `--ngram-eos-id` 指定当前分词器中的 ID。打包文档由数据加载器提供的边界隔离。
- `--mtp` 在该配置下创建独立的因果预测层；`--mtp-depth` 控制连续预测步数。词嵌入和输出投影与主模型共享。
- 默认 `--qsa-tie-policy=stable` 在同分组中优先较早组，使缓存解码和文档打包选组一致。对照上游默认 `torch.topk` 的设备行为时，可指定 `--qsa-tie-policy=upstream`。在同分情况下，后者的选择可能随设备、缓存长度或打包方式变化。

## Kimi K3.1 Pro

- 默认注意力为 `kda+dsa`，每四层使用一次 Gated DSA，末层也使用 Gated DSA。深度 93 时有 69 层 KDA 和 24 层 Gated DSA。
- 训练入口默认使用 SiTU-GLU。门分支和上投影分支的软截断常数分别为 4 和 25。共享专家开启时使用两倍专家中间宽度，一个合并矩阵计算两个始终激活的专家之和。共享分支和路由专家使用相同的激活函数。
- 可通过 `--first-dense-layers`、`--expert-latent-dim`、`--expert-hidden-dim` 和 `--dsa-index-heads` 等参数配置具体模型尺寸。

本地架构可按小模型预算训练。官方权重直接导入、整模 logits 等价、真实语料质量和吞吐需要独立验证。
