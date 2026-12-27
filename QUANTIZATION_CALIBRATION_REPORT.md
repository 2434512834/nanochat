# 校准和搜索

固定文件 configs/quantization/calibration.jsonl，sha256 e0386cc1d76d5574216ab45968b6653b0a19ad96a9a6b233db44fab991a730a7。seed 42，无放回抽取 8 条，ID 尾号顺序 1、0、5、2、7、6、4、3。每条最多 256 token，合计 427。tokenizer SHA256 1ec940ddb6018da9a7c60c2b9b8d73f1ce94cf2f68ec27bd319cc65cc7434b12。微型 CPT 使用该集作训练示例。development 与 final 分开，final SHA256 0817d34c0c3525c7e95ff0ae4fa336c310556924fc246d501ac2e283c88a2d26。合成切分仅验证流程，无法证明与任意外部预训练集隔离。

逐投影重放并移除 hook，前序投影可能已经量化。输入快照一次读入，需控制校准文件大小；不同时保留全部层激活。cal.json 记录 absmax、均值、标准差、前百万元素绝对值 p99.9 与异常列。权重支持 minmax、线性插值 p99.9、六档裁剪最小 MSE。GPTQ 使用带阻尼二阶矩和 Cholesky 误差反馈，默认宽度上限 2048。AWQ 五档通道缩放，SmoothQuant 固定 α=0.5，输入逆变换和权重缩放配对。

开发集搜索见 search.json。W8、W4、混合、融合 W4、原生 W8A8 的 BPB 依次为 5.99356、5.99447、5.99290、5.99419、5.99144。按 BPB、持久字节、峰值和吞吐，后三者在这次快速测量中未被支配。sens.json 逐投影单独量化，Q/K/V/O、FFN 上/下行 BPB 为 5.99338、5.99516、5.99128、5.99291、5.99522、5.99322。搜索拒绝 final。未把探针结果设为默认策略。
