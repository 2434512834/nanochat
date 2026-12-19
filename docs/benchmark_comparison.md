# 推理计时与评测对照

在 WSL 的项目根目录运行。示例中的模型标签、步数和服务地址需与实际部署匹配。下列命令均不更新模型。

## 离线性能

```bash
python -m scripts.infer_bench -i sft --batch-sizes 1,4 --trials 10 --warmup 2 \
  --no-resident-weights --output outputs/baseline.json
python -m scripts.infer_bench -i sft --batch-sizes 1,4 --trials 10 --warmup 2 \
  --diagnostic-trace --compare-with outputs/baseline.json --output outputs/candidate.json
```

使用新文件名保存报告。对比按模式和批量大小匹配，要求提示 Token 指纹、温度、生成预算、种子和计时版本一致。百分比为相对基线的变化，延迟降低为负数，吞吐提高为正数。自然结束可能改变实际工作量，请核对生成长度。正式计时包含逐帧同步，诊断回调另跑。单次生成的多行共享输入，不能替代独立网络请求。

- Decode Step 测量获取下一批输出的耗时，首次更新包含必要的缓存复制。
- Frame ITL 测量相邻输出批次之间的时间，包含主机统计开销。
- Request TPOT 按行统计首末输出间隔除以输出数减一。包含终止和工具注入 Token。只有一个输出时为空。
- 完成时间从本轮请求开始算到该行最后一个输出。冷启动、预热和诊断均不参与正式分位数。

## 在线并发

```bash
printf '%s\n' '请简述春季的天气。' '请介绍两种常见茶叶。' > /tmp/nanochat-prompts.txt
python -m scripts.online_bench --url http://127.0.0.1:8000/v1/chat/completions \
  --model nanochat --prompts /tmp/nanochat-prompts.txt --requests 16 --concurrency 4 --warmup 1
```

仅对获得授权的服务运行。每个请求按顺序循环选用一行文本。服务需支持流式 Chat Completions 和 [DONE]。使用 --api-key-env 指定密钥所在的环境变量名。客户端耗时包含网络和排队。一个文本事件可能含多个 Token，事件间隔单列。估算 TPOT 依赖服务端 usage，可能包含不可见 Token。服务不支持 usage 时用 --no-usage，缺少计数时不推算 Token 吞吐。预热成功后，正式请求失败会进入报告并返回非零退出码。

## 固定题集四组对照

```bash
suite=eval/zh_multiturn_dev_v1.jsonl
python -m scripts.eval_matrix --source sft --model-tag example --step 100 \
  --suite "$suite" --suite-sha256 "$(sha256sum "$suite" | cut -d' ' -f1)" \
  --max-new-tokens 64 --output-dir outputs/paired-100
```

使用新目录。默认串行执行四次固定评测，各自加载同一步模型。可用 --history gold 或 --history self 固定历史，用 --tools off 或 --tools calculator 固定工具。工具效果请用含算术题的题集复测。

summary.json 中 calculator_minus_off 表示计算器相对纯模型的准确率差，self_minus_gold 表示实际历史相对标准历史的准确率差。每组保留逐题报告。此前答错后又答错的比例是条件统计，不能单独证明因果。四组汇总不用于训练早停或替代正式验收报告。
