# 可复算中文专项数据

## 开发前记录

基线为本地 main cd653c842443d208b06b96d3e91307753fcd1327 及已有未提交工作。未改动并行中的 zh_skills、控制、训练和评测文件。依赖按 pyproject.toml 的 Python >=3.10、Torch 2.9.1 声明，执行环境留到 WSL Linux。当前 curriculum.generate_group 提供分组种子与分区，zh_text 已有字符操作，zh_dialogue 有代码样本，nanochat.control 按首个用户指令选择等级。既有任务枚举、发布与评测有固定契约，不能直接把任意新增任务或多段计算器回答塞入旧评测器。增补专项信号是否改善学习尚无实测。

拟新增 data/zh_skills/specialists 下的生成和投影模块、scripts/zh_specialists.py、runs/specialist_mixture.json、tests/test_zh_specialists.py 和本文。新 CLI 经按任务分区的生成器向独立路径发布私有参考、SFT 和 RLVR。SFT 复用 nanochat.local_recipe → chat_protocol.render_supervised_conversation → chat_sft。闭式 RLVR 沿用 training_routes.admission 和独立 exact 验证器。代码任务只产出文本和测试向量。

P0 风险为派生题跨集、答案泄漏、代码执行和错误目标。P1 风险为分区碰撞、精度舍入、无效工具监督、截断、破坏配对与身份漂移。后续要覆盖所有题型、无效参数、四分区、工具结果遮罩、计算和逻辑独立复算、条件档位、风格保真、发布失败重试与哈希、SFT 真实打包、RLVR 采样、空监督、梯度与参数更新、检查点恢复、跨 rank 一致性与吞吐。未涉及 KV、注意力、CUDA 流或优化器实现。按本轮要求不运行生成器、测试或任何验证。
