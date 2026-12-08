# 对话模板和控制 Token

PASS。真实使用训练侧 render_conversation 和推理 render_for_completion，逐条检查 16 个 system+user 前缀的 token IDs 完全匹配。训练侧 assistant 标记和 thinking wrapper 可以纳入监督，system/user 关闭监督，结束符 IM_END 是最后受监督 token，尾随分隔换行不参与监督。模型生成通过真实 Engine cache/stop 路径。贪心和随机生成均以预算结束，行为测试没有观察到模型自主终止，独立 stop 覆盖由既有系统套件提供。

现有 tokenizer/推理覆盖工具角色、控制串原子编码与普通载荷、非法角色顺序、截断、terminal token 训练与流式结束。真实 SFT 切片只有一轮，无工具调用，尚未验收学习后的工具和多轮能力。

以本轮重新训练的 Base/SFT 检查点，补跑两轮引用、工具返回、长干扰文本和字面控制串四个用例。两模型均通过训练与推理前缀一致性、工具结果零监督、IM_END/EOS 边界以及字面控制串普通编码核验。推理前缀为 70–197 tokens。云端证据为 round5-multiturn.log。
