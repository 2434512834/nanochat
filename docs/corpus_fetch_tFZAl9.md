# 云端候选池下载和核验

## 开发前记录

- 本地 main 与 origin/main 为 cd653c842443d208b06b96d3e91307753fcd1327，已有修改和未跟踪材料清单在 outputs/fetch-initial-status.txt。按 AGENTS.md、docs/regression-audit-policy.md 与前轮语料审计执行，WSL 未安装发行版，在获授权的云端 Linux 跑 Python。隔离目录 /root/nanochat-fetch.tFZAl9/current 复用前轮副本，生成器 data/capability_tasks.py 和 data/verifiable_tasks.py 哈希与本地一致。
- 现有通用下载函数与模型权重脚本未覆盖本轮数据集版本、分区、断点与独立重验需求。新增可单独调用的离线数据准备入口。清单来自魔搭公开仓库树，指定文件、固定版本和大小、SHA256 → tmux 下载 → 断点及内容校验 → 分类与格式验收。LCCC 复用已隔离版本，未找到 KDConv，采用 OmniData/KdConv。未收到文本内 sandbox 链接指向的脚本或压缩包。
- 风险包括下错大型变体、重复下载合并版和分区、损坏续传、部分文件被误用、覆盖历史、跨集重复和磁盘耗尽。仅在新的独立数据目录运行，拒绝清单外路径、未校验文件和错误断点，完成后再发布文件。计划测试伪造长度、哈希、异常中断、离线复验和实际文件读取。回滚只需停止使用新目录，既有语料、分词器和默认训练不变。不启动训练、不推送 GitHub。
