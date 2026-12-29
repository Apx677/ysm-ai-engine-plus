# YSM 工作区

收到“学习部署”时，用本仓库根目录作工作区，保留隐藏的 `.agents/`。在此运行 `python bootstrap.py`，检查结果后汇报。已部署的项目直接用 `.venv`。修改引擎后用该环境运行 `python -m unittest discover -s tests`。

角色概念、审稿和三视图用 [$ysm-concept](.agents/skills/ysm-concept/SKILL.md)，制作、修改和复核模型用 [$ysm-model](.agents/skills/ysm-model/SKILL.md)。技能未列出时直接读对应文件。“开始”“继续”也按任务选择。

根目录下每个角色独立建文件夹，放设计稿、分版源码、预览与输出。续做先看该角色的交接和本次所需资料。保留认可版，跳过否决稿，不跨读其他角色。每大阶段渲染对照后等反馈，在本角色记录改动，交接只留基线、待审项与下一步。
