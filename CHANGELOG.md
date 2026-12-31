# Changelog

本文件记录 `ysm-ai-engine-plus` 的主要版本变更，遵循语义化版本号（`主.次.修`）。

## v0.2.7

- **安全加固**：[renderer.py](ysm_engine/renderer.py) 使用 `ast.parse` 白名单求值替换 `eval()`，并补全 `math.sqrt` / `pow` / `mod` / `floor` / `ceil` / `round` 与 `step` 关键帧插值；[viewer.py](ysm_engine/viewer.py) 增加静态目录越界拦截并升级为 `ThreadingTCPServer`。
- **校验与兼容**：[validate.py](ysm_engine/validate.py) 在未传 `--fallback` 的独立包模式下同样执行控制器校验；[check.py](ysm_engine/check.py)、[qa_checks.py](ysm_engine/qa_checks.py) 与 [export_bbmodel.py](ysm_engine/export_bbmodel.py) 统一打通 Box UV 支持；[bootstrap.py](bootstrap.py) 就绪检查补齐 `ysm-check-clip`。
- **性能与工具**：[qa_checks.py](ysm_engine/qa_checks.py) 向量化贴图透明通道扫描；[clip_check.py](ysm_engine/clip_check.py) 按骨骼组预分桶加速并新增可选 `--fail-on-clip` 参数；[package.py](ysm_engine/package.py) 过滤 `.DS_Store` / `Thumbs.db` / `__pycache__`，并在 `--tag` 打包前先校验源包。
- **文档与测试**：[AGENTS.md](AGENTS.md) 补充全局安装与角色目录分离用法；新增 8 项回归测试（[tests/test_hardening.py](tests/test_hardening.py)，共 76 项测试通过）。

## v0.2.6

- 新增夜间 `ysmGlow*` 发光遮挡渲染（`ysm-render night`）、半透明薄纱混合（`--translucent`）、旧版 Box UV 渲染、动作连拍图与原生 GIF 导出（`ysm-render sheet` / `gif`）。
- 新增 3D OBB 骨骼穿模检测（`ysm-check-clip`）、OpenYSM 2.6 Molang 命名空间校验与控制器切换审计规则。

## v0.2.5

- 新增通用 OpenYSM 2.6 静态与运动学 QA 检查（`qa_checks.py`）与控制器审计修复。

## v0.2.4

- 新增双面渲染、画面检查（`ysm-check`）、多版本同机位对比（`ysm-render compare`）、带版本号打包（`ysm-package --tag`）与比例起步卡（`styles/方块少女.md`、`ysm-proportions`）。
