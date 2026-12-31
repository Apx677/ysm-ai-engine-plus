# YSM AI Engine Plus · 建模工作区

基于 [chenx5452321/ysm-ai-engine](https://github.com/chenx5452321/ysm-ai-engine/tree/51ec9f534fa2cb5a52d2dcadea39184a769bc21e) 的个人维护版，增加了工作区初始化、概念与建模技能、骨骼和默认动作兼容检查。

**学习部署 [github.com/Apx677/ysm-ai-engine-plus](https://github.com/Apx677/ysm-ai-engine-plus)**

AI 收到这句话时，将本仓库完整放在新工作区根目录，包含 `.agents/`。本机 Git 未登录时可用已授权的 GitHub 连接器读取本仓库。保留已有文件，读 [AGENTS.md](AGENTS.md)，执行 `python bootstrap.py`，通过后即可开始。概念与建模技能已随仓库提供。

<details>
<summary>安装与本机工具</summary>

在空目录使用有权读取私有库的 Git 和 Python 3.9+。如果已导入仓库，跳过克隆。

```bash
git clone https://github.com/Apx677/ysm-ai-engine-plus.git .
python bootstrap.py
```

首次创建本地 `.venv`，以可编辑模式安装引擎并运行单元测试。再次运行会检查并复用环境。命令行工具位于 Windows 的 `.venv/Scripts/` 或 macOS、Linux 的 `.venv/bin/`。下方示例假定已激活环境。

- Windows 双击 `启动YSM预览.cmd`，拖入模型。双击 `重新生成示例.cmd` 会更新内置示例的输出。
- PowerShell 在当前目录运行 `.\检查YSM.ps1 -Model PACK`。继承游戏动作时加 `-Fallback DEFAULT`，打包加 `-Package`。PACK 含 `ysm.json`，DEFAULT 指目标实例的 `built/default`。
- 每个角色使用独立的顶层文件夹。Git 默认忽略新建的顶层目录，角色资料请单独备份。

</details>

[建模速查](prompts/AGENT_GUIDE.md) · [比例起步点](styles/方块少女.md) · [完整 Python 示例](examples/skull_hoodie_girl/run_all.py)

![引擎示例的三视图与斜面渲染](docs/showcase/turnaround.png)

<details>
<summary>参考图分析、建模与渲染示例</summary>

### 第 1 步：分析参考三视图

```bash
ysm-analyze path/to/character_3view.jpg -o reference --height 34.0
```
非等宽三视图可加 `--cuts X1 X2` 指定两个分界像素。自动输出 `reference/crops/ref_front.png`、`ref_side.png`、`ref_back.png`、`reference/ref_ruler.png`（带 Bedrock 单位刻度线）及 `reference/ref_analysis.json`。

### 第 2 步：编写 Python 建模脚本

```python
from ysm_engine import YSMModel

m = YSMModel(identifier="geometry.model", texture_width=512, texture_height=512, texels_per_unit=3.0)

# 1. 最小示例，继承游戏动作时先核对目标实例的骨骼层级
m.add_bone("All", pivot=(0, 0, 0))
m.add_bone("Waist", parent="All", pivot=(0, 12, 0))
m.add_bone("Body", parent="Waist", pivot=(0, 12, 0))
m.add_bone("AllHead", parent="Body", pivot=(0, 24, 0))
m.add_bone("Head", parent="AllHead", pivot=(0, 24, 0))
m.add_bone("ViewLocator", parent="Head", pivot=(0, 28, 0))
# ... 补全 RightArm/LeftArm/Hand/Locator 与 RightLeg/LeftLeg 等 18 项必选骨骼

# 2. 构建体素与自动对称镜像，并自动装箱整数 UV
m.add_cube("Head", origin=(-3.5, 24.0, -3.5), size=(7.0, 7.0, 7.0), solid_color="#FCF1F2")
m.add_mirrored_cube(
    "RightArm", "LeftArm",
    origin=(-6.0, 13.0, -1.8), size=(3.2, 11.0, 3.6),
    vgradient=("#F5F3FA", "#DCD8EA"),
)

# 3. 导出主几何、第一人称手臂与打包贴图
m.export_main_json("dist/my_girl/models/main.json")
m.export_arm_json("dist/my_girl/models/arm.json")
m.export_texture("dist/my_girl/textures/default.png")
```

> 更多高阶技巧（独立眼部图层 `EyeRight/EyeLeft`、定制 `face_painter` 像素画、片状多层头发与立体像素饰品）可参考 [`examples/skull_hoodie_girl/build_model.py`](examples/skull_hoodie_girl/build_model.py)。

### 第 3 步：离线 SSAO 渲染与视觉自检

```bash
# 纯白模 SSAO 体块检查
ysm-render clay dist/my_girl/models/main.json dist/my_girl/textures/default.png -o renders/clay.png

# 正交三视图 + 3/4 透视对比
ysm-render turnaround dist/my_girl/models/main.json dist/my_girl/textures/default.png --crops reference/crops -o renders/turnaround.png

# 50/50 叠图精准对齐（分别检验正面、正侧、背面）
ysm-render overlay dist/my_girl/models/main.json dist/my_girl/textures/default.png reference/crops/ref_front.png -o renders/ov_front.png --yaw 0 --ymin 22 --ymax 34.6
ysm-render overlay dist/my_girl/models/main.json dist/my_girl/textures/default.png reference/crops/ref_side.png  -o renders/ov_side.png  --yaw 90 --ymin 10.5 --ymax 34.5
ysm-render overlay dist/my_girl/models/main.json dist/my_girl/textures/default.png reference/crops/ref_back.png  -o renders/ov_back.png  --yaw 180 --ymin 10.5 --ymax 34.5

# 5 视角细节特写 & 动作姿态 & 骨骼枢轴检查
ysm-render closeups dist/my_girl/models/main.json dist/my_girl/textures/default.png --crops reference/crops -o renders/closeups.png
ysm-render poses    dist/my_girl/models/main.json dist/my_girl/textures/default.png dist/my_girl/animations/main.animation.json -o renders/poses.png
ysm-render skeleton dist/my_girl/models/main.json dist/my_girl/textures/default.png -o renders/skeleton.png
```

### 第 4 步：YSM 2.6.0 合规校验与打包

```bash
# 严格校验（必须 0 errors）
ysm-validate dist/my_girl

# 查能加载但画面会出错的问题：薄片背面透出、共面闪烁、动作陷地
ysm-check dist/my_girl

# 打包为可导入游戏的 .zip 与可编辑的 .bbmodel
ysm-package dist/my_girl

# 带版本号打包，多个版本可同时装进游戏对比
ysm-package dist/my_girl --tag v2

# 几个版本同机位并排
ysm-render compare dist/my_girl_old dist/my_girl -o renders/compare.png
```

继承 OpenYSM 动作时，DEFAULT 指目标实例解包的 built/default。以下命令替代上面两条。不加筛选参数的清单仅输出分组统计，追查单个动作可加 `--layer main --clip run`。

~~~bash
python -m ysm_engine.inventory dist/my_girl DEFAULT
ysm-validate dist/my_girl --fallback DEFAULT
ysm-package dist/my_girl --fallback DEFAULT
~~~

### 第 5 步：启动零依赖 WebGL2 实时 3D 预览台

```bash
# 直接启动并预加载指定模型目录（也可直接运行 ysm-viewer 后拖拽 .zip / .bbmodel / 文件夹）
ysm-viewer dist/my_girl
```

</details>

## 🎮 在 Minecraft 中安装生成的模型

1. 确保客户端已安装 **Yes Steve Model (YSM 2.5 / 2.6.x)** 模组；
2. 将打包好的 `*.zip`（或解压后的模型文件夹）放入 `.minecraft/config/yes_steve_model/custom/`；
3. 用 `/ysm model reload` 重载，确认选择新模型并在游戏中测试。多个版本用不同文件名即可并存；
4. 如需手动二次微调，直接用 **Blockbench 4.x / 5.x** 打开同目录下生成的 `*.bbmodel`。

---

## 💖 贡献者 (Contributors)

本工作区基于 chenx5452321/ysm-ai-engine 的 51ec9f5，保留原作者与贡献者署名。

<table>
  <tr>
    <td align="center" width="180">
      <a href="https://github.com/chenx5452321">
        <img src="https://github.com/chenx5452321.png?size=160" width="92" height="92" alt="chenx5452321" style="border-radius: 50%;" /><br />
        <b>chenx5452321</b>
      </a><br />
      <sub>项目发起 · 策划与审核</sub>
    </td>
    <td align="center" width="180">
      <a href="https://github.com/XIE-FMount">
        <img src="https://github.com/XIE-FMount.png?size=160" width="92" height="92" alt="XIE-FMount" style="border-radius: 50%;" /><br />
        <b>XIE-FMount</b>
      </a><br />
      <sub>WebGL2 3D 预览器 (<code>ysm-viewer</code>)</sub>
    </td>
    <td align="center" width="180">
      <a href="https://github.com/1-dcjiang">
        <img src="https://github.com/1-dcjiang.png?size=160" width="92" height="92" alt="1-dcjiang" style="border-radius: 50%;" /><br />
        <b>1-dcjiang</b>
      </a><br />
      <sub>引擎精度优化 · 校验器加固与 CI</sub>
    </td>
    <td align="center" width="180">
      <a href="https://deepmind.google/technologies/gemini/">
        <img src="assets/contributors/gemini.png" width="92" height="92" alt="Gemini" /><br />
        <b>Gemini</b>
      </a><br />
      <sub>AI 建模引擎 · SSAO 渲染与示例</sub>
    </td>
  </tr>
</table>

---

## 📄 License

[Beerware Revision 42](LICENSE) · [历史贡献的 MIT 许可](LICENSE-MIT)
