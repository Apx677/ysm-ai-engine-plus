# YSM 建模速查

按任务读一节。以下约束描述本引擎和指定实例，不代表所有模组版本。

## 1. 坐标和工具

Bedrock JSON 中 +Y 向上，脚底通常在 0，正面 north 朝 −Z。角色右侧是 −X。角度绕 pivot 旋转，正 rx 使上端向前、下端向后，正 ry 使正面向角色右侧，正 rz 使下端向角色右侧。对称件用 `YSMModel.add_mirrored_cube`。排朝向先看单轴试摆和侧视。可运行示例见 [build_model.py](../examples/skull_hoodie_girl/build_model.py)。

## 2. 骨架和文件

- 先读目标包和实例 `built/default` 的 `ysm.json → files.player`。在默认模型中从头、双手握点、腿和装备向上追到被动画驱动的祖先。可插辅助骨，检查转身时动作是否传到末端。各关节位置按本角色重定。
- 引擎的最小骨名表见 [validate.py](../ysm_engine/validate.py) 的 `REQUIRED_BONES`，不能据此推断某实例完整骨架。第一人称 `export_arm_json` 把双臂设为零旋转根骨。第三人称手持动作仍需主模型接收。
- JSON 用 UTF-8 无 BOM，spec 2，路径大小写一致。每面 UV 用整数，起点可为 0，尺寸非零，范围与 PNG 实际宽高匹配。保留可独立构建的源码，分开动作支点、可换零件和计时逻辑。

## 3. 造型对照

1. 打开选定图，先确认哪些设计要保留。有多视图时运行 `ysm-analyze IMAGE -o ref --height H`。核对 ref_ruler.png 的脚底、眼线和中线。非等宽图误切可用 `--cuts X1 X2` 指定左右分界像素。两视图默认按正背命名，先核实。缺视角标成推断。
2. 灰模看剪影和关节。做人脸时放大原图或 ref/crops/zoom_face_super.png，对照可见的眼距、上睑、虹膜与脸部留白，别量透明面片外框。先看无遮挡的神态，再叠刘海与配件。
3. 大轮廓用有厚度的块面，细线用贴图。用 `ysm-render turnaround GEO TEX --crops ref/crops -o views.png` 看正面、斜面遮挡、侧面厚度与背面衔接。必要时 `ysm-render overlay GEO TEX REF -o check.png --yaw 0` 同尺度比对。放大查接缝，缩小看辨识度。改稿用 `ysm-render compare 旧包 新包 -o cmp.png` 同机位并排，可加 `--clip walk --time 0.3`。局部改动只复核相关角度与状态。

## 4. 动作与发布

- `python -m ysm_engine.inventory PACK DEFAULT --layer main --clip run` 查指定动作。省略后两个选项看分组统计。只比较单文件映射，同名空轨也可能盖掉默认。按需覆盖，保留装备挂点归零。
- 方向错先查传动链和握点。转头异常查多层是否覆盖成对抵消的旋转。测试叠加、中断和结束，例如潜行叠手持、闭眼叠发光。控制器和轮盘核对入口、绑定和退出。
- 有默认包时，灰模和发布前运行 `ysm-validate PACK --fallback DEFAULT`，打包同样传 `--fallback`。也可设 `YSM_FALLBACK`。没有默认包时按独立包检查本地 29 个主动作，不用空轨凑数。可选提示按角色功能判断。
- `ysm-check PACK` 查薄片背面透出、共面闪烁、多套贴图透明区不一致，并量出每个动作的最低点。闪烁项可能藏在模型内部，最低点按动作含义判断。
- `ysm-check-clip PACK` 扫动作全程 3D 骨骼穿模深度（支持 `--group 名字=骨名片段` 查裙摆、尾巴、翅膀等附件）；`ysm-render night` 离线看夜间 `ysmGlow*` 发光遮挡效果；`ysm-render sheet` / `ysm-render gif` 零依赖导出动作连拍图与循环动图（半透明薄纱加 `--translucent`）。
- `ysm-package PACK` 输出 ZIP 和 bbmodel。加 `--tag v2` 会把版本写进文件名和游戏内名称，多版可同时安装。只打包自己的文件。分开说明静态检查、实际渲染和实机结果，尤其是物品匹配、Molang 与状态混合。

## 5. 游戏与预览的差别

- 实机确认：每个面正反都画。薄片背面照抄正面贴图会透出左右翻转的一份，眼睛最明显。只看正面的贴片背面留透明。
- 实机确认：文件名不同的包可以并存，发新版换独立目录名与 `metadata.name` 防同名缓存，游戏内用 `/ysm reload`（或 `/ysm model reload`）重载。
- 推断：游戏给头叠加视线角度，游泳、滑翔、爬行要在头部上层骨骼抵消。
- 推断：缺少的 `parallel`、`pre_parallel` 槽可能由默认包补上，盖掉自制眨眼。
- 推断：潜行时游戏会把人往下放一点，脚底要相应抬高。

## 6. OpenYSM 2.6 实测铁律

- **头链分工**：默认 `sneak`（`UpBody`+`Head`）与 `tac:hold:*`（`AllHead`+`Head`）靠成对抵消维持平视。自制表情与手部（吃喝/吹角/望远镜等）的局部头动统一写中间骨 `MHead`；全身定格轮盘动作显式归零 `AllBody`/`UpBody`/`UpperBody`/`AllHead`/`MHead`（及自定义躯干枢纽）。
- **状态与 Molang 易错点**：`ctrl.sneak` = **潜行移动**，`ctrl.sneaking` = **潜行静止**（切勿写反）；生命判断用 `query.health > 0`（无 `q.is_alive`）；`math.sin` 单位为**角度**；`??` 务必外加括号如 `(v.x ?? 0)`；`player.post_main*` 优先级低于 `arm`（手部条件动画）且高于 `player.main`。
- **控制器与受击机制**：`attacked` 受击在主层**替换**而非叠加走跑跳（~0.5 秒内 `ctrl.walk/run/jump` 全为假）；自动触发的循环状态切回空 `default` 时无 `blend_transition`，共用骨会一帧跳回，应先经平滑归位收场状态再回 `default`。
- **姿态与关节经验**：游泳 `swim` 与滑翔 `elytra_fly` 除用 `MHead` 抵消俯仰外，还需 `MAllBody` 转 `-ysm.head_pitch`、`AllBody` 随 `ysm.head_yaw` 侧身；外侧枢轴的膝盖/手肘弯曲勿超 90° 防背面穿出；高度可参考官方常见值（潜行脚底抬高约 1.5–2 抵消游戏下压、坐船胯约 17.8、坐/骑约 16）。
- **骨骼与轮盘规范**：控制器计时占位专设 0 方块空骨（勿借可见装饰骨）；自建眉毛避开默认 `pre_parallel1` 驱动的 `RightEyebrow`/`LeftEyebrow`；`extra_animation_buttons` 必须在 `extra_animation` 或 `extra_animation_classify` 中用 `"#<id>"` 绑定，否则轮盘不可见。
- **自发光与闭眼**：`ysmGlow*` 仅用于眼睛与真光源/光效（普通金属饰品不加），贴图须严格 `0/255` alpha，与父方块同倾角，`ysm.json` 显式声明 `all_cutout: false` 与 `render_layers_first: false`；闭眼动画同步后推眼睛 `Z` 藏进头骨防漏光。
- **美术底线**：精修贴图与轮廓靠手绘像素或 Blockbench 精雕，忌用脚本套程序光影滤镜或简单方块加壳。
