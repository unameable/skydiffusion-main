# WHU-OMVS 多视角读取与几何验证

本页说明数据读取和几何核验。单视角学习式基线及训练、推理命令见 [BEV_BASELINE.md](BEV_BASELINE.md)。原始数据不修改。

## 当前数据

本机根目录：`G:\datasets\WHU_OMVS\test\test`，下含 `area2`、`area3`。
area2 用于验证，area3 保留测试；训练应使用 area1/4/5/6。根目录 `index.txt` 只写了 area3，程序明确选择区域，不沿用该索引。
忽略作者 `image_path.txt` 中失效的 H: 盘绝对路径，根据 `image_info.txt` 相对名称定位本地文件。

## 运行几何检查

从内层项目目录执行，使用已有 skydiffusion 环境：

```powershell
conda activate skydiffusion
python tools/check_bev_geometry.py --root G:\datasets\WHU_OMVS\test\test --area area2 --output G:\datasets\WHU_OMVS\geometry_validation_new --samples 20 --views 3 --plane-height 750
```

输出目录必须不存在，避免覆盖先前结果。area3 需要显式 `--allow-test`，开发阶段不要启用。

目标按相机 XY 位置最远点采样，覆盖区域中心和边缘。源视角根据固定世界 Z 平面上的目标射线覆盖做贪心选择，排除下视图及重复拍摄中心，不利用目标 RGB、逐样本真值深度或官方匹配分数。不同源图可以来自同一相机方向，但拍摄中心不同。

`--plane-height 750` 是本地 area2 几何诊断的粗略场景平面假设（原数据单位），不是自动估计的真值，也不是其他区域的默认高度。它会影响视角筛选。训练、测试必须采用预先固定且可获得的平面/地理先验；迁移到新区域需检查坐标基准。这个简易视角选择尚不建模建筑遮挡。

输出包含 `manifest.json`、`report.json`、`metrics.csv`、总览和逐样本预览。失败或低覆盖样本保留在报告中，不按真值质量筛选。

逐图相机文件 `Twc XrightYup` 通过 `Rwc @ diag(1,-1,-1)` 转为 OpenCV c2w，内参读取逐图文件。当前数据的深度按相机 Z 解释，经实际重投影检查支持。原始单位不转换，未另行证明其物理单位。已有裁剪参数不重复施加；新增缩放通过像素中心变换同步更新 K。暂不实现新的随机裁剪/翻转增强。

投影使用最近像素前向 splat 和 z-buffer，不做填洞。覆盖率是栅格支持，不等于完整可见性；条纹小孔可能来自离散采样，大块空洞也可能来自遮挡或视角范围。目标深度只用于诊断，未参与融合过滤。

深度一致率默认阈值为 1 个数据单位（`--depth-tolerance` 可设置），分母为有投影且目标深度有效的像素，不能解释为全图重建准确率。RGB MAE 只统计深度一致区域，不能与完整生成模型全图指标直接比较。

## 数据读取

```python
import torch
from torch.utils.data import DataLoader
from bev.dataset import WHUOMVSDataset

dataset = WHUOMVSDataset(
    root=r"G:\datasets\WHU_OMVS\test\test",
    manifest=r"G:\datasets\WHU_OMVS\geometry_validation_20_20261020\manifest.json",
    split="val",
    image_hw=(192, 384),  # (height, width); None 保持原始尺寸
    include_supervision=True,
)
batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
inputs = batch["inputs"]
labels = batch["supervision"]  # 仅用于损失和诊断，不能作为模型输入
```

Windows 当前环境中，如 NumPy/PyTorch 报重复 OpenMP，请在启动 Python **前**设置当前进程环境：

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
```

批量检查脚本会为自身进程默认设置此选项。未使用 `KMP_DUPLICATE_LIB_OK`，未更改全局环境或安装依赖。

| 字段 | 单样本形状/意义 |
|---|---|
| inputs.images | V×3×H×W，float32，RGB [0,1] |
| inputs.K / c2w | V×3×3 / V×4×4，统一 OpenCV 约定 |
| inputs.target_K / target_c2w | 目标相机几何，推理也必须提供 |
| inputs.target_hw | 目标高、宽 |
| supervision.target_rgb | 3×H×W，[0,1] |
| supervision.source_depth | V×H×W，源视角 Z-depth |
| supervision.target_depth | H×W，目标 Z-depth，仅监督/评估 |
| supervision.*_depth_valid | 有效深度布尔掩码；无效深度填零 |

`include_supervision=False` 不读取任何 EXR 或目标 RGB，只读取源 RGB、源/目标相机和清单中的目标尺寸。已用缺失目标图和所有深度的合成样本验证这一点。

默认 DataLoader 要求同一批次的视角数与尺寸相同；单样本允许不同视角数，但混合批次的 padding/collate 尚未实现。读取器按清单顺序返回源视角，后续融合网络需自行保证顺序不敏感。

清单要求 `schema_version=1`，声明 split，每个样本含 area、sample_id、target_hw、target 和 sources；视角记录为 id、camera_id、相对 name。校验区域与划分、重复源视角及下视/目标泄漏。

## 验证命令

```powershell
python -m unittest discover -s tests -p "test_bev_data_geometry.py" -v
python tools/check_bev_loader.py --root G:\datasets\WHU_OMVS\test\test --manifest G:\datasets\WHU_OMVS\geometry_validation_20_20261020\manifest.json --split val
```

几何测试覆盖恒等投影、解析平移、相机后方点、同像素前后遮挡、多源 z-buffer、缩放后射线一致性；数据测试覆盖深度无效值、推理无真值依赖、目标泄漏、区域混用和重复视角。

## 本次已完成结果（2026-10-21 核验）

20/20 组 area2 样本完成；平均栅格覆盖 83.22%，范围 61.64%～95.15%；阈值为 1 原始单位时，已投影有效区域的深度一致率均值 99.61%。各样本深度绝对误差中位数的均值为 0.01051 原始单位。

总览含道路、建筑屋顶/边缘、植被和空地，属于空间分散选样，非人工语义均衡抽样。高建筑样本 area2_2656 仅覆盖 61.64%，仍有明显不可观测/采样空洞，不应称为完整重建成功。

训练数据已接入 `G:\datasets\WHU_OMVS\train\train`，明确读取 area1/4/5/6（其 index.txt 漏列 area6）。已生成 64 组训练清单并完成单视角短程训练，详见 [BEV_BASELINE.md](BEV_BASELINE.md)。上面的重投影指标使用真实深度，不能作为学习式模型的指标。

读取器可设置 `num_views=1`，只读取清单中按几何规则排序的第一个源视角；默认读取全部源视角。当前训练清单保留每组 3 个源视角，便于后续多视角对照。
