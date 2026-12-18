# WHU-OMVS 三视角源深度训练与验收

本轮在原有的 48 组训练数据上从头训练多尺度源深度模型，使用固定的 16 组验收样本与已训练的单尺度基线比较。首先比较完整深度图和深度突变边界的误差。最终的下视 RGB 画质需在后续融合阶段评价。

## 运行多尺度实验

在 PowerShell 中逐条执行。两种模型使用相同的输入尺寸、输出网格、监督数据与训练步数。

```powershell
Set-Location 'F:\stage_one\skydiffusion-main\skydiffusion-main'
& .\run_source_depth_stage2.ps1 -Action Check -Model Multiscale
& .\run_source_depth_stage2.ps1 -Action Train -Model Multiscale -Steps 6000
& .\run_source_depth_stage2.ps1 -Action Evaluate -Model Multiscale
```

`Train` 使用指定的 skydiffusion Python 与 CUDA，输入 RGB 为 96×192，输出源深度为 48×96，深度范围 180～360，共 48 档。每步选取一组三视角，学习率为 0.001，种子为 42，每 500 步保存检查点。训练过程打印的是训练集拟合指标。独立执行 `Evaluate` 后，PowerShell 会显示验收报告所在目录。

## 读取基线与对比结果

原版模型已经完成 6000 步训练。下列命令读取原有 `last.pt`，在同样的 16 组上重新计算整体和边界指标。

```powershell
& .\run_source_depth_stage2.ps1 -Action Evaluate -Model Baseline
```

| 16 组验收样本 | 原单尺度基线 |
| --- | ---: |
| 整图 MAE | 11.56 |
| 整图 P90 | 27.13 |
| 边界 MAE（6750 个像素） | 16.12 |
| 非边界 MAE（214434 个像素） | 11.42 |

边界指标在共同的 48×96 输出网格上计算。上下或左右相邻的两个有效真值像素深度相差至少 8 个数据单位时，两侧均记为边界，每个像素只统计一次。它涵盖所有标注表面的深度突变，包括建筑、植被等。比较两份验收报告时，先核对样本数和边界像素数，再比较两个区域的 MAE 与 P90，并查看相同源图位置的预览。每行预览由源 RGB、真实深度、预测深度、绝对误差组成。

## 权重和常用命令

| `-Model` 取值 | 默认输出目录（相对项目根目录） |
| --- | --- |
| `Baseline`（省略时默认） | `training_runs/source_depth_spatial_20261118` |
| `Multiscale` | `training_runs/source_depth_multiscale_20261120` |

每个目录内的权重为 `last.pt`。各次独立验收产生 `evaluate_holdout_日期时间/evaluation.json`，逐图指标与预览保存在其 `evaluation_step_步数` 子目录。验收时只将源 RGB 和相机参数传入模型，真实源深度参与指标计算和对照预览。

```powershell
# 从最近的多尺度检查点续训到累计 6000 步
& .\run_source_depth_stage2.ps1 -Action Resume -Model Multiscale -Steps 6000

# 加载多尺度权重，仅用源 RGB 和相机参数生成深度 NPZ
& .\run_source_depth_stage2.ps1 -Action Predict -Model Multiscale
```

要另开一次实验，可指定新的 `-RunDirectory`，随后所有操作使用同一模型名和目录。现有基线仍支持省略 `-Model` 的命令。每次验收或续训使用与所选模型匹配的检查点。早期 4 组小样本检查点训练过本次验收集中的 `area4_2279`，本轮使用 48 组的独立训练权重。

## 固定的数据划分

从原有 area1/4/5/6 的 64 组三视角数据中划分，每个区域 12 组训练、4 组验收，总计 **48 组训练、16 组验收**。area2 不参与本轮划分，area3 继续保留最终测试。

清单位于 `F:\stage_one\skydiffusion-main\skydiffusion-main\data_splits\source_depth_spatial_20261118`：

| 文件 | 用途 |
| --- | --- |
| `train_manifest.json` | 新模型唯一的训练清单，48 组 |
| `holdout_manifest.json` | 训练后独立验收，16 组，不参与梯度更新 |
| `buffer_manifest.json` | 记录缓冲区排除组；本次为 0 组，无需排除额外样本 |
| `split_report.json` | 划分规则、逐源图覆盖范围、相机/深度文件哈希和全部同区域训练—验收样本对检查 |

划分依据是三张源图各自的世界 XY 覆盖范围，而不是目标照片位置或样本编号。程序将原始源深度的全部有效像素反投影到世界坐标，再构建每张源图的 XY 包围框，不做下采样或分位数裁剪。要求全部原始源深度像素有效，否则终止划分，防止缺失几何导致覆盖范围被低估。

每个区域固定尝试低 X、高 X、低 Y、高 Y 四种边缘块，各取 4 组验收，选择能保留最多训练组的一种；同分按上述顺序确定。该选择只依据几何与 ID，不依据模型误差。对验收组的每张源图，训练组的所有源图包围框都须留出至少 20 个数据集世界坐标单位的间距，不把该单位另行假定为米。

本次所有 192 个同区域训练—验收组对均通过检查，没有共用源图，最小源图包围框间距 **26.3136**，大于预设 20。由于已有 64 组本身分布较散，本次无需额外丢弃缓冲区样本。64 组全部且仅分配到一部分，原始图片、相机、深度文件及原始清单均未改动。

包围框是数据集标注可见表面的保守空间外包范围，不代表未知几何的绝对保证。这是训练区域内的开发验收，不替代 area3 的最终独立测试。
