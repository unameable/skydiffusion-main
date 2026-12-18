# 单视角 BEV 原型：当前结果与复现步骤

**2026-11-17 最新：**真实源深度一致性检查可剔除 97.80% 大错点并保留 95.42% 精确匹配点，但现有深度预测头 MAE 为 15.044，尚不能直接替代真实深度。见[机制验证、现有深度头检查与下一步](F:/stage_one/skydiffusion-main/skydiffusion-main/BEV_SOURCE_DEPTH_RESULT_20261117.md)。这是训练区域诊断，未产生新 RGB 成绩；以下保留历史记录。

**2026-11-06 最新：**训练区域融合验收完成，六条预设规则均未通过全部条件；低代价大错诊断指向共同观测不足。见[融合验收与下一步](BEV_FUSION_GATE_RESULT_20261106.md)。未启用真实图像融合。

**2026-11-06 最新：**匹配可靠性评分实现、训练区域校准和冻结验证完成，筛选有用但大误差仍需控制。见[可靠性评分结果](BEV_CONFIDENCE_RESULT_20261106.md)。本轮尚未接入高度融合。

**2026-11-06 最新：**已完成 train64 / val20 匹配排序及原始深度可见性诊断，下一步先验证匹配可靠性预测。见[匹配诊断结果](BEV_MATCHING_COST_RESULT_20261106.md)。本轮未训练新模型，旧检查点保留。

**2026-11-05 最新：**高度/取色因素分离与候选审查已完成；两项修正各训练 2000 步，均未超过原三视角模型，旧模型保留。见[诊断与候选修正结果](BEV_FACTOR_DIAGNOSIS_20261105.md)。下一步是检验颜色一致性代价对真实高度的排序，尚未执行。

**最新三视角对照已完成：**见[三视角一致性实验](BEV_MULTIVIEW_RESULT_20261105.md)。同架构三视角有收益，仍需解决高度与融合导致的扭曲。

**2026-11-05：**固定平面＋高度修正已实现并完成 64 组对照，尚未超过旧 BEV。见[本轮完整结果](BEV_HEIGHT_RESULT_20261105.md)。

**2026-11-04 进展：**下文建议的 4 组 / 2000 步实验已完成，另做了相同样本上的分辨率和固定平面对照。见[最新实验记录与下一步](BEV_FIT_CHECK_20261104.md)。以下保留 10 月的原始实验记录。

更新：2026-10-21。已接通数据、几何、可微模型、监督训练、检查点恢复与独立推理。这是从零训练的小型 LSS 风格原型，不是原始 LSS 的复现，也未接入 SkyDiffusion 扩散模型。

## 当前数据和划分

- 训练根目录：`G:\datasets\WHU_OMVS\train\train`，area1/4/5/6 各抽取 16 组，共 64 组。
- 训练清单：`G:\datasets\WHU_OMVS\train_baseline_64_20261021_v2\train_manifest.json`。
- 验证根目录：`G:\datasets\WHU_OMVS\test\test`，使用 area2 的 20 组。
- 验证清单：`G:\datasets\WHU_OMVS\geometry_validation_20_20261020\manifest.json`。
- area3 作为最终保留测试区域，本轮未用于训练或评估。数据包叫 test，不代表其中 area2 不能在明确协议下用作验证；论文需公开该自定义协议。

每组清单保留 3 个斜视源图；当前模型只读取第 1 个。视角选择基于相机和固定世界高度平面 750，不使用目标 RGB、逐样本真实深度或官方匹配分数。训练 RGB 用于重建损失；真实源深度仅用于训练损失。推理读取源 RGB 和已知源/目标相机参数，不读取目标 RGB 或 EXR 深度。

四个训练区域的代表样本完成真实深度重投影：栅格覆盖率分别约 91.00%、81.59%、64.41%、85.47%；有投影且目标深度有效区域内，误差小于 1 原始单位的比例约 99.98%、99.04%、98.11%、99.99%。这仅是四组代表样本的几何诊断，不是 64 组全量重投影结果，也不是预测深度指标。详细记录在清单旁的 preparation.json，预览为 area*.jpg。

## 模型和本轮设置

源图 → CNN 特征及预测深度分布 → 可微三线性 splat 到保留高度层的体素 → 沿目标相机射线采样并聚合高度 → RGB 解码。

目标是指定相机的透视下视 RGB，并非严格正射影像。目标 K 和位姿是推理前提。原型已经保留高度层，后续不能把“加入高度层”本身作为相对本基线的新贡献。

本轮设置：96×192 图像、batch 1、48 个深度中心覆盖 [180,360]、24 层世界高度覆盖 [700,850]、96×96 XY 网格、XY 边长 128。单位沿用数据文件，未经独立确认不标为米。训练样本源深度抽样范围约 215.87～336.10，世界高度约 721.45～801.97；这是隔 32 个有效像素抽样的统计，不是全数据极值。场景边界和固定平面假设需要在迁移时重新核查。

参数量 34,312；AdamW，学习率 0.001，RGB L1 + 0.1 × 源深度分箱交叉熵。深度标签在特征网格位置取样，不混合物体边界深度。训练和验证按整幅 RGB 计算 L1、逐图 PSNR 后取均值，不使用几何支持掩码筛选好像素。

## 已实际运行的结果

| 实验 | 训练 PSNR 初始→结束 | 验证 PSNR 初始→结束 | 说明 |
|---|---:|---:|---|
| 4 组，200 步 | 13.92→19.53 dB | 15.73→15.16 dB | 小样本能学习，但尚未充分拟合，验证无改善 |
| 64 组，300 步 | 14.14→18.17 dB | 15.73→18.27 dB | 完成短程链路检查，尚未收敛 |

64 组实验的训练 L1：0.17679→0.10506，验证 L1：0.14523→0.10172。使用训练集全局平均颜色填满整幅验证图的简单参考 PSNR 为 15.18 dB；它只用于检查明显退化，不是正式算法基线。

**目视结果仍然是模糊色块和条带，建筑轮廓、道路和细节没有可靠恢复。** 数值改善说明出现学习信号，不能据此宣称学到了准确几何、实现了高质量视角转换或证明研究创新有效。4 组实验也不能称为“过拟合检查完全通过”。

结果相对本项目目录：

- `training_runs/bev_train64_20261021/summary.json`：64 组指标。
- `training_runs/bev_train64_20261021/val_step_000300.png`：左为源图，中为预测，右为目标；按清单顺序展示前 4 组，并非人工挑选最优样本。
- `training_runs/bev_train64_20261021/last.pt`：第 300 步模型、优化器和随机数状态。
- `training_runs/bev_overfit4_20261021/`：4 组拟合检查。
- `training_runs/bev_smoke_20261021/`：真实 GPU 冒烟测试，先跑 2 步，再从检查点恢复到第 3 步。

本机 RTX 3050 Laptop 上，batch 1 的 PyTorch 峰值已分配张量显存约 113.39 MiB；这不包含 CUDA 上下文及其他程序占用，不能视为整机总显存需求。耗时字段从首次评估之后起算，不含磁盘加载及模型启动。CUDA scatter_add 存在非确定性，恢复不承诺逐位一致。

16 项单元测试已通过，包括投影/遮挡、缩放后的射线、数据划分/泄漏、无真值推理、splat 概率质量、RGB 损失到深度头的梯度、位姿影响输出、检查点及优化器恢复、无效深度处理。合成测试与短程训练通过，不等于实际重建质量达标。

64/64 组训练样本的三视角 DataLoader 已在监督模式和无监督读取模式分别遍历通过（batch 2，192×384），记录在训练清单旁的 loader_check.json。使用第 300 步检查点的独立推理也已完成 area2 的全部 20 组，结果在 `training_runs/bev_train64_20261021/inference_val20/`，编号与样本对应关系见 predictions.json；该路径不读取目标 RGB 或任何 EXR。

## 如何复现

在 PowerShell 中运行。已有结果目录受保护，重跑请换输出目录名。

```powershell
Set-Location 'F:\stage_one\skydiffusion-main\skydiffusion-main'
$bevPython = 'F:\anconda\envs\skydiffusion\python.exe'
$bevArgs = @(
  '--train-root', 'G:\datasets\WHU_OMVS\train\train',
  '--train-manifest', 'G:\datasets\WHU_OMVS\train_baseline_64_20261021_v2\train_manifest.json',
  '--val-root', 'G:\datasets\WHU_OMVS\test\test',
  '--val-manifest', 'G:\datasets\WHU_OMVS\geometry_validation_20_20261020\manifest.json'
)

# 重新做 4 组拟合检查；可先延长到 2000 步，检查能否恢复空间结构。
& $bevPython bev_train.py @bevArgs --output training_runs\bev_overfit4_next --limit-train 4 --steps 2000 --eval-every 200

# 重新做 64 组短程训练：
& $bevPython bev_train.py @bevArgs --output training_runs\bev_train64_repeat --steps 300 --eval-every 100

# 从本轮 300 步继续到总计 1000 步；配置和数据清单必须与检查点匹配。
& $bevPython bev_train.py @bevArgs --output training_runs\bev_train64_20261021 --resume training_runs\bev_train64_20261021\last.pt --steps 1000 --eval-every 100

# 使用现有检查点推理，输出目录必须尚不存在。
& $bevPython bev_predict.py --root 'G:\datasets\WHU_OMVS\test\test' --manifest 'G:\datasets\WHU_OMVS\geometry_validation_20_20261020\manifest.json' --split val --checkpoint training_runs\bev_train64_20261021\last.pt --output training_runs\bev_predictions_repeat

# 单元测试：
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
& $bevPython -m unittest discover -s tests -p 'test_bev*.py' -v
```

这些训练命令是不同实验选项，不要求全部顺序运行。续训会更新指定目录中的 last.pt、run_config.json 和 summary.json，日志追加，已有逐步评估文件保留；需要保留第 300 步权重时先另存检查点。此处 2000/1000 步是下一轮建议，并未执行。

训练、推理和加载检查脚本会在自身进程中设置顺序 MKL，避免当前 Windows 环境的 OpenMP 冲突，不修改全局环境或安装依赖。

若要扩大训练清单，运行 `tools/prepare_bev_train.py --root G:\datasets\WHU_OMVS\train\train --output G:\datasets\WHU_OMVS\train_baseline_expanded --per-area 64 --plane-height 750`。这会新建 256 组清单，不下载或修改原始数据。新清单应开始独立实验，不能用于严格恢复旧实验。

## 下一步的顺序和判断依据

1. **先把 4 组拟合做好。** 在相同设置下增加训练步数，查看训练图能否恢复建筑/道路位置，而不只是 PSNR 提升。4 组都学不好，扩大数据会掩盖模型/采样瓶颈。
2. 如果持续条带或模糊，分别检查目标射线支持范围、预测深度、体素采样密度、低分辨率解码的影响；可增加图像/特征分辨率并做明确对照。真实深度可用作单独标注的诊断上限，不能偷偷送入正式推理。
3. 单视角结果具备基本空间结构后，再将清单已有的 3 个源视角融合，固定训练/验证样本、分辨率和训练预算比较。采用对视角顺序不敏感的融合，报告遮挡区与全图指标。
4. 多视角基线稳定后再加入显式可见性、目标视角查询或扩散细化。保留 area3 到最终评估，不用其结果反复选择模型。

目前优先解决基础结构恢复；不应直接进入长时间扩散训练或把当前小样本指标写成论文结论。
