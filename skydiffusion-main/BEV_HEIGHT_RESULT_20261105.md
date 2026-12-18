# 固定平面＋学习高度修正：2026-11-05 实验记录

后续三视角实验已完成，最新进展见[三视角一致性实验](BEV_MULTIVIEW_RESULT_20261105.md)。下文保留本轮单视角结果。

**本轮已完成实现、训练与对照。结论：新高度修正模型比固定平面有小幅改善，但未超过旧 BEV 基线，且纹理扭曲明显，不将它替换为主模型。** 真实高度诊断明显改善对齐，支持下一轮检验多视角一致性，而不是继续单靠单张源图猜测高度。三视角模型尚未实现/训练，本轮没有使用 area3。

## 数据和固定实验条件

训练清单保持 64 组（area1/4/5/6 各 16 组），验证仍为 area2 的同 20 组；每组只用第一个斜视源图，图像均为 96×192。三个训练模型使用 batch 1、AdamW、学习率 0.001、weight decay 0.0001、seed 42，相同样本抽样序列，均比较第 2000 步；不挑选验证最优检查点。旧 BEV 从已有第 300 步续训，新模型从固定平面初始化。等步数不等于等算力，单种子与小数据也不足以判断最终性能。

使用相机标定、目标像素射线和每像素世界高度计算源图采样位置。模型输出高度在 [700,850]，初始化严格等于世界 Z=750：

```text
z = 700 + 150 × sigmoid(raw − ln(2))
```

预测器根据固定平面采样后的源 RGB、源图界内标记、采样坐标与目标射线斜率预测 raw。仅将目标射线交点投回源图采样，不设 RGB 生成器；界外像素填当前源图平均颜色。它保留纹理，也可能把纹理投错位置，不能补全被遮挡区域。

两个新模型相同，参数量均为 100,825，唯一训练差别是高度损失权重：

- RGB-only：整图 RGB L1，不使用高度标签进行优化。
- Height-supervised：整图 RGB L1 + 世界高度 MAE / 50。目标 Z-depth 经 K、c2w 转为世界高度后作标签，仅训练与诊断读取。权重 1 和 0 在实验前确定，没有用验证结果挑权重。

旧 BEV 有 34,312 参数，使用源深度分箱监督；因此与旧 BEV 的差异包含结构和监督位置，不能把性能差异全部归因于一个模块。两个新模型互相比才是相同架构的监督消融。

## 同一评估程序的结果

表内均为 CPU 重载第 2000 步检查点后的逐图指标均值。与训练阶段 CUDA 评估有微小数值差异，四舍五入后的结论一致。所有可部署方法的推理仅使用源 RGB 与源/目标相机，均不输入真实深度或目标 RGB。

| 方法 | 训练 PSNR | 验证 PSNR | 验证整图 L1 | 验证固定支持区 PSNR |
|---|---:|---:|---:|---:|
| 固定 Z=750，无训练 | 16.91 | 16.71 | 0.1182 | 16.50 |
| 旧 BEV，2000 步 | 19.28 | **18.39** | **0.0988** | **18.76** |
| 高度修正，仅 RGB 损失 | 17.79 | 17.69 | 0.1038 | 17.65 |
| 高度修正，加入高度监督 | 17.48 | 17.04 | 0.1115 | 16.89 |
| 真实目标高度投影，仅诊断 | 21.28 | 21.70 | 0.0549 | 22.90 |

固定支持区统一采用 Z=750 时在源图界内的目标像素，20 张验证图平均占 84.34%。所有方法使用同一掩码，不按各自预测结果剔除难像素；这项支持并不等于真实可见性。真实高度行不属于模型结果或严格理论上界，不能写成方法性能。

验证世界高度 MAE（原数据单位）为：固定平面 10.28，仅 RGB 9.76，高度监督 9.98。加入目标高度标签没有在当前配置、预算下带来更好验证高度；不能把本次负结果解释为“高度监督必然无用”。

额外诊断：用真实目标表面点与真实源深度做一致性检查，误差不超过 1 原单位的区域平均占验证图 61.95%。在这份共同的、只用于评估的掩码上，真实高度投影 PSNR 为 34.25 dB，旧 BEV 为 19.30 dB，仅 RGB 高度修正为 18.31 dB。这支持几何采样在有一致源证据区域能很好对齐；遮挡、采样误差和视野外仍需另外处理。该掩码使用真值，不可用于正式推理。

## 图像观察与下一项实验

[验证并排图](training_runs/bev_height_comparison_20261105/val_comparison.png)展示清单前 4 组；[训练并排图](training_runs/bev_height_comparison_20261105/train_comparison.png)展示训练清单前 4 组，并非挑选最好结果。列顺序：源图、固定平面、旧 BEV、仅 RGB 高度修正、高度监督修正、真实高度诊断、目标。

旧 BEV 依然模糊，不能因为整图 PSNR 相对高就认为结构已经恢复。新模型纹理较清晰，但屋顶、道路和植被有扭曲；局部高度预测改变采样位置时，可能减小颜色损失却没有给出正确几何。真实高度投影的路沿、屋顶位置更合理，视野外仍保留均色缺口。

下一轮建议采用已经保存在清单中的 3 个斜视图，检验**多视角一致性选择高度**：

1. 给定一组候选高度，把 3 个源视角分别投影到目标相机网格，不读取目标 RGB 参与预测。
2. 在有多个源图支持的位置，比较投影特征的一致性，学习选择高度与融合权重；显式记录支持数及无支持区域，避免界外零值被当作一致。
3. 固定 train64/val20、尺寸和预算，对比 1 与 3 视角；同时查看同一支持区域的对齐与全图表现。先验证几何收益，再考虑生成式填补。

这是待验证的下一实验，不保证提升；连续帧不构成前提。当前固定平面与单视角高度代码保留作为对照，area3 继续留作最终测试。

## 代码、检查点和复现

新增 [bev/height.py](bev/height.py)、[bev_height_train.py](bev_height_train.py)、[tools/compare_bev_height.py](tools/compare_bev_height.py)；[bev_predict.py](bev_predict.py)通过检查点 kind 区分旧 BEV 与高度模型。27 项 BEV 单元测试全部通过，涵盖解析投影、与 NumPy 一致性、初始固定平面、高度/网络梯度、无标签输入、界外填色和保存恢复。实际完成 20 张无真实深度输入推理；实际从第 2000 步检查点恢复到 2001 步，结果另存，仅用于恢复检查，不用于性能表。

本轮目录：

- `training_runs/bev_train64_2000_20261105`：旧 BEV 对照。
- `training_runs/bev_height64_w1_20261105`：有高度监督；包含 `inference_val20` 独立推理。
- `training_runs/bev_height64_w0_20261105`：仅 RGB 损失。
- `training_runs/bev_height_comparison_20261105/comparison.json`：校验数据/检查点后产生的逐样本结果、共同区域指标、检查点哈希。
- `training_runs/bev_height_resume_check_20261105`：恢复检查，保留正式第 2000 步检查点不变。

训练器记录源码、清单哈希、参数、随机状态和优化器；CUDA 数值/梯度可能存在非确定性，不承诺逐位复现。下列是复跑选项，需未使用过的输出路径：

```powershell
Set-Location 'F:\stage_one\skydiffusion-main\skydiffusion-main'
$py = 'F:\anconda\envs\skydiffusion\python.exe'
$a = @('--train-root','G:\datasets\WHU_OMVS\train\train',
       '--train-manifest','G:\datasets\WHU_OMVS\train_baseline_64_20261021_v2\train_manifest.json',
       '--val-root','G:\datasets\WHU_OMVS\test\test',
       '--val-manifest','G:\datasets\WHU_OMVS\geometry_validation_20_20261020\manifest.json',
       '--steps','2000','--eval-every','500')
& $py bev_height_train.py @a --height-weight 1 --output training_runs/height_w1_repeat
& $py bev_height_train.py @a --height-weight 0 --output training_runs/height_w0_repeat
& $py bev_train.py @a --resume training_runs/bev_train64_20261021/last.pt --output training_runs/bev_2000_repeat

# 重评本轮正式检查点，不重训：
& $py tools/compare_bev_height.py --bev-checkpoint training_runs/bev_train64_2000_20261105/last.pt --height-checkpoint training_runs/bev_height64_w1_20261105/last.pt --no-height-checkpoint training_runs/bev_height64_w0_20261105/last.pt --expect-step 2000 --output training_runs/height_comparison_repeat

# 推理无需真实深度和目标 RGB：
& $py bev_predict.py --root 'G:\datasets\WHU_OMVS\test\test' --manifest 'G:\datasets\WHU_OMVS\geometry_validation_20_20261020\manifest.json' --split val --checkpoint training_runs/bev_height64_w1_20261105/last.pt --output training_runs/height_inference_repeat
```
