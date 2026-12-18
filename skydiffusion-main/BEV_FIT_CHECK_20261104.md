# 4 组单视角拟合检查｜2026-11-04

2026-11-05 更新：文中建议的高度修正实验已完成，见[实际结果与后续判断](BEV_HEIGHT_RESULT_20261105.md)。下文保留当时的计划和证据。

**决定：结束 4 组拟合调试。模型能恢复田块、道路的大致位置，但建筑轮廓仍软，验证区域的边缘经常错位。** 继续单纯增加训练步数或特征分辨率的优先级较低。下一项实验建议回到已有的 64 组训练数据，用固定平面投影作为参照，检验学习局部高度修正能否提高跨区域对齐。

## 实际做了什么

同 4 组训练样本：area1_3874、area4_2279、area5_4913、area6_2348；同 20 组 area2 验证样本。均只读第一个斜视源视角，输入/目标为 96×192；area3 留作最终测试。下表是完整图片的逐图 PSNR 均值，不筛选可见区域。训练样本结果用于检查拟合，不用于判断泛化。

| 方法 | 训练 PSNR | 验证 PSNR | 验证 L1 |
|---|---:|---:|---:|
| 原模型，步幅 4，第 200 步 | 19.53 | 15.16 | 0.1499 |
| 原模型，步幅 4，第 2000 步 | 23.40 | 15.32 | 0.1437 |
| 步幅 2，第 2000 步 | 23.61 | 15.52 | 0.1378 |
| 固定世界高度 750，从源图反向采样，无训练 | 15.35 | 16.71 | 0.1182 |

- 原模型从 10 月第 200 步检查点继续到总计 2000 步，结果另存，旧检查点保留。对照模型按相同种子从零训练 2000 步，仅将源特征和目标读出网格一起从 24×48 调至 48×96；图像尺寸、参数量（34,312）、损失、采样序列、优化器和网格体积配置相同。两组更新步数相同，计算量不同；只有一个种子。
- 固定高度的方法只用源 RGB 和相机，在世界 Z=750 平面相交后读取源图像素；采不到颜色的位置用该源图均色填补。目标 RGB 只在评分时读取。高度 750 沿用既有选样假设，没有用当前验证结果调参。验证平均有 84.34% 的目标像素能按此假设在源图界内取色，“界内”不代表未遮挡或对齐正确。
- [训练图并排对照](training_runs/bev_fit_review_20261104/train_comparison.png)展示全部 4 组；[验证图并排对照](training_runs/bev_fit_review_20261104/val_comparison.png)展示清单前 4 组，验证得分用全部 20 组。各列从左至右为源图、固定平面、原版 200 步、原版 2000 步、加密版 2000 步、目标图。
- 10 月使用 **64** 组训练的原版短程实验在同一验证清单为 **18.27 dB**。它和本次 4 组实验的训练数据量及预算不同；不能据此断定平面方法优于正常训练的模型。

## 模糊和错位来自哪里

1. **没有证据表明这 4 组的目标超出体素盒。** 4 组中有有效目标深度的像素，反投影所得表面点全部落在当前 XYZ 范围内。把盒子中心挪到主图中心射线与平面的交点没有提高这项覆盖。单源真实深度前向投影在当前分辨率仅支持平均 45.69% 的目标栅格，高楼样本约 20%；有投影处的 RGB MAE 为 0.0249。这里既有遮挡也有前向离散采样留下的洞，45.69% 不能解释为实际可见率。[几何对照图](training_runs/bev_diag4_20261104/geometry.png)
2. **训练图的深度和边缘确实学到了一部分。** 步幅 4 从 200 到 2000 步，训练源深度 MAE 从 6.91 降至 2.83（数据原单位），验证从 25.25 降至 23.50。把预测图与目标图相同位置的亮度差分比较，训练梯度余弦从 0.051 提升到 0.259，验证仅从 0.007 到 0.016。它是诊断边缘对齐的辅助指标，不是标准画质评分。
3. **单靠增加采样密度没有解决跨区域错位。** 两个 2000 步模型的验证 PSNR 只差 0.20 dB，验证梯度余弦从 0.016 到约 0.0003；按相同采样位置比较，验证源深度 MAE 从 23.50 到 25.22。固定平面预测的源深度在同一原版网格上验证 MAE 为 14.43。即使在 4 个训练场景记住了颜色/纹理，换到不同地形时，网络也未学会可靠定位。
4. **固定平面提供一个有用但不完整的参照。** 它在部分道路上保留了清楚的纹理；在 area5_4913，高楼附近的纹理清楚但位置明显不对，整图仅 9.67 dB。下一步需区分“纹理锐利”和“屋顶/道路投到了对的位置”。

监督深度只用于损失或单独的诊断，不作为正式模型推理输入。上述判断只适用于这次小样本检查，不代表完整 WHU-OMVS 性能。

## 建议的下一项实验（尚未运行）

1. 固定现有 train64 / area2-val20 清单、首个源视角、分辨率和训练预算，保留原始 BEV 模型及 Z=750 投影两个参照。
2. 在相机几何给出的投影位置上，**学习相对固定平面的局部高度修正**，再从源 RGB 采样。先比较固定高度与可学习高度，检查平地对齐是否维持、建筑边界是否改善。将界外/遮挡区域单独标记，不把它们和有源证据的区域混为一谈。
3. 在相同验证集上同时看全图 PSNR/L1、边缘位置对照以及有源支持区域的结果。确认单视角能稳定对齐后，再用清单中已有的 3 个视角做与 1 视角的同预算比较。这一步不要求连续帧。

## 复现与证据

在内层项目目录使用已有 skydiffusion Python 环境：

```powershell
Set-Location 'F:\stage_one\skydiffusion-main\skydiffusion-main'
$py = 'F:\anconda\envs\skydiffusion\python.exe'
$a = @('--train-root','G:\datasets\WHU_OMVS\train\train',
       '--train-manifest','G:\datasets\WHU_OMVS\train_baseline_64_20261021_v2\train_manifest.json',
       '--val-root','G:\datasets\WHU_OMVS\test\test',
       '--val-manifest','G:\datasets\WHU_OMVS\geometry_validation_20_20261020\manifest.json',
       '--limit-train','4','--steps','2000','--eval-every','200')
& $py bev_train.py @a --resume training_runs/bev_overfit4_20261021/last.pt --output training_runs/repeat_fit_s4
& $py bev_train.py @a --feature-stride 2 --output training_runs/repeat_fit_s2
& $py tools/check_bev_plane_control.py --run-config training_runs/bev_overfit4_20261021/run_config.json --output training_runs/repeat_plane
& $py tools/diagnose_bev_fit.py --run-config training_runs/bev_overfit4_20261021/run_config.json --output training_runs/repeat_geometry
& $py tools/check_bev_fit_metrics.py --checkpoint training_runs/bev_overfit4_20261104/last.pt --expect-step 2000 --output training_runs/repeat_metrics_s4.json
```

上面是可独立复跑的选项；选择未使用过的输出路径。既有证据：[步幅 4 指标](training_runs/bev_overfit4_20261104/summary.json)、[步幅 2 指标](training_runs/bev_overfit4_stride2_20261104/summary.json)、[平面对照逐图指标](training_runs/bev_plane4_20_20261104/scores.json)、[原版深度与边缘](training_runs/bev_fit_metrics_20261104/stride4_step2000.json)、[加密版深度与边缘](training_runs/bev_fit_metrics_20261104/stride2_step2000.json)。19 项 BEV 单元测试通过，包括新增的步幅 2、固定平面已知平移及界外填色检查。
