# 高度与取色因素分离、候选修正实验｜2026-11-05

**2026-11-06 后续：**下文提出的匹配代价排序审查已完成，见[最新诊断与下一步](BEV_MATCHING_COST_RESULT_20261106.md)。以下保留本轮原始记录。

**本轮已经完成因素分离和两项修正训练。发现的候选限制确实存在，但两个新分支都没有提升整体验证效果，保留原实验基线，不替换主模型。** 本轮不下载数据、不使用 area3。所有结果基于同 train64 / area2-val20，小样本、单种子、反复使用的验证集不能当最终论文结论。

## 1. 高度预测与多源取色分别有贡献

冻结同一张高度图后，仅切换第一源取色或三源均色；取色过程中不重新预测高度。工具记录了高度字节哈希，并核对两种渲染使用的高度完全一致。下表为 20 组验证图的整图逐图平均 PSNR：

| 冻结的高度来源 | 仅第一源取色 | 三源取色 |
|---|---:|---:|
| 固定 Z=750 | 16.71 | 17.28 |
| 单视角模型预测 H1 | 16.94 | 17.66 |
| 三视角模型预测 H3 | 17.63 | 18.18 |
| 真实目标高度（仅诊断） | 21.70 | 25.99 |

固定单源取色，H1→H3 提高 0.69 dB；固定 H3，单源→三源取色提高 0.55 dB。沿另一条比较路径，高度收益为 0.52 dB、取色收益为 0.72 dB，说明因素之间有交互，不把这几个差值换成唯一的贡献百分比。

只看第一源已经覆盖的像素，多源取色仍有收益（H1/H3 分别约 +1.02/+0.81 dB），不是仅填补界外空白。[因素交叉图](training_runs/bev_factorial_20261105/val_factorial.png)与[完整指标](training_runs/bev_factorial_20261105/factorial.json)可复核。

## 2. 原候选规则会排除正确高度

原规则：只要某个高度得到两个以上源视角的界内支持，就丢弃该射线上只受一个或零个源视角支持的其他高度。界内支持并不等于表面可见，这条限制会引入偏差。

诊断在 48×96 原生匹配网格进行：从原始目标深度按对应像素中心取最近值，并使用缩放后的 K 转世界高度；不把平均后的深度当真值。验证所有有效 GT 均在 [700,850] 中。

| 三视角验证网格统计 | 结果 |
|---|---:|
| 最近真值高度层被屏蔽 | 24.40% |
| 真值落在可选高度最小～最大范围之外 | 26.29% |
| 相较保留任一源候选，额外不可达比例 | 21.59% |
| 原可行范围导致的最低局部高度绝对误差均值 | 2.605 原单位 |
| 仅限制任一源支持时的该下界 | 0.410 原单位 |

最近高度层被屏蔽，不一定无法用两个其他层的混合表示该高度，因此这里用**真值到可行高度凸包区间的距离**计算下界。它是插值前网格的局部下界，不是最终 96×192 图的 MAE 下界。[审查报告](training_runs/bev_gate_audit_20261105/report.json)含 train/val、单/三视角、逐图掩码和分母定义。

## 3. 插值与简单取色不是唯一瓶颈

同一高度、相同源颜色采样下，用颜色 medoid（选与其他有效源总 L1 距离最小的颜色，平局平均）代替三源均值，验证 PSNR 从 18.18 降到 18.03，未采用。

真实高度诊断的参考结果：

| 三源均色的高度输入 | 验证 PSNR |
|---|---:|
| 原生 96×192 监督高度 | 25.99 |
| 监督深度取最近值到 48×96，转换高度后再插值 | 25.53 |
| 上一行再硬量化到 49 个候选层后插值 | 22.98 |

匹配分辨率的参考损失约 0.46 dB，明显小于预测高度与真实高度的差距。硬量化影响更大，但本模型输出连续期望高度，这不是当前模型的严格上界，也不证明增加候选层一定有效。[参考图](training_runs/bev_render_limits_20261105/val.png)与[指标](training_runs/bev_render_limits_20261105/report.json)均标注真值用途。

## 4. 实际实现并训练的修正

保留旧 strict 模式以兼容旧检查点，新增 `candidate_policy=neutral_missing`：保留所有范围内候选；没有多视角比较证据的高度使用该射线上可比较候选的平均代价，不伪装成零误差。所有候选都无任何源支持的射线仍回到固定平面。此处缺失区域的概率来自先验/网络，不应解释为匹配置信度。

另一个问题是只监督高度期望无法辨别概率形状：真实高度为 750 时，全概率放在 750 与各一半放在 700/800，期望、原高度 L1 和基于期望的 RGB 渲染完全相同。因此在放宽候选的版本上，单独增加相邻两高度层线性软标签 CE，权重预先固定为 0.1。软标签能精确表示两层之间的连续目标高度，不把标签硬量化；无源证据和越界点不参与 CE，覆盖比例记录在训练日志。没有使用目标 RGB 或深度作为推理输入。

两项实验均从零训练 2000 步，保持 64 组、3 视角、96×192、batch 1、AdamW lr=0.001、seed 42、2,197 参数、49 高度层、温度 0.0025、高度 L1 权重 1；第一项只变候选政策，第二项只加 CE。未挑选验证最优步骤或继续扫权重。

| 三视角实验 | 验证 PSNR | 验证整图 L1 | 高度 MAE（原单位） |
|---|---:|---:|---:|
| 原 strict | **18.18** | **0.0925** | **9.47** |
| neutral_missing | 17.92 | 0.0967 | 9.60 |
| neutral_missing + 0.1 软 CE | 17.76 | 0.0986 | 9.59 |

三检查点已完成独立 CPU 同口径评估，原 strict / neutral 的逐图结果与先前评估完全一致。CE 相对 neutral 的验证 PSNR 下降 0.1604 dB，高度 MAE 仅降低 0.0119；训练高度 MAE 降低 0.3579，未转化为验证重建改善。见[完整三分支指标](training_runs/bev_gate_distribution_comparison_20261105/comparison.json)、[验证 RGB 对照](training_runs/bev_gate_distribution_comparison_20261105/val_rgb.png)及[高度对照](training_runs/bev_gate_distribution_comparison_20261105/val_height.png)。

去掉不合理排除后，高度选择空间变宽，单独修正并未自动学会更好的分布。软 CE 消除了目标函数中的一个歧义，但这次训练也没有改善验证结果。**不能将修正逻辑合理等同于方法已经有效。** 不采用这两个分支替换原三视角结果；旧 BEV 18.39 dB 的结果仍保留作跨架构参照，图像本身仍模糊。

下一步建议先检查：在真实高度附近、可见和不可见区域，现有颜色一致性代价能否把正确候选排在前面。如果代价本身偏好错误高度，应先改匹配证据或遮挡处理；如果排序合理，再检查学习容量和优化。暂不扩大长训练或接扩散。这项代价排序审查尚未运行。

## 5. 产物与复现

46 项 BEV 单元测试通过。新增覆盖缺失证据不是零代价、旧配置兼容、候选政策、相邻软标签期望、无效深度与零标签梯度等。CE 分支已经独立推理 20 张验证图，不读目标 RGB 或真实深度。

- [因素分离工具](tools/check_bev_factors.py)
- [候选审查工具](tools/check_bev_candidate_gate.py)
- [取色与分辨率诊断](tools/check_bev_render_limits.py)
- [训练分支共同评估](tools/compare_bev_gate_policy.py)
- [软高度分布损失](bev/height_distribution.py)

新检查点：`training_runs/bev_mv3_neutral_20261105/last.pt`、`training_runs/bev_mv3_neutral_ce_20261105/last.pt`；旧 `bev_mv3_20261105` 保留。评估结果：`training_runs/bev_gate_policy_comparison_20261105` 与 `training_runs/bev_gate_distribution_comparison_20261105`。后者包含三分支逐图配对差值及 RGB/高度图对照。

```powershell
Set-Location 'F:\stage_one\skydiffusion-main\skydiffusion-main'
$py = 'F:\anconda\envs\skydiffusion\python.exe'
$a = @('--train-root','G:\datasets\WHU_OMVS\train\train',
       '--train-manifest','G:\datasets\WHU_OMVS\train_baseline_64_20261021_v2\train_manifest.json',
       '--val-root','G:\datasets\WHU_OMVS\test\test',
       '--val-manifest','G:\datasets\WHU_OMVS\geometry_validation_20_20261020\manifest.json',
       '--num-views','3','--steps','2000','--eval-every','500')
& $py bev_multiview_train.py @a --candidate-policy neutral_missing --output training_runs/neutral_repeat
& $py bev_multiview_train.py @a --candidate-policy neutral_missing --distribution-weight 0.1 --output training_runs/neutral_ce_repeat
```

复跑使用新目录避免覆盖；脚本保留模型配置、源码/数据清单哈希、优化器和随机状态。CPU/GPU 评估有微小浮点差异，不承诺逐位一致。
