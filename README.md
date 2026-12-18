# SkyDiffusion — single-image training

本仓库基于 SkyDiffusion，包含单幅街景到航拍图的训练入口、数据检查、权重初始化和断点恢复功能。原论文与作者信息见[项目说明](skydiffusion-main/README.md)。

## 当前研究思路：保留 curve 的三视角深度引导融合

在 WHU-OMVS 的斜视图转下视图实验中，后续研究沿用 **三视角 + curve + 深度引导（guided）**，关闭 curve 的版本作为消融对照。保留 curve 的理由是，目视对比时，部分场景的屋顶条纹和地块纹理更容易辨认。后续对照同时关注纹理是否清楚，以及它是否落在目标图的正确位置。

当前实现对三个源视角分别取色。每个视角按相机标定将目标像素沿径向曲面投回源图，在投影有效的位置，将源图颜色与单视角分支解码的颜色各取 50%。随后按各视角在目标位置的投影支持量合并三张结果，最后与预测深度引导分支融合。本轮使用 `--panels support --curve-plane-z 750 --curve-rise 3`。[曲面取色实现](skydiffusion-main/bev/baseline.py) · [三视角与 guided 融合实现](skydiffusion-main/bev/output_blend_model.py)

2026-11-26 的冻结权重对照中，Area2 和 Area3 各评估 20 张。开启 curve 后，最终融合图的平均 PSNR 在 Area2 从 21.304 变为 21.085 dB，在 Area3 从 16.300 变为 15.882 dB，逐图分别有 8 张和 5 张提高。这些数值记录了当前参数下的取舍。[本地逐图结果](skydiffusion-main/training_runs/five_panel_curve_20261126_112724/comparison.json) · [屋顶五列图](skydiffusion-main/training_runs/five_panel_curve_20261126_112724/area3/area3_2358.png) · [地块五列图](skydiffusion-main/training_runs/five_panel_curve_20261126_112724/area2/area2_2700.png)

### 在同一 guided 高度面上训练体素高斯

从内层项目目录运行以下命令，可以冻结现有深度模型，在 48 组训练样本上只训练高斯渲染头，并对 Area2、Area3 各 20 张图分别评估原 guided、同批高斯的无序合成、深度排序合成和最终融合。脚本使用本项目已有的 WHU 清单、三视角权重和屋檐标注。

```powershell
python tools/train_guided_voxel_gaussian.py --depth-feature-checkpoint training_runs/depth_feature_residual_20261128_115952_011125/dav2.pt --epochs 3
```

训练输出目录包含 `gaussian.pt`、逐图对照和 `comparison.json`。对已有数据运行 `bev_predict.py` 时，在原三视角预测命令中加上 `--guided-gaussian-checkpoint <训练输出目录>/gaussian.pt`，并使用训练时相同的 `--checkpoint` 和 `--depth-feature-checkpoint`。省略高斯参数即可运行原平均取色基线。

### 细尺度匹配的遮挡加权对照

从内层项目目录运行 `python tools/evaluate_cost_occlusion.py --device cpu`，可用训练区源视角 EXR 校准遮挡概率，并在 Area2、Area3 上复核原等权匹配和遮挡加权的差异。两组共用原深度、DAV2、体素高斯和融合权重。CPU 评测使用确定性归约，避免 CUDA 体素累加在近似同深位置引入重复运行差异。

在 `bev_predict.py`、`bev_guided_image_depth.py` 或双尺度源深度的预测命令中添加 `--cost-visibility-checkpoint <实验目录>/visibility.pt` 即可启用。推理使用源图、标定和预测的粗尺度深度分布。每个候选深度仍保留原有的图内支持计数，多个源视角的匹配残差按可见性重新加权。省略参数使用原等权模型。

## 训练与使用

**在另一台机器上训练：** 请先阅读 [模型下载、文件摆放与 G2A-3 训练命令](skydiffusion-main/SETUP_LOCAL.md)。训练配置使用相对路径；按说明放好 CLIP、SD 1.5 权重和数据集后，无需修改代码。模型、数据集和生成的训练清单不随 Git 提交。

代码位于内层 `skydiffusion-main/`，请从仓库根目录进入该目录后运行命令：

```powershell
cd skydiffusion-main
conda env create -f environment.yaml
conda activate skydiffusion
python skydiffusion_train.py --help
```

- [安装、示例推理与数据准备](skydiffusion-main/README.md)
- [单幅训练、数据格式和恢复训练](skydiffusion-main/TRAINING_SINGLE_IMAGE.md)
- [模型权重准备](skydiffusion-main/models/README.md)
- [评估脚本的依赖与限制](skydiffusion-main/eval/README.md)
- [Apache 2.0 许可证](skydiffusion-main/LICENSE)

仓库包含代码、配置、测试及少量示例图片；完整数据集、模型权重、日志和运行结果不随 Git 发布。模型和第三方组件保留各自的许可证。

当前验证覆盖小模型训练、梯度、保存恢复和示例数据读取，不代表完成真实权重的完整训练、论文指标复现或全新环境安装验证。

## 数据集下载

G2A-3 支持命令行下载：见[PowerShell 下载、断点续传及解压命令](skydiffusion-main/README.md#命令行下载-g2a-3windows-powershell)。也提供了浏览器下载备用方法。命令将文件保存到项目的 `datasets/G2A-3/` 目录。

| 数据集 | 下载入口 | 说明 |
| --- | --- | --- |
| G2A-3 | [Hugging Face 文件列表](https://huggingface.co/datasets/Yejy53/G2A-3/tree/main) | 包含 `History.zip`、`UAV.zip`、`disaster.zip`，可按需下载 |
| CVUSA | [官方数据集页面](https://mvrl.cse.wustl.edu/datasets/cvusa/) | 按官方说明下载街景与卫星配对数据 |
| CVACT | [作者项目 OriCNN](https://github.com/Liumouliu/OriCNN#act-dataset) | 按作者说明申请 ACT_small / ACT_test 数据 |
| VIGOR | [官方项目](https://github.com/Jeff-Zilence/VIGOR) | 按项目 README 中的数据下载说明获取 |

下载与整理步骤、G2A-3 压缩包直链，以及本训练入口支持的数据格式，见[详细数据准备说明](skydiffusion-main/README.md#data-preparation)。已创建 [datasets/](skydiffusion-main/datasets/README.md) 目录及各数据集子目录，供之后下载使用；目前没有下载数据。所有运行命令中的相对路径均以内层项目目录为基准。
