# Ego2Robot

**Ego2Robot: Scalable Robot Data Synthesis from Egocentric Human Data** 的代码与项目主页。

[English](README.md) | [中文](README_zh.md) | [项目主页](https://www-ye.github.io/ego2robot_blog/)

Ego2Robot 通过动作重定向和机器人渲染，将第一视角人类操作视频转换为 LeRobot 格式的机器人训练数据。

合成流水线位于仓库根目录，RoboTwin 评测位于
[`evaluation/robotwin`](evaluation/robotwin/README_zh.md)。评测使用独立环境，
相关命令在该子目录下执行。

## 输入数据

| 输入 | 配置 |
|---|---|
| [EgoDex](https://arxiv.org/abs/2505.11709) | `configs/egodex.yaml` |
| [ViTRA](https://arxiv.org/abs/2510.21571) | `configs/vitra.yaml` |
| [EgoVerse](https://arxiv.org/abs/2604.07607) | `configs/egoverse_mecka.yaml`、`configs/egoverse_scale.yaml` |
| 原始视频 | `configs/arx.yaml` |

请同时引用所用的源数据集。

## 流水线

带手部姿态标注：

```
base_<source> -> action -> smoothing -> arm_segmentation -> hand_inpaint -> robot_inpaint
```

原始视频：

```
subtask -> depth_pose -> hand -> action -> smoothing -> arm_segmentation -> hand_inpaint -> robot_inpaint
```

## 环境准备

依赖：Python 3.12+、CUDA 版 PyTorch 2.7+、CUDA 12.6+
（[SAM 3](https://github.com/facebookresearch/sam3#installation)）、`ffmpeg` 和 `ffprobe`。

```bash
git clone https://github.com/www-Ye/ego2robot_blog.git
cd ego2robot_blog
conda create -n ego2robot python=3.12 -y
conda activate ego2robot
pip install -e .
```

**路径。** 在 `.env` 中填写数据和模型路径：

```bash
cp .env.example .env       # 填好路径后
set -a; source .env; set +a
```

**模型。** 将所需仓库 clone 到 `third_party/`，按各项目说明安装依赖并下载权重，然后执行：

```bash
pip install -e third_party/depth-anything-3
pip install -e third_party/sam3
```

| 仓库 | 用于 | 环境变量 |
|---|---|---|
| [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) | 所有 `base_*`、`depth_pose` | `DA3_MODEL_DIR`、`DA3_MODEL_ROOT` |
| [SAM 3](https://github.com/facebookresearch/sam3) | `arm_segmentation` | `SAM3_CHECKPOINT` |
| [ProPainter](https://github.com/sczhou/ProPainter) | `hand_inpaint` | `PROPAINTER_ROOT` |
| [AnyHand](https://github.com/chen-si-cs/AnyHand) | `hand`（原始视频） | `ANYHAND_ROOT` |
| [WiLoR](https://github.com/rolpotamias/WiLoR) | `hand` 后端（原始视频） | `WILOR_ROOT` |
| [Dyn-HaMR](https://github.com/ZhengdiYu/Dyn-HaMR) | `hand` 时序优化（原始视频） | `DYNHAMR_ROOT`、`DYNHAMR_PYTHON` |

带标注数据使用前三个模型。Dyn-HaMR 使用独立 Python 环境。

**原始视频。** 安装 `pip install -e '.[raw-video]'`。
使用 DashScope 视频标注时，设置 `EGO2ROBOT_ALLOW_REMOTE_VLM=1` 和 `DASHSCOPE_API_KEY`；
使用本地标注时，去掉 `subtask` 阶段。

**机器人模型。** 模型位于 `ego2robot/robot/xml/`，基于
[mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)。
使用 `configs/arx.yaml` 时，通过 `ACONE_SCENE_XML` 指定 MuJoCo 场景，
并在 `configs/calibration/acone.json` 中填写当前装置的相机和机器人基座标定。

## 使用

**1. 运行流水线。**

```bash
python scripts/run_pipeline.py --config configs/egoverse_mecka.yaml
```

`--n-processes N` 设置并行数；`--demo-dir DIR --mode action,smoothing` 处理单个 demo 的指定阶段。
默认每个 demo 从 `robot_pool` 选择一个形态，`--all-robots` 渲染全部形态。
输出为 `training_data_<Robot>_<setup>.npz` 和 `video_overlay_<Robot>_<setup>.mp4`。

**2. 导出为 LeRobot。**

使用 LeRobot 0.3.3（v2.1 格式）。`--data_root` 下应包含 `0/`、`1/` 等 episode 目录。
导出位姿使用世界坐标，按模型需要在数据加载器中转换。

```bash
pip install -e '.[lerobot]'
python scripts/convert_to_lerobot.py \
    --data_root /path/to/pipeline_output/dataset \
    --output    /path/to/lerobot_out \
    --dataset_name ego2robot_dataset
```

## 目录结构

```
ego2robot/
├── pipeline.py       流水线调度
├── processors/       合成流水线各阶段
├── models/           DA3 / AnyHand / WiLoR 封装
├── robot/xml/        MuJoCo 场景
└── utils/            工具函数
configs/              每个数据集一个 YAML
scripts/              入口脚本
evaluation/robotwin/  RoboTwin 评测
index.html, style.css, assets/  项目主页
```

## 致谢

机器人资源的上游许可证保留在对应模型目录中。RoboTwin 许可证位于
[`evaluation/robotwin/LICENSE`](evaluation/robotwin/LICENSE)。

## 引用

```bibtex
@article{wang2026ego2robot,
  title={Ego2Robot: Scalable Robot Data Synthesis from Egocentric Human Data},
  author={Wang, Ye and Lin, Pei and Chen, Xiong-Hui and Yuan, Haoqi and Liang, Zhixuan
          and Huang, Yiyang and Chen, Anzhe and Lei, Zixing and Zhang, Jie and Zhang, Tao
          and Li, Haoyang and Zhang, Tong and Xiao, Chenxi and Jiao, Ziyuan and Jin, Qin},
  journal={arXiv preprint arXiv:2608.02580},
  year={2026}
}
```
