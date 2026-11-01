# Ego2Robot

Code and project page for **Ego2Robot: Scalable Robot Data Synthesis from Egocentric Human Data**.

[English](README.md) | [中文](README_zh.md) | [Project page](https://www-ye.github.io/ego2robot_blog/)

Ego2Robot converts egocentric human manipulation videos into LeRobot-format robot
training data through action retargeting and robot rendering.

The synthesis pipeline lives at the repository root. RoboTwin evaluation is in
[`evaluation/robotwin`](evaluation/robotwin/README.md); use its own environment and run
its commands from that directory.

## Inputs

| Input | Config |
|---|---|
| [EgoDex](https://arxiv.org/abs/2505.11709) | `configs/egodex.yaml` |
| [ViTRA](https://arxiv.org/abs/2510.21571) | `configs/vitra.yaml` |
| [EgoVerse](https://arxiv.org/abs/2604.07607) | `configs/egoverse_mecka.yaml`, `configs/egoverse_scale.yaml` |
| Raw video | `configs/arx.yaml` |

Please cite the source datasets you use alongside this work.

## Pipeline

With hand-pose annotations:

```
base_<source> -> action -> smoothing -> arm_segmentation -> hand_inpaint -> robot_inpaint
```

Raw video:

```
subtask -> depth_pose -> hand -> action -> smoothing -> arm_segmentation -> hand_inpaint -> robot_inpaint
```

## Setup

Requirements: Python 3.12+, CUDA-enabled PyTorch 2.7+, CUDA 12.6+
([SAM 3](https://github.com/facebookresearch/sam3#installation)), `ffmpeg`, and `ffprobe`.

```bash
git clone https://github.com/www-Ye/ego2robot_blog.git
cd ego2robot_blog
conda create -n ego2robot python=3.12 -y
conda activate ego2robot
pip install -e .
```

**Paths.** Set data and model paths in `.env`:

```bash
cp .env.example .env       # fill in the paths, then
set -a; source .env; set +a
```

**Models.** Clone the required repositories into `third_party/`, install their dependencies
and download weights. Then install:

```bash
pip install -e third_party/depth-anything-3
pip install -e third_party/sam3
```

| repo | needed by | env var |
|---|---|---|
| [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) | all `base_*`, `depth_pose` | `DA3_MODEL_DIR`, `DA3_MODEL_ROOT` |
| [SAM 3](https://github.com/facebookresearch/sam3) | `arm_segmentation` | `SAM3_CHECKPOINT` |
| [ProPainter](https://github.com/sczhou/ProPainter) | `hand_inpaint` | `PROPAINTER_ROOT` |
| [AnyHand](https://github.com/chen-si-cs/AnyHand) | `hand` (raw video) | `ANYHAND_ROOT` |
| [WiLoR](https://github.com/rolpotamias/WiLoR) | `hand` backend (raw video) | `WILOR_ROOT` |
| [Dyn-HaMR](https://github.com/ZhengdiYu/Dyn-HaMR) | `hand` temporal refine (raw video) | `DYNHAMR_ROOT`, `DYNHAMR_PYTHON` |

Annotated datasets use the first three models. Dyn-HaMR uses a separate Python environment.

**Raw video.** Install `pip install -e '.[raw-video]'`. For DashScope video annotation,
set `EGO2ROBOT_ALLOW_REMOTE_VLM=1` and `DASHSCOPE_API_KEY`.
With local annotations, omit the `subtask` stage.

**Robot models.** Models in `ego2robot/robot/xml/` are based on
[mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie).
For `configs/arx.yaml`, set `ACONE_SCENE_XML` to the MuJoCo scene and update
`configs/calibration/acone.json` with your camera and robot-base calibration.

## Usage

**1. Run the pipeline.**

```bash
python scripts/run_pipeline.py --config configs/egoverse_mecka.yaml
```

Use `--n-processes N` for parallel processing or `--demo-dir DIR --mode action,smoothing`
for selected stages on one demo. Each demo uses one morphology from `robot_pool`;
`--all-robots` renders every morphology. Outputs:
`training_data_<Robot>_<setup>.npz` and `video_overlay_<Robot>_<setup>.mp4`.

**2. Export to LeRobot.**

Export uses LeRobot 0.3.3 (v2.1 format). `--data_root` contains numbered episode
directories (`0/`, `1/`, ...). Poses use world coordinates; convert them in your
data loader if needed.

```bash
pip install -e '.[lerobot]'
python scripts/convert_to_lerobot.py \
    --data_root /path/to/pipeline_output/dataset \
    --output    /path/to/lerobot_out \
    --dataset_name ego2robot_dataset
```

## Layout

```
ego2robot/
├── pipeline.py       pipeline driver
├── processors/       synthesis pipeline stages
├── models/           DA3 / AnyHand / WiLoR wrappers
├── robot/xml/        MuJoCo scenes
└── utils/            utilities
configs/              one YAML per dataset
scripts/              entry points
evaluation/robotwin/  RoboTwin evaluation
index.html, style.css, assets/  project page
```

## Acknowledgements

Robot assets retain their upstream licenses in the corresponding model directories.
RoboTwin's license is in [`evaluation/robotwin/LICENSE`](evaluation/robotwin/LICENSE).

## Citation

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
