# RoboTwin Disentangled Evaluation

[English](README.md) | [中文](README_zh.md)

## Settings

| Dimension | Settings |
|---|---|
| Visual | background, lighting, robot colour |
| Scene | table height, clutter, camera pose |
| Embodiment | ARX-X5, UR5-WSG, Franka Panda |
| Task | 50 unseen-object tasks, paraphrased instructions |

`Clean` and `Rand` are reported separately. See [settings](eval_suites/axes.yml)
and [protocol](eval_suites/README.md).

## Setup

Python 3.10. See the RoboTwin 2.0
[install guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) for the
environment. Install `ffmpeg`, then run from `evaluation/robotwin/`:

```bash
bash script/_install.sh                  # deps, sapien/mplib patches, curobo
cd assets && python _download.py && unzip -q '*.zip' && rm -rf __MACOSX && cd ..
python script/update_embodiment_config_path.py
python embodiment_alignment/apply.py     # required for the Embodiment dimension
```

## Usage

Set `model_factory: your_module:load_model` in `policy/Your_Policy/deploy_policy.yml`.
The factory takes the config (including `ckpt_setting`) and returns a model with
`reset()` and `predict(observation, state, instruction)`. Predictions are NumPy `(T, 16)`
absolute world-frame EEF actions: `[xyz, quaternion_wxyz, gripper]` per arm, left arm first.

One checkpoint with three evaluation scene seeds:

```bash
python script/eval_disentangled.py --policy Your_Policy --ckpt model_seed0 \
    --axes all --seeds 0 1 2 --gpus 0,1,2,3

python script/aggregate_disentangled.py --policy Your_Policy --ckpt model_seed0 --seeds 0 1 2
```

For three independently fine-tuned models, replace `--ckpt model_seed0` with
`--ckpts model_seed0 model_seed1 model_seed2` in both commands, paired with `--seeds` in order.
The default is 50 episodes per task; use the same `--episodes N` in both commands to change it.

## Acknowledgement

Built on [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin). MIT, as upstream.

```bibtex
@article{chen2025robotwin,
  title={RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain
         Randomization for Robust Bimanual Robotic Manipulation},
  author={Chen, Tianxing and Chen, Zanxin and Chen, Baijun and Cai, Zijian and others},
  journal={arXiv preprint arXiv:2506.18088},
  year={2025}
}
```
