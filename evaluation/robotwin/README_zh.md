# RoboTwin 解耦评测

[English](README.md) | [中文](README_zh.md)

## 设置

| 维度 | 设置 |
|---|---|
| Visual | 背景、光照、机器人颜色 |
| Scene | 桌面高度、桌面杂物、相机位姿 |
| Embodiment | ARX-X5、UR5-WSG、Franka Panda |
| Task | 50 个未见物体任务、改写指令 |

`Clean` 与 `Rand` 单独上报。详见[配置](eval_suites/axes.yml)和[评测协议](eval_suites/README_zh.md)。

## 准备

Python 3.10。按 RoboTwin 2.0 的[安装指南](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)准备独立环境，
安装 `ffmpeg`，然后在 `evaluation/robotwin/` 下执行：

```bash
bash script/_install.sh                  # 依赖、sapien/mplib 补丁、curobo
cd assets && python _download.py && unzip -q '*.zip' && rm -rf __MACOSX && cd ..
python script/update_embodiment_config_path.py
python embodiment_alignment/apply.py     # Embodiment 维度必需
```

## 使用

在 `policy/Your_Policy/deploy_policy.yml` 中设置 `model_factory: your_module:load_model`。
该函数接收配置（含 `ckpt_setting`），返回具有 `reset()` 和 `predict(observation, state, instruction)` 的模型。
预测输出为 NumPy `(T, 16)` 世界坐标绝对末端动作，每臂 `[xyz, quaternion_wxyz, gripper]`，左臂在前。

同一个 checkpoint 使用三个评测场景 seed：

```bash
python script/eval_disentangled.py --policy Your_Policy --ckpt model_seed0 \
    --axes all --seeds 0 1 2 --gpus 0,1,2,3

python script/aggregate_disentangled.py --policy Your_Policy --ckpt model_seed0 --seeds 0 1 2
```

评测三个独立微调模型时，将两条命令中的 `--ckpt model_seed0` 换成
`--ckpts model_seed0 model_seed1 model_seed2`，与 `--seeds` 逐项对应。
默认每任务 50 个 episode；修改时，两条命令使用相同的 `--episodes N`。

## 致谢

基于 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) 构建，保留上游 MIT 许可证。

```bibtex
@article{chen2025robotwin,
  title={RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain
         Randomization for Robust Bimanual Robotic Manipulation},
  author={Chen, Tianxing and Chen, Zanxin and Chen, Baijun and Cai, Zijian and others},
  journal={arXiv preprint arXiv:2506.18088},
  year={2025}
}
```
