# 解耦的分布外评测

[English](./README.md) | [中文](./README_zh.md)

| 文件 | 用途 |
|---|---|
| [`axes.yml`](./axes.yml) | 评测设置与维度 |
| [`base50.txt`](./base50.txt) | 分布内任务 |
| [`unseen_object50.txt`](./unseen_object50.txt) | 未见物体任务 |

每个设置包含 50 个任务，默认每任务 50 个 episode，采用二值成功判定。
汇总输出各 checkpoint/seed 组合的均值与样本标准差。命令见[使用说明](../README_zh.md#使用)。

```
Visual     = mean(BG, Light, Color)
Scene      = mean(Height, Clutter, Camera)
Embodiment = mean(ARX, UR5, Franka)
Task       = mean(NewTask, Lang)
```

`Clean` 与 `Rand` 单独上报，不参与聚合。
