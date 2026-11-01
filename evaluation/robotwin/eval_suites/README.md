# Disentangled out-of-distribution evaluation

[English](./README.md) | [中文](./README_zh.md)

| File | Purpose |
|---|---|
| [`axes.yml`](./axes.yml) | evaluation settings and dimensions |
| [`base50.txt`](./base50.txt) | in-distribution tasks |
| [`unseen_object50.txt`](./unseen_object50.txt) | unseen-object tasks |

Each setting evaluates 50 tasks with 50 episodes per task by default, using binary success.
Results report mean and sample standard deviation across checkpoint/seed pairs.
See the [usage guide](../README.md#usage) for commands.

```
Visual     = mean(BG, Light, Color)
Scene      = mean(Height, Clutter, Camera)
Embodiment = mean(ARX, UR5, Franka)
Task       = mean(NewTask, Lang)
```

`Clean` and `Rand` are reported on their own and are not part of an aggregate.
