# lao_hu_ji

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

10 臂老虎机（Multi-Armed Bandit）$\varepsilon$-greedy 实验代码，对比**平稳环境（样本均值更新）**与**非平稳环境（固定步长更新）**下的累积奖励与平均胜率变化。

## 文件说明

| 文件 | 环境特性 | 价值更新方式 | 核心参数 |
| --- | --- | --- | --- |
| `1.py` | 平稳环境：10 个臂的中奖率初始化后固定不变 | 样本均值增量更新：`Q += (r - Q) / n` | `arms=10`, `epsilon=0.1`, `steps=1000` |
| `2.py` | 非平稳环境：每步各臂中奖率叠加 `N(0, 0.1²)` 随机游走偏移 | 固定步长指数加权更新：`Q += (r - Q) * alpha` | `arms=10`, `epsilon=0.1`, `alpha=0.8`, `steps=1000` |

两个脚本运行结束后均会打印总奖励，并通过 matplotlib 依次绘制 **累计奖励曲线（total reward）** 与 **平均胜率曲线（rate）**。

## 运行

```bash
uv sync
uv run 1.py
uv run 2.py
```

## 环境依赖

| 依赖 | 版本 |
| --- | --- |
| Python | >= 3.13 |
| numpy | >= 2.5.4 |
| matplotlib | >= 3.11.2 |
