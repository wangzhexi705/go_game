# 围棋 AI 作业（Project 1）

汪哲悉 2023012222 自35

* 本项目在github上开源，地址：https://github.com/wangzhexi705/go_game

这是我的《人工智能原理》课程作业项目，实现了一个简化围棋环境下的多种 AI 对弈策略，用于比较不同搜索方法的效果。

## 已实现内容

- `RandomAgent`：随机合法落子基线。
- `MCTSAgent`：蒙特卡洛树搜索（MCTS）智能体。
- `MinimaxAgent`：Minimax + Alpha-Beta 剪枝智能体。
- 命令行对弈与批量统计：`play.py`。
- PyQt 图形界面对弈：`play_gui.py`。

## 运行方式

1. 安装依赖（GUI 可选）：

```bash
pip install PyQt6
```

2. 命令行运行：

```bash
python play.py --agent1 mcts --agent2 random --size 5
python play.py --agent1 minimax --agent2 mcts --size 5 --games 10 --quiet
```

3. 启动图形界面：

```bash
python play_gui.py
```

## 项目结构

- `agents/`：三类智能体实现（`random` / `mcts` / `minimax`）。
- `dlgo/`：围棋核心规则与棋盘逻辑。
- `play.py`：命令行对弈入口。
- `play_gui.py`：GUI 对弈入口。
- `report.md`：作业说明与实现记录。

## 说明

本项目主要用于课程实验与算法对比，不追求完整职业级围棋引擎能力。
