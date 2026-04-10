# 第一、二小问实现说明（Random + MCTS）

本文档详细记录我在本项目第一小问与第二小问中的实现步骤、具体方法与背后原理，便于复现、答辩和报告撰写。

---

## 1. 第一小问：随机 AI（`agents/random_agent.py`）

### 1.1 目标理解

第一小问要求实现一个“合法随机落子”的智能体，核心是：

- 必须只从合法棋步中选择
- 在 5x5 棋盘上可运行
- 用于验证规则系统（合法性、禁入点、终局等）调用是否正确

### 1.2 实现步骤

1. 保留 `RandomAgent` 类结构和 `__init__` 构造函数
2. 在 `select_move(game_state)` 中调用 `game_state.legal_moves()` 获取当前局面全部合法走法
3. 使用 `random.choice(legal_moves)` 均匀随机返回一手
4. 保留 `random_agent(game_state)` 函数接口，兼容 `play.py` 对函数式调用的适配逻辑

### 1.3 代码方法与原理

- 方法：合法集合上均匀采样
- 原理：
  - 围棋规则合法性（包括自杀、劫、落点占用）由 `GameState.is_valid_move()` 与 `GameState.legal_moves()` 统一保证
  - 随机 AI 不重复实现规则，只消费规则引擎输出，减少错误来源
  - 由于 `legal_moves()` 内包含 `pass` 和 `resign`，随机策略会自然覆盖三类动作（落子、停一手、认输）

### 1.4 复杂度与性质

- 单次决策复杂度主要由 `legal_moves()` 决定（遍历棋盘并做合法性判断）
- 选点本身为 $O(1)$
- 策略无棋力，但适合作为：
  - 规则回归测试基线
  - MCTS rollout 的对照策略

---

## 2. 第二小问：MCTS AI（`agents/mcts_agent.py`）

### 2.1 目标理解

第二小问要求实现标准 MCTS 四阶段流程：

1. Selection
2. Expansion
3. Simulation
4. Backup

并且要求至少两种优化提升搜索效率。实现中采用了：

- 启发式 rollout（优先提子、偏好更安全落子）
- rollout 深度限制（默认 24 步）

### 2.2 整体结构设计

实现由两层组成：

- `MCTSNode`：树节点数据结构与节点操作
- `MCTSAgent`：搜索主循环与 rollout 策略

关键统计量：

- `visit_count`：访问次数
- `value_sum`：累计价值（从节点当前执棋方视角）
- `value = value_sum / visit_count`：平均价值

---

## 3. `MCTSNode` 的实现细节

### 3.1 `__init__`

新增并维护了以下状态：

- `move`：父节点走到本节点所对应的棋步，便于最终回传最佳着法
- `_expanded`：标记该节点是否已执行过展开，避免重复创建子节点

### 3.2 `value` 属性

- 若 `visit_count == 0`，返回 `0.0` 防止除零
- 否则返回 `value_sum / visit_count`

这对应 MCTS 中 exploitation 项（经验均值）

### 3.3 `best_child(c)`：UCT 选择

实现了 UCT 公式：

$$
UCT = Q + c \cdot \sqrt{\frac{\ln N}{n}}
$$

其中：

- $Q$：子节点平均价值（`child.value`）
- $N$：父节点访问次数
- $n$：子节点访问次数
- $c$：探索系数（代码里用 `temperature` 传入）

实现策略：

- 未访问子节点直接赋值 `+inf`，确保先探索
- 其余节点按 UCT 分数取最大

### 3.4 `expand()`：展开

展开逻辑：

1. 若已展开过：
   - 优先返回“未访问子节点”
   - 否则随机返回一个已存在子节点
2. 若未展开过：
   - 获取全部合法着法
   - 过滤 `resign`（减少无意义分支）
   - 对每个走法生成 `child_state = apply_move(move)` 与对应 `MCTSNode`
   - 标记 `_expanded = True`
   - 返回一个随机子节点进入 rollout

这样可避免重复建树，且与典型“每轮扩一个可模拟节点”的流程兼容。

### 3.5 `backup(value)`：反向传播

从当前节点沿父指针一路回溯到根：

- `visit_count += 1`
- `value_sum += current_value`
- 每上移一层，若非平局则做视角翻转：`current_value = 1 - current_value`

原因：父子节点的“当前执棋方”互为对手，胜率值需切换视角。

---

## 4. `MCTSAgent` 的实现细节

### 4.1 构造参数

- `num_rounds`：每步搜索仿真轮数
- `temperature`：UCT 探索系数
- `rollout_depth`：rollout 最大深度（优化项之一）

### 4.2 `select_move(game_state)`：主循环

完整执行 `num_rounds` 次：

1. **Selection**：从根开始，反复走 `best_child` 到叶/终局
2. **Expansion**：若非终局，展开并拿到一个待模拟子节点
3. **Simulation**：从该节点执行 `_simulate`
4. **Backup**：将模拟结果回传更新路径统计

循环结束后，调用 `_select_best_move` 选根节点下最佳行动。

### 4.3 `_select_best_move(root)`：最终落子选择

策略：

- 若根还未展开，先展开一次
- 若仍无可走（极端情况），返回 `pass`
- 否则按 `(visit_count, value)` 进行字典序最大化，优先访问次数最高

这符合 MCTS 常见做法：最终决策通常看访问次数而非瞬时价值。

---

## 5. Rollout（模拟）优化方法与原理

第二小问要求至少两种优化，本实现使用了两种明确策略：

### 5.1 优化一：启发式走子（非完全随机）

在 `_simulate` 中，每步优先级：

1. 若存在“立即提子”着法（`_is_capture_move`），优先随机选其一
2. 否则筛“相对安全”着法（落子后本串气数 >= 2，`_has_enough_liberties_after_play`）
3. 以 80% 概率在安全着法中随机，否则在全部落子着法中随机

原理：

- 完全随机 rollout 方差较大，信息效率低
- 提子与保气是围棋局部战斗中的高价值信号
- 轻量启发式可在不引入复杂模型前提下提升 rollout 质量

### 5.2 优化二：限制模拟深度

- rollout 循环最多执行 `rollout_depth` 步（默认 24）
- 若达到上限但未终局，使用 `compute_game_result` 做快速局面评估

原理：

- 全终局 rollout 在围棋上可能很长，计算开销大
- 截断 + 快速评估可显著提升单位时间内模拟次数
- 在小棋盘（5x5）场景中，通常能得到更稳定的时间表现

---

## 6. 辅助启发式函数说明

### 6.1 `_is_capture_move(game_state, move)`

- 检查落点四邻中是否存在对方棋串且该棋串仅剩 1 口气
- 若存在，则该步是潜在提子手，返回 `True`

### 6.2 `_has_enough_liberties_after_play(game_state, move)`

- 先 `apply_move` 得到后继局面
- 读取新落子所在棋串的气数
- 若气数 >= 2，认为该手相对安全

---

## 7. 与作业要求的对照

第一小问：

- 已完成合法随机落子 AI
- 已通过 `play.py` 对弈调用验证

第二小问：

- 已实现 MCTS 四阶段核心流程
- 已实现 README 指定核心方法：
  - `MCTSNode.best_child()`
  - `MCTSNode.expand()`
  - `MCTSNode.backup()`
  - `MCTSAgent.select_move()`
  - `MCTSAgent._simulate()`
- 已加入至少两种 rollout 优化策略
- 已通过 `mcts vs random` 实际对局运行验证可完成终局

---

## 8. 可继续优化的方向（报告可写）

1. 对根节点动作加入 Dirichlet 噪声，提高自对弈多样性
2. 将 rollout 启发式改为可学习策略（轻量策略网络）
3. 引入 RAVE/AMAF 统计加速前期收敛
4. 针对 pass 策略增加更稳健终局触发条件，减少拖长对局
5. 进行并行模拟（多进程）提高单位时间仿真轮数

---

## 9. 小结

- 第一小问完成了“规则驱动的随机基线”
- 第二小问完成了“可运行的标准 MCTS + 两项效率优化”
- 当前实现已具备后续与 Minimax 做性能对比实验的基础
