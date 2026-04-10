# 第一小问完成情况：随机 AI

## 我做了哪些改动

1. 完成了 `agents/random_agent.py` 里 `RandomAgent.__init__()` 的占位实现。  
   - 当前随机策略不需要保存内部状态，因此保留最简初始化。

2. 完成了 `agents/random_agent.py` 里 `RandomAgent.select_move()` 的核心逻辑。  
   - 先调用 `game_state.legal_moves()` 获取当前所有合法棋步；
   - 再用 `random.choice(...)` 在合法棋步中等概率随机选择一个返回。

## 为什么这样改

1. 满足作业“随机落子且符合规则”的要求。  
   - 规则合法性由 `GameState.legal_moves()` 与 `is_valid_move()` 保证；
   - 智能体只在该合法集合内采样，不会产生非法棋步。

2. 与题目描述保持一致（包含普通落子、pass、resign）。  
   - `legal_moves()` 内部已经把 `Move.pass_turn()` 和 `Move.resign()` 加入可选集合，
     所以该实现天然覆盖这三类动作。

3. 实现简单、可验证、便于后续扩展。  
   - 第一小问先验证规则调用链与对弈基础设施；
   - 后续实现 MCTS / Minimax 时，可直接替换 `select_move()` 的决策策略。

---

## 第二小问完成情况：MCTS AI

### 我做了哪些改动（第二小问）

1. 在 `agents/mcts_agent.py` 中补全了 `MCTSNode` 的核心数据与方法。  
   - 新增节点属性：`move`（到达该节点的棋步）、`untried_moves`（未展开动作列表）；
   - 实现 `value`：平均价值 `value_sum / visit_count`（防除零）；
   - 实现 `best_child(c)`：基于 UCT 公式选子节点；
   - 实现 `expand()`：从 `untried_moves` 中取一个动作创建子节点；
   - 实现 `backup(value)`：沿父链回传访问次数与价值，且每层做 `value = 1 - value` 视角翻转。

2. 在 `agents/mcts_agent.py` 中补全了 `MCTSAgent.select_move()` 主循环。  
   - 完整实现 Selection -> Expansion -> Simulation -> Backup 四步；
   - 循环执行 `num_rounds` 次后，通过 `_select_best_move()` 返回最终落子。

3. 在 `agents/mcts_agent.py` 中实现了 `_simulate()` 并加入两类优化。  
   - 优化A（启发式走子）：实现 `_heuristic_rollout_move()`，优先提子、优先高气落子，并加入轻量中心偏好；
   - 优化B（限制深度）：在 rollout 中使用 `rollout_max_depth`（默认 24）截断模拟，超深后不再盲目随机走到底。

4. 新增评估辅助函数。  
   - `_evaluate_state()`：调用 `compute_game_result()`，将局面映射为 `1/0/0.5` 的胜负值。

5. 保留了原题目中的 `# TODO` 注释。  
   - 我只在 TODO 注释后补全代码，没有删除这些题目提示，方便你对照作业要求逐项检查。

### 为什么这样改（第二小问）

1. 满足第二小问的必做算法要求。  
   - 已覆盖 MCTS 四步骤：选择、扩展、模拟、反向传播；
   - 结果选择采用“访问次数优先”，符合标准 MCTS 常见做法。

2. 满足“至少两种优化”的明确要求。  
   - 已实现“启发式走子策略（非完全随机）”；
   - 已实现“限制模拟深度（20-30步量级）”，默认 24 步。

3. 在 5x5 棋盘上兼顾效果与实现复杂度。  
   - 启发式仅使用局部可计算特征（提子数、气、中心偏好），实现简单但有效；
   - 深度截断可以显著降低单次 rollout 的时间消耗，提高总模拟轮数利用率。

### 算法原理（简述）

1. UCT 选择（Selection）。  
   - 在树中选择最大化 `Q + c * sqrt(ln(N) / n)` 的子节点；
   - `Q` 利用历史平均价值，`sqrt(ln(N)/n)` 负责探索未充分访问节点。

2. 节点展开（Expansion）。  
   - 叶节点维护 `untried_moves`；
   - 每次从中取一个动作生成新子节点，逐步增大搜索树覆盖范围。

3. 启发式模拟（Simulation）。  
   - 不采用完全随机，而是优先“能提子、落后自身更稳（气更多）”的动作；
   - 这使 rollout 信号噪声更低，通常比纯随机更快收敛。

4. 反向传播（Backup）。  
   - 从叶节点向根累积访问次数与价值；
   - 每回溯一层做 `1 - value`，表示双方对抗视角切换。

5. 截断评估（Depth-limited Rollout）。  
   - 当达到最大深度仍未终局时，使用当前局面的静态评估近似结果，
   - 用更可控的计算预算换取更多模拟次数。

---

## 图形界面完成情况：PyQt GUI

### 我做了哪些改动（图形界面）

1. 新增了 `play_gui.py`，提供可直接运行的 PyQt 图形界面。  
   - 入口命令：`python play_gui.py`；
   - 使用现有规则引擎 `GameState/Move/Point`，不改动底层规则实现。

2. 实现了棋盘绘制和鼠标落子交互。  
   - 通过 `BoardWidget` 绘制网格、黑白棋子；
   - 点击棋盘后映射到 `Point(row, col)`，并调用 `is_valid_move()` 进行合法性检查；
   - 增加“最后一步”红色标记，便于观察对局进展。

3. 实现了完整的人机对弈流程与基础控件。  
   - 支持 `New Game`、`Pass`、`Resign`；
   - 支持选择 AI（`mcts` 或 `random`）、棋盘大小（5/9）、人类执黑或执白；
   - 支持调整 `MCTS rounds` 参数。

4. 为避免 MCTS 计算时卡住界面，加入了后台线程。  
   - 使用 `QThread + AIWorker` 在后台计算 AI 落子；
   - 计算完成后通过信号回传并更新主界面，保证 UI 保持响应。

### 为什么这样改（图形界面）

1. 满足作业“设计必要图形化界面并实现人机对弈”的要求。  
2. 复用现有规则代码，减少重复实现和潜在规则错误。  
3. 使用后台线程保证交互体验，尤其是 MCTS 模拟轮数较大时。  
4. 控件配置尽量覆盖实验需求（算法切换、参数调整、重开对局）。
