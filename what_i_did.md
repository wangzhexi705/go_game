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
