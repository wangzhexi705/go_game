"""
MCTS (蒙特卡洛树搜索) 智能体模板。

学生作业：完成 MCTS 算法的核心实现。
参考：《深度学习与围棋》第 4 章
"""

import math
import random

from dlgo.goboard import GameState, Move
from dlgo.scoring import compute_game_result

__all__ = ["MCTSAgent"]



class MCTSNode:
    """
    MCTS 树节点。


    属性：
        game_state: 当前局面
        parent: 父节点（None 表示根节点）
        children: 子节点列表
        visit_count: 访问次数
        value_sum: 累积价值（胜场数）
        prior: 先验概率（来自策略网络，可选）
    """

    def __init__(self, game_state, parent=None, prior=1.0, move=None):
        self.game_state = game_state
        self.parent = parent
        self.children = []
        self.visit_count = 0
        self.value_sum = 0.0
        self.prior = prior
        self.move = move
        self._expanded = False

    @property
    def value(self):
        """计算平均价值 = value_sum / visit_count，防止除零。"""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_leaf(self):
        """是否为叶节点（未展开）。"""
        return len(self.children) == 0

    def is_terminal(self):
        """是否为终局节点。"""
        return self.game_state.is_over()

    def best_child(self, c=1.414):
        """
        选择最佳子节点（UCT 算法）。

        UCT = value + c * sqrt(ln(parent_visits) / visits)

        Args:
            c: 探索常数（默认 sqrt(2)）

        Returns:
            最佳子节点
        """
        assert self.children, "best_child 只能在有子节点时调用"

        parent_visits = max(1, self.visit_count)

        def uct_score(child):
            if child.visit_count == 0:
                return float("inf")
            exploit = child.value
            explore = c * math.sqrt(
                math.log(parent_visits) / child.visit_count
            )
            return exploit + explore

        return max(self.children, key=uct_score)

    def expand(self):
        """
        展开节点：为所有合法棋步创建子节点。

        Returns:
            新创建的子节点（用于后续模拟）
        """
        if self._expanded:
            if not self.children:
                return self
            unvisited = [child for child in self.children if child.visit_count == 0]
            if unvisited:
                return random.choice(unvisited)
            return random.choice(self.children)

        legal_moves = self.game_state.legal_moves()
        # 在搜索树中不主动扩展 resign，减少无意义分支。
        legal_moves = [move for move in legal_moves if not move.is_resign]

        for move in legal_moves:
            child_state = self.game_state.apply_move(move)
            child_node = MCTSNode(
                game_state=child_state,
                parent=self,
                prior=1.0,
                move=move,
            )
            self.children.append(child_node)

        self._expanded = True
        if not self.children:
            return self
        return random.choice(self.children)

    def backup(self, value):
        """
        反向传播：更新从当前节点到根节点的统计。

        Args:
            value: 从当前局面模拟得到的结果（1=胜，0=负，0.5=和）
        """
        node = self
        current_value = value
        while node is not None:
            node.visit_count += 1
            node.value_sum += current_value
            node = node.parent
            if current_value != 0.5:
                current_value = 1.0 - current_value


class MCTSAgent:
    """
    MCTS 智能体。

    属性：
        num_rounds: 每次决策的模拟轮数
        temperature: 温度参数（控制探索程度）
    """

    def __init__(self, num_rounds=1000, temperature=1.0, rollout_depth=24):
        self.num_rounds = num_rounds
        self.temperature = temperature
        self.rollout_depth = rollout_depth

    def select_move(self, game_state: GameState) -> Move:
        """
        为当前局面选择最佳棋步。

        流程：
            1. 创建根节点
            2. 进行 num_rounds 轮模拟：
               a. Selection: 用 UCT 选择路径到叶节点
               b. Expansion: 展开叶节点
               c. Simulation: 随机模拟至终局
               d. Backup: 反向传播结果
            3. 选择访问次数最多的棋步

        Args:
            game_state: 当前游戏状态

        Returns:
            选定的棋步
        """
        root = MCTSNode(game_state)

        for _ in range(self.num_rounds):
            node = root

            # 1) Selection
            while not node.is_terminal() and not node.is_leaf():
                node = node.best_child(c=self.temperature)

            # 2) Expansion
            if not node.is_terminal():
                node = node.expand()

            # 3) Simulation
            value = self._simulate(node.game_state)

            # 4) Backup
            node.backup(value)

        return self._select_best_move(root)

    def _simulate(self, game_state):
        """
        快速模拟（Rollout）：随机走子至终局。

        【第二小问要求】
        标准 MCTS 使用完全随机走子，但需要实现至少两种优化方法：
        1. 启发式走子策略（如：优先选有气、不自杀、提子的走法）
        2. 限制模拟深度（如：最多走 20-30 步后停止评估）
        3. 其他：快速走子评估（RAVE）、池势启发等

        Args:
            game_state: 起始局面

        Returns:
            从当前玩家视角的结果（1=胜, 0=负, 0.5=和）
        """
        rollout_state = game_state
        start_player = game_state.next_player

        for _ in range(self.rollout_depth):
            if rollout_state.is_over():
                break

            legal_moves = [m for m in rollout_state.legal_moves() if not m.is_resign]

            play_moves = [m for m in legal_moves if m.is_play]
            pass_moves = [m for m in legal_moves if m.is_pass]

            if play_moves:
                capture_moves = [
                    m
                    for m in play_moves
                    if self._is_capture_move(rollout_state, m)
                ]
                if capture_moves:
                    move = random.choice(capture_moves)
                else:
                    safe_moves = [
                        m
                        for m in play_moves
                        if self._has_enough_liberties_after_play(rollout_state, m)
                    ]
                    if safe_moves and random.random() < 0.8:
                        move = random.choice(safe_moves)
                    else:
                        move = random.choice(play_moves)
            elif pass_moves:
                move = pass_moves[0]
            else:
                move = Move.pass_turn()

            rollout_state = rollout_state.apply_move(move)

        # 终局或深度限制后的快速评估
        if rollout_state.is_over():
            winner = rollout_state.winner()
        else:
            winner = compute_game_result(rollout_state).winner

        if winner is None:
            return 0.5
        return 1.0 if winner == start_player else 0.0

    def _select_best_move(self, root):
        """
        根据访问次数选择最佳棋步。

        Args:
            root: MCTS 树根节点

        Returns:
            最佳棋步
        """
        if not root.children:
            root.expand()

        if not root.children:
            return Move.pass_turn()

        best_child = max(
            root.children,
            key=lambda child: (child.visit_count, child.value),
        )
        return best_child.move

    def _is_capture_move(self, game_state, move):
        """启发式：若该手可立即提子，则优先。"""
        if not move.is_play:
            return False

        board = game_state.board
        opponent = game_state.next_player.other
        for neighbor in move.point.neighbors():
            if not board.is_on_grid(neighbor):
                continue
            neighbor_string = board.get_go_string(neighbor)
            if neighbor_string is None:
                continue
            if (
                neighbor_string.color == opponent
                and neighbor_string.num_liberties == 1
            ):
                return True
        return False

    def _has_enough_liberties_after_play(self, game_state, move):
        """启发式：减少明显亏损着法（落子后至少保留 2 口气）。"""
        if not move.is_play:
            return False

        next_state = game_state.apply_move(move)
        new_string = next_state.board.get_go_string(move.point)
        if new_string is None:
            return False
        return new_string.num_liberties >= 2
