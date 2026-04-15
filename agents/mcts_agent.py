"""
MCTS (蒙特卡洛树搜索) 智能体模板。

学生作业：完成 MCTS 算法的核心实现。
参考：《深度学习与围棋》第 4 章
"""

import math
import random

from dlgo.gotypes import Player, Point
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
        # TODO: 初始化其他必要属性
        self.move = move
        legal_moves = list(game_state.legal_moves())
        play_moves = [m for m in legal_moves if m.is_play]
        pass_moves = [m for m in legal_moves if m.is_pass]
        # 树搜索中默认不扩展 resign，避免在浅预算时被低价值动作污染。
        # 同时保留 pass，确保对局能自然收束。
        self.untried_moves = play_moves + pass_moves

    @property
    def value(self):
        """计算平均价值 = value_sum / visit_count，防止除零。"""
        # TODO: 实现价值计算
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
        # TODO: 实现 UCT 选择
        best_score = float("-inf")
        best = None
        parent_visits = max(1, self.visit_count)
        log_parent_visits = math.log(parent_visits)

        for child in self.children:
            if child.visit_count == 0:
                score = float("inf")
            else:
                explore = c * math.sqrt(log_parent_visits / child.visit_count)
                score = (1 - child.value) + explore

            if score > best_score:
                best_score = score
                best = child
        return best

    def expand(self):
        """
        展开节点：为所有合法棋步创建子节点。

        Returns:
            新创建的子节点（用于后续模拟）
        """
        # TODO: 实现节点展开
        if not self.untried_moves:
            return None

        move = self.untried_moves.pop(random.randrange(len(self.untried_moves)))
        next_state = self.game_state.apply_move(move)
        child = MCTSNode(next_state, parent=self, prior=1.0, move=move)
        self.children.append(child)
        return child

    def backup(self, value):
        """
        反向传播：更新从当前节点到根节点的统计。

        Args:
            value: 从当前局面模拟得到的结果（1=胜，0=负，0.5=和）
        """
        # TODO: 实现反向传播
        node = self
        current_value = value
        while node is not None:
            node.visit_count += 1
            node.value_sum += current_value
            current_value = 1.0 - current_value
            node = node.parent


class MCTSAgent:
    """
    MCTS 智能体。

    属性：
        num_rounds: 每次决策的模拟轮数
        temperature: 温度参数（控制探索程度）
    """

    def __init__(self, num_rounds=120, temperature=0.0, rollout_max_depth=20):
        self.num_rounds = num_rounds
        self.temperature = temperature
        self.rollout_max_depth = rollout_max_depth
        self.pass_visit_ratio = 0.92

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
        # TODO: 实现 MCTS 主循环
        root = MCTSNode(game_state)

        if root.is_terminal():
            legal_moves = game_state.legal_moves()
            return legal_moves[0]

        for _ in range(self.num_rounds):
            node = root

            # Selection: 沿树向下，直到遇到可展开节点或终局节点
            while (
                not node.is_terminal()
                and not node.untried_moves
                and node.children
            ):
                node = node.best_child()

            # Expansion: 若可展开，新增一个子节点
            if not node.is_terminal() and node.untried_moves:
                expanded = node.expand()
                if expanded is not None:
                    node = expanded

            # Simulation + Backup
            value = self._simulate(node.game_state)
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
        # TODO: 实现快速模拟（含两种优化策略）
        rollout_player = game_state.next_player
        current_state = game_state

        # 优化1：限制模拟深度，避免每次都rollout到很深终局。
        for _ in range(self.rollout_max_depth):
            if current_state.is_over():
                break
            move = self._heuristic_rollout_move(current_state)
            current_state = current_state.apply_move(move)

        # 若提前截断，则用当前局面静态评估近似终局结果。
        return self._evaluate_state(current_state, rollout_player)

    def _select_best_move(self, root):
        """
        根据访问次数选择最佳棋步。

        Args:
            root: MCTS 树根节点

        Returns:
            最佳棋步
        """
        # TODO: 根据访问次数或价值选择
        if not root.children:
            legal_moves = root.game_state.legal_moves()
            for move in legal_moves:
                if move.is_pass:
                    return move
            return legal_moves[0]

        if self.temperature <= 1e-6:
            play_children = [c for c in root.children if c.move.is_play]
            pass_children = [c for c in root.children if c.move.is_pass]

            if play_children:
                best_play = max(
                    play_children,
                    key=lambda child: (child.visit_count, child.value),
                )
            else:
                best_play = None

            if (
                pass_children
                and self._should_consider_pass(root.game_state)
                and best_play is not None
            ):
                pass_child = max(
                    pass_children,
                    key=lambda child: (child.visit_count, child.value),
                )
                if pass_child.visit_count >= self.pass_visit_ratio * max(
                    1, best_play.visit_count
                ):
                    return pass_child.move

            if best_play is not None:
                return best_play.move

            best_child = max(
                root.children,
                key=lambda child: (child.visit_count, child.value),
            )
            return best_child.move

        # 基于访问次数做温度采样：temperature 越高越探索。
        # 采样时忽略 resign 子节点，避免评测对局中的非必要早认输。
        candidates = [child for child in root.children if not child.move.is_resign]
        if not candidates:
            candidates = root.children

        weights = []
        for child in candidates:
            visits = max(1, child.visit_count)
            weights.append(visits ** (1.0 / self.temperature))
        selected = random.choices(candidates, weights=weights, k=1)[0]
        return selected.move

    def _should_consider_pass(self, game_state: GameState) -> bool:
        # 对手刚 pass 时，允许考虑直接收官。
        if game_state.last_move is not None and game_state.last_move.is_pass:
            return True

        board = game_state.board
        total_points = board.num_rows * board.num_cols
        empties = 0
        for row in range(1, board.num_rows + 1):
            for col in range(1, board.num_cols + 1):
                if board.get(Point(row, col)) is None:
                    empties += 1

        # 晚盘（空点很少）时才把 pass 作为主要候选。
        return empties <= max(2, total_points // 6)

    def _heuristic_rollout_move(self, game_state: GameState) -> Move:
        """启发式rollout策略：优先提子、高气落子，并弱化无意义pass/resign。"""
        legal_moves = game_state.legal_moves()
        play_moves = [move for move in legal_moves if move.is_play]

        if not play_moves:
            for move in legal_moves:
                if move.is_pass:
                    return move
            return random.choice(legal_moves)

        board = game_state.board
        player = game_state.next_player
        opponent = player.other

        # 启发式1：若该点可直接提掉对方“仅剩一口气”的棋串，优先考虑。
        capture_moves = []
        for move in play_moves:
            for neighbor in move.point.neighbors():
                if not board.is_on_grid(neighbor):
                    continue
                neighbor_string = board.get_go_string(neighbor)
                if (
                    neighbor_string is not None
                    and neighbor_string.color == opponent
                    and neighbor_string.num_liberties == 1
                    and move.point in neighbor_string.liberties
                ):
                    capture_moves.append(move)
                    break

        if capture_moves:
            return random.choice(capture_moves)

        best_score = float("-inf")
        best_moves = []

        for move in play_moves:
            # 启发式2：局部“潜在气” + 中央偏好。
            local_liberties = 0
            friendly_neighbors = 0
            for neighbor in move.point.neighbors():
                if not board.is_on_grid(neighbor):
                    continue
                stone = board.get(neighbor)
                if stone is None:
                    local_liberties += 1
                elif stone == player:
                    friendly_neighbors += 1

            center_row = (game_state.board.num_rows + 1) / 2.0
            center_col = (game_state.board.num_cols + 1) / 2.0
            dist_to_center = abs(move.point.row - center_row) + abs(
                move.point.col - center_col
            )

            score = 0.0
            score += local_liberties * 1.8
            score += friendly_neighbors * 0.8
            score += -0.2 * dist_to_center

            if score > best_score:
                best_score = score
                best_moves = [move]
            elif score == best_score:
                best_moves.append(move)

        return random.choice(best_moves)

    def _evaluate_state(self, game_state: GameState, player: Player) -> float:
        result = compute_game_result(game_state)
        if result.winner == player:
            return 1.0
        if result.winner == player.other:
            return 0.0
        return 0.5
