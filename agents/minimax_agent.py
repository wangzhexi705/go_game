"""
第三小问（选做）：Minimax 智能体

实现 Minimax + Alpha-Beta 剪枝算法，与 MCTS 对比效果。
可选实现，用于对比不同搜索算法的差异。

参考：《深度学习与围棋》第 3 章
"""

import random

from dlgo.gotypes import Point
from dlgo.goboard import GameState, Move

__all__ = ["MinimaxAgent"]



class MinimaxAgent:
    """
    Minimax 智能体（带 Alpha-Beta 剪枝）。

    属性：
        max_depth: 搜索最大深度
        evaluator: 局面评估函数
    """

    def __init__(self, max_depth=3, evaluator=None):
        self.max_depth = max_depth
        # 默认评估函数（TODO：学生可替换为神经网络）
        self.evaluator = evaluator or self._default_evaluator
        self.cache = GameResultCache()
        self._root_player = None
        self.pass_margin = 0.15

    def select_move(self, game_state: GameState) -> Move:
        """
        为当前局面选择最佳棋步。

        Args:
            game_state: 当前游戏状态

        Returns:
            选定的棋步
        """
        # TODO: 实现 Minimax 搜索，调用 minimax 或 alphabeta
        legal_moves = self._get_ordered_moves(game_state)
        if not legal_moves:
            return Move.pass_turn()

        # 默认优先考虑正常落子，仅在合适时机比较 pass。
        play_moves = [m for m in legal_moves if m.is_play]
        pass_moves = [m for m in legal_moves if m.is_pass]
        candidate_moves = play_moves if play_moves else pass_moves

        self._root_player = game_state.next_player
        best_value = float("-inf")
        best_moves = []

        for move in candidate_moves:
            next_state = game_state.apply_move(move)
            value = self.alphabeta(
                next_state,
                self.max_depth - 1,
                alpha=float("-inf"),
                beta=float("inf"),
                maximizing_player=False,
            )
            if value > best_value:
                best_value = value
                best_moves = [move]
            elif value == best_value:
                best_moves.append(move)

        if pass_moves and self._should_consider_pass(game_state):
            pass_move = pass_moves[0]
            pass_state = game_state.apply_move(pass_move)
            pass_value = self.alphabeta(
                pass_state,
                self.max_depth - 1,
                alpha=float("-inf"),
                beta=float("inf"),
                maximizing_player=False,
            )
            if pass_value >= best_value - self.pass_margin:
                return pass_move

        return random.choice(best_moves) if best_moves else Move.pass_turn()

    def _should_consider_pass(self, game_state: GameState) -> bool:
        if game_state.last_move is not None and game_state.last_move.is_pass:
            return True

        board = game_state.board
        total_points = board.num_rows * board.num_cols
        empties = 0
        for row in range(1, board.num_rows + 1):
            for col in range(1, board.num_cols + 1):
                if board.get(Point(row, col)) is None:
                    empties += 1

        return empties <= max(2, total_points // 6)

    def minimax(self, game_state, depth, maximizing_player):
        """
        基础 Minimax 算法。

        Args:
            game_state: 当前局面
            depth: 剩余搜索深度
            maximizing_player: 是否在当前层最大化（True=我方）

        Returns:
            该局面的评估值
        """
        # TODO: 实现 Minimax
        # 提示：
        # 1. 终局或 depth=0 时返回评估值
        # 2. 如果是最大化方：取所有子节点最大值
        # 3. 如果是最小化方：取所有子节点最小值
        if depth == 0 or game_state.is_over():
            return self.evaluator(game_state)

        moves = self._get_ordered_moves(game_state)
        play_moves = [m for m in moves if m.is_play]
        candidate_moves = play_moves if play_moves else moves

        if maximizing_player:
            value = float("-inf")
            for move in candidate_moves:
                child = game_state.apply_move(move)
                value = max(value, self.minimax(child, depth - 1, False))
            return value

        value = float("inf")
        for move in candidate_moves:
            child = game_state.apply_move(move)
            value = min(value, self.minimax(child, depth - 1, True))
        return value

    def alphabeta(self, game_state, depth, alpha, beta, maximizing_player):
        """
        Alpha-Beta 剪枝优化版 Minimax。

        Args:
            game_state: 当前局面
            depth: 剩余搜索深度
            alpha: 当前最大下界
            beta: 当前最小上界
            maximizing_player: 是否在当前层最大化

        Returns:
            该局面的评估值
        """
        # TODO: 实现 Alpha-Beta 剪枝
        # 提示：在 minimax 基础上添加剪枝逻辑
        # - 最大化方：如果 value >= beta 则剪枝
        # - 最小化方：如果 value <= alpha 则剪枝
        if depth == 0 or game_state.is_over():
            return self.evaluator(game_state)

        cache_key = (game_state.next_player, game_state.board.zobrist_hash())
        cached = self.cache.get(cache_key)
        if cached is not None:
            cached_depth, cached_value, cached_flag = cached
            if cached_depth >= depth:
                if cached_flag == "exact":
                    return cached_value
                if cached_flag == "lower":
                    alpha = max(alpha, cached_value)
                elif cached_flag == "upper":
                    beta = min(beta, cached_value)
                if alpha >= beta:
                    return cached_value

        alpha_orig = alpha
        beta_orig = beta
        moves = self._get_ordered_moves(game_state)
        play_moves = [m for m in moves if m.is_play]
        candidate_moves = play_moves if play_moves else moves

        if maximizing_player:
            value = float("-inf")
            for move in candidate_moves:
                child = game_state.apply_move(move)
                value = max(
                    value,
                    self.alphabeta(child, depth - 1, alpha, beta, False),
                )
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        else:
            value = float("inf")
            for move in candidate_moves:
                child = game_state.apply_move(move)
                value = min(
                    value,
                    self.alphabeta(child, depth - 1, alpha, beta, True),
                )
                beta = min(beta, value)
                if alpha >= beta:
                    break

        if value <= alpha_orig:
            flag = "upper"
        elif value >= beta_orig:
            flag = "lower"
        else:
            flag = "exact"
        self.cache.put(cache_key, depth, value, flag)
        return value

    def _default_evaluator(self, game_state):
        """
        默认局面评估函数（简单版本）。

        学生作业：替换为更复杂的评估函数，如：
            - 气数统计
            - 眼位识别
            - 神经网络评估

        Args:
            game_state: 游戏状态

        Returns:
            评估值（正数对我方有利）
        """
        # TODO: 实现简单的启发式评估
        # 示例：子数差 + 气数差
        if game_state.is_over():
            winner = game_state.winner()
            if winner == self._root_player:
                return 10_000.0
            if winner == self._root_player.other:
                return -10_000.0
            return 0.0

        board = game_state.board
        my_stones = 0
        opp_stones = 0
        my_liberties = 0
        opp_liberties = 0
        seen_strings = set()

        for row in range(1, board.num_rows + 1):
            for col in range(1, board.num_cols + 1):
                point = Point(row, col)
                color = board.get(point)
                if color is None:
                    continue
                string = board.get_go_string(point)
                string_id = id(string)
                if string_id in seen_strings:
                    continue
                seen_strings.add(string_id)

                stones_cnt = len(string.stones)
                libs_cnt = string.num_liberties
                if color == self._root_player:
                    my_stones += stones_cnt
                    my_liberties += libs_cnt
                else:
                    opp_stones += stones_cnt
                    opp_liberties += libs_cnt

        stone_term = my_stones - opp_stones
        liberty_term = my_liberties - opp_liberties
        side_to_move_bonus = (
            0.15 if game_state.next_player == self._root_player else -0.15
        )
        return 1.0 * stone_term + 0.35 * liberty_term + side_to_move_bonus

    def _get_ordered_moves(self, game_state):
        """
        获取排序后的候选棋步（用于优化剪枝效率）。

        好的排序能让 Alpha-Beta 剪掉更多分支。

        Args:
            game_state: 游戏状态

        Returns:
            按启发式排序的棋步列表
        """
        # TODO: 实现棋步排序
        # 提示：优先检查吃子、提子、连络等好棋
        moves = game_state.legal_moves()
        board = game_state.board
        player = game_state.next_player
        opponent = player.other

        play_moves = [m for m in moves if m.is_play]
        pass_moves = [m for m in moves if m.is_pass]
        resign_moves = [m for m in moves if m.is_resign]

        def move_score(move):
            point = move.point
            capture_potential = 0
            local_liberties = 0
            connect_bonus = 0

            for neighbor in point.neighbors():
                if not board.is_on_grid(neighbor):
                    continue
                neighbor_string = board.get_go_string(neighbor)
                if neighbor_string is None:
                    local_liberties += 1
                    continue
                if neighbor_string.color == opponent and neighbor_string.num_liberties == 1:
                    capture_potential += len(neighbor_string.stones)
                elif neighbor_string.color == player:
                    connect_bonus += 1

            center_row = (board.num_rows + 1) / 2.0
            center_col = (board.num_cols + 1) / 2.0
            center_penalty = abs(point.row - center_row) + abs(point.col - center_col)
            return (capture_potential * 30.0) + (local_liberties * 1.6) + (connect_bonus * 1.2) - (0.2 * center_penalty)

        play_moves.sort(key=move_score, reverse=True)
        return play_moves + pass_moves + resign_moves



class GameResultCache:
    """
    局面缓存（Transposition Table）。

    用 Zobrist 哈希缓存已评估的局面，避免重复计算。
    """

    def __init__(self):
        self.cache = {}

    def get(self, zobrist_hash):
        """获取缓存的评估值。"""
        return self.cache.get(zobrist_hash)

    def put(self, zobrist_hash, depth, value, flag='exact'):
        """
        缓存评估结果。

        Args:
            zobrist_hash: 局面哈希
            depth: 搜索深度
            value: 评估值
            flag: 'exact'/'lower'/'upper'（精确值/下界/上界）
        """
        # TODO: 实现缓存逻辑（考虑深度优先替换策略）
        existing = self.cache.get(zobrist_hash)
        if existing is None:
            self.cache[zobrist_hash] = (depth, value, flag)
            return

        old_depth, _old_value, old_flag = existing
        # 深度优先；同深度时 exact 优先覆盖边界值。
        if depth > old_depth or (depth == old_depth and flag == 'exact' and old_flag != 'exact'):
            self.cache[zobrist_hash] = (depth, value, flag)
