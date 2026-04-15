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
        # 为了性能：不要在每个节点构造时调用 legal_moves()（会枚举全棋盘并做大量深拷贝）。
        # 改为：维护“可尝试候选点（空点）+ pass”，在 expand() 时仅对抽到的少量候选做合法性检查。
        board = game_state.board
        candidates = []
        for row in range(1, board.num_rows + 1):
            for col in range(1, board.num_cols + 1):
                pt = Point(row, col)
                if board.get(pt) is None:
                    candidates.append(pt)
        candidates.append(None)  # None 表示 pass
        self._untried_candidates = candidates

    def has_untried_moves(self) -> bool:
        return bool(self._untried_candidates)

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
        # 使用 PUCT（带先验）替代纯 UCT：
        # score = Q + U
        # Q: 从父节点视角的胜率（child.value 是子节点下一手玩家视角）
        # U: 先验引导的探索项
        best_score = float("-inf")
        best = None
        parent_visits = max(1, self.visit_count)
        sqrt_parent = math.sqrt(parent_visits)

        for child in self.children:
            q = 1.0 - child.value
            u = c * child.prior * (sqrt_parent / (1.0 + child.visit_count))
            score = q + u

            if score > best_score:
                best_score = score
                best = child
        return best

    def expand(self, prior_fn=None):
        """
        展开节点：为所有合法棋步创建子节点。

        Returns:
            新创建的子节点（用于后续模拟）
        """
        # TODO: 实现节点展开
        while self._untried_candidates:
            idx = random.randrange(len(self._untried_candidates))
            pt = self._untried_candidates.pop(idx)
            if pt is None:
                move = Move.pass_turn()
            else:
                move = Move.play(pt)
                if not self.game_state.is_valid_move(move):
                    continue

            next_state = self.game_state.apply_move(move)
            prior = 1.0
            if prior_fn is not None:
                prior = float(prior_fn(self.game_state, move))
            child = MCTSNode(next_state, parent=self, prior=prior, move=move)
            self.children.append(child)
            return child

        return None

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

    def __init__(self, num_rounds=300, temperature=0.0, rollout_max_depth=20):
        self.num_rounds = num_rounds
        self.temperature = temperature
        self.rollout_max_depth = rollout_max_depth
        self.pass_visit_ratio = 0.92
        # rollout/评估缓存（key: (next_player, zobrist_hash)）
        self._eval_cache = {}
        self._eval_cache_max = 50_000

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
                and not node.has_untried_moves()  # 已经没有可扩展候选（fully expanded）
                and node.children
            ):
                node = node.best_child()   # 用 UCT 选择最佳子节点
                
            # Expansion: 若可展开，新增一个子节点
            if not node.is_terminal() and node.has_untried_moves():
                expanded = node.expand(prior_fn=self._prior_for_move)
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
        current_state = game_state
        rollout_player = game_state.next_player

        consecutive_passes = 0

        # 深度截断：让每次 rollout 足够快，从而在相同 rounds 下更强。
        for _depth in range(max(1, int(self.rollout_max_depth))):
            if current_state.is_over():
                break

            move = self._heuristic_rollout_move(current_state)
            current_state = current_state.apply_move(move)

            if move.is_pass:
                consecutive_passes += 1
            else:
                consecutive_passes = 0

            if consecutive_passes >= 2:
                break

        if current_state.is_over():
            return self._evaluate_state(current_state, rollout_player)
        return self._fast_evaluate_state(current_state, rollout_player)

    def _fast_evaluate_state(self, game_state: GameState, player: Player) -> float:
        """非终局时的快速估值（返回 [0,1] 概率），用于深度截断 rollout。"""
        cache_key = (player, game_state.board.zobrist_hash())
        cached = self._eval_cache.get(cache_key)
        if cached is not None:
            return cached

        board = game_state.board
        my_stones = 0
        opp_stones = 0
        my_liberties = 0
        opp_liberties = 0
        seen_strings = set()

        for row in range(1, board.num_rows + 1):
            for col in range(1, board.num_cols + 1):
                pt = Point(row, col)
                color = board.get(pt)
                if color is None:
                    continue
                string = board.get_go_string(pt)
                string_id = id(string)
                if string_id in seen_strings:
                    continue
                seen_strings.add(string_id)

                stones_cnt = len(string.stones)
                libs_cnt = string.num_liberties
                if color == player:
                    my_stones += stones_cnt
                    my_liberties += libs_cnt
                else:
                    opp_stones += stones_cnt
                    opp_liberties += libs_cnt

        stone_term = my_stones - opp_stones
        liberty_term = my_liberties - opp_liberties
        side_to_move_bonus = 0.1 if game_state.next_player == player else -0.1
        raw = 1.0 * stone_term + 0.35 * liberty_term + side_to_move_bonus

        # 将启发式分数映射到 [0,1]，避免回传出现极端值导致学习不稳。
        scale = 6.0
        prob = 1.0 / (1.0 + math.exp(-raw / scale))

        if len(self._eval_cache) >= self._eval_cache_max:
            # 简单随机淘汰，避免无界增长（不追求严格 LRU）。
            for _ in range(200):
                self._eval_cache.pop(next(iter(self._eval_cache)), None)
        self._eval_cache[cache_key] = prob
        return prob

    def _prior_for_move(self, game_state: GameState, move: Move) -> float:
        """扩展时为子节点设置启发式先验（正数）。"""
        if not move.is_play:
            return 0.05

        score = self._move_heuristic_score(game_state, move.point)

        # 压缩到 (0,1] 作为 PUCT prior。
        prior = 1.0 / (1.0 + math.exp(-score))
        return max(0.05, min(1.0, prior))

    def _move_heuristic_score(self, game_state: GameState, point: Point) -> float:
        board = game_state.board
        player = game_state.next_player
        opponent = player.other

        capture_potential = 0
        save_atari = 0
        atari_threat = 0
        local_liberties = 0
        connect_bonus = 0

        for neighbor in point.neighbors():
            if not board.is_on_grid(neighbor):
                continue
            neighbor_string = board.get_go_string(neighbor)
            if neighbor_string is None:
                local_liberties += 1
                continue
            if neighbor_string.color == opponent:
                if neighbor_string.num_liberties == 1 and point in neighbor_string.liberties:
                    capture_potential += len(neighbor_string.stones)
                elif neighbor_string.num_liberties == 2 and point in neighbor_string.liberties:
                    atari_threat += 1
            else:
                connect_bonus += 1
                if neighbor_string.num_liberties == 1 and point in neighbor_string.liberties:
                    save_atari += 1

        center_row = (board.num_rows + 1) / 2.0
        center_col = (board.num_cols + 1) / 2.0
        center_penalty = abs(point.row - center_row) + abs(point.col - center_col)

        score = 0.0
        score += capture_potential * 2.2
        score += save_atari * 1.4
        score += atari_threat * 0.6
        score += local_liberties * 0.25
        score += connect_bonus * 0.15
        score += -0.08 * center_penalty
        return score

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
        board = game_state.board
        total = board.num_rows * board.num_cols

        empties = []
        for r in range(1, board.num_rows + 1):
            for c in range(1, board.num_cols + 1):
                pt = Point(r, c)
                if board.get(pt) is None:
                    empties.append(pt)

        if not empties:
            return Move.pass_turn()

        # 晚盘或对手刚 pass：更倾向于 pass 收官。
        if len(empties) <= total // 8 or (
            game_state.last_move is not None and game_state.last_move.is_pass
        ):
            return Move.pass_turn()

        # 少量随机探索，避免 rollout 过度确定性导致偏差。
        if random.random() < 0.06:
            for _ in range(8):
                pt = random.choice(empties)
                mv = Move.play(pt)
                if game_state.is_valid_move(mv):
                    return mv
            return Move.pass_turn()

        # 先启发式打分，再只验证前若干名的合法性（大幅减少深拷贝次数）。
        scored = sorted(
            empties,
            key=lambda pt: self._move_heuristic_score(game_state, pt),
            reverse=True,
        )

        for pt in scored[:10]:
            mv = Move.play(pt)
            if game_state.is_valid_move(mv):
                return mv

        # 兜底：随机试几个合法点。
        for _ in range(10):
            pt = random.choice(empties)
            mv = Move.play(pt)
            if game_state.is_valid_move(mv):
                return mv

        return Move.pass_turn()

    def _evaluate_state(self, game_state: GameState, player: Player) -> float:
        result = compute_game_result(game_state)
        if result.winner == player:
            return 1.0
        if result.winner == player.other:
            return 0.0
        return 0.5
