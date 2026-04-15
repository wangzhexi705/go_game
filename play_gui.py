"""
PyQt GUI for the Go AI homework project.

Run:
    python play_gui.py

Dependency:
    pip install PyQt6
"""

import sys
import time
from dataclasses import dataclass

from PyQt6.QtCore import QObject, QPointF, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from agents.mcts_agent import MCTSAgent
from agents.minimax_agent import MinimaxAgent
from agents.random_agent import RandomAgent
from dlgo import GameState, Move, Player, Point


@dataclass
class GuiConfig:
    board_size: int = 5
    mcts_rounds: int = 300
    minimax_depth: int = 3


class BoardWidget(QWidget):
    def __init__(self, main_window):
        super().__init__(main_window)
        self.main_window = main_window
        self.margin = 36
        self.setMinimumSize(520, 520)

    def paintEvent(self, _event):
        game_state = self.main_window.game_state
        board = game_state.board
        size = board.num_rows

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        painter.fillRect(self.rect(), QColor(230, 196, 130))

        left, top, cell = self._layout_values(size)

        line_pen = QPen(QColor(35, 35, 35), 2)
        painter.setPen(line_pen)
        for i in range(size):
            x = left + i * cell
            y = top + i * cell
            painter.drawLine(int(x), int(top), int(x), int(top + (size - 1) * cell))
            painter.drawLine(int(left), int(y), int(left + (size - 1) * cell), int(y))

        radius = max(6.0, cell * 0.42)
        for row in range(1, size + 1):
            for col in range(1, size + 1):
                stone = board.get(Point(row, col))
                if stone is None:
                    continue
                x, y = self.main_window.point_to_pixel(row, col)
                if stone == Player.black:
                    painter.setBrush(QColor(20, 20, 20))
                    painter.setPen(QPen(QColor(15, 15, 15), 1))
                else:
                    painter.setBrush(QColor(245, 245, 245))
                    painter.setPen(QPen(QColor(25, 25, 25), 1))
                painter.drawEllipse(QPointF(x, y), radius, radius)

        if game_state.last_move is not None and game_state.last_move.is_play:
            lr, lc = game_state.last_move.point.row, game_state.last_move.point.col
            x, y = self.main_window.point_to_pixel(lr, lc)
            marker_pen = QPen(QColor(220, 40, 40), 2)
            painter.setPen(marker_pen)
            d = max(4.0, cell * 0.15)
            painter.drawLine(int(x - d), int(y), int(x + d), int(y))
            painter.drawLine(int(x), int(y - d), int(x), int(y + d))

    def mousePressEvent(self, event):
        self.main_window.on_board_click(event.position().x(), event.position().y())

    def _layout_values(self, size):
        drawable_w = self.width() - 2 * self.margin
        drawable_h = self.height() - 2 * self.margin
        cell = min(drawable_w, drawable_h) / max(size - 1, 1)
        left = self.margin + (drawable_w - (size - 1) * cell) / 2
        top = self.margin + (drawable_h - (size - 1) * cell) / 2
        return left, top, cell


class AIWorker(QObject):
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, agent, game_state):
        super().__init__()
        self.agent = agent
        self.game_state = game_state

    def run(self):
        try:
            move = self.agent.select_move(self.game_state)
            self.finished.emit(move)
        except Exception as exc:
            self.failed.emit(str(exc))


class GoMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Go AI GUI (PyQt)")

        self.config = GuiConfig()
        self.game_state = GameState.new_game(self.config.board_size)
        self.human_player = Player.black

        self.ai_thread = None
        self.ai_worker = None
        self.ai_busy = False

        # Match (multi-game) state for ai vs ai.
        self.match_active = False
        self.match_target_games = 1
        self.match_games_played = 0
        self.match_results = {Player.black: 0, Player.white: 0, None: 0}
        self.match_total_moves = 0
        self.match_total_time = 0.0
        self.match_agent_choice = {Player.black: None, Player.white: None}
        self._game_start_ts = None
        self._game_move_count = 0
        self._pending_match_advance = False

        self.info_label = QLabel()
        self.board_widget = BoardWidget(self)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["human vs ai", "ai vs ai"])

        self.black_agent_combo = QComboBox()
        self.black_agent_combo.addItems(["mcts", "minimax", "random"])

        self.white_agent_combo = QComboBox()
        self.white_agent_combo.addItems(["mcts", "minimax", "random"])
        self.white_agent_combo.setCurrentText("random")

        self.size_combo = QComboBox()
        self.size_combo.addItems(["5", "9"])
        self.size_combo.setCurrentText(str(self.config.board_size))

        self.side_combo = QComboBox()
        self.side_combo.addItems(["black(human first)", "white(human second)"])

        self.rounds_spin = QSpinBox()
        self.rounds_spin.setRange(50, 5000)
        self.rounds_spin.setSingleStep(50)
        self.rounds_spin.setValue(self.config.mcts_rounds)

        self.games_spin = QSpinBox()
        self.games_spin.setRange(1, 200)
        self.games_spin.setSingleStep(1)
        self.games_spin.setValue(1)

        self.new_btn = QPushButton("New Game")
        self.pass_btn = QPushButton("Pass")
        self.resign_btn = QPushButton("Resign")

        self.new_btn.clicked.connect(self.new_game)
        self.pass_btn.clicked.connect(self.human_pass)
        self.resign_btn.clicked.connect(self.human_resign)
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        self.black_agent_combo.currentTextChanged.connect(self._refresh_status_only)
        self.white_agent_combo.currentTextChanged.connect(self._refresh_status_only)
        self.size_combo.currentTextChanged.connect(self._on_size_changed)
        self.side_combo.currentTextChanged.connect(self._on_side_changed)
        self.rounds_spin.valueChanged.connect(self._refresh_status_only)
        self.games_spin.valueChanged.connect(self._refresh_status_only)

        top = QHBoxLayout()
        top.addWidget(QLabel("Mode"))
        top.addWidget(self.mode_combo)
        top.addWidget(QLabel("Black AI"))
        top.addWidget(self.black_agent_combo)
        top.addWidget(QLabel("White AI"))
        top.addWidget(self.white_agent_combo)
        top.addWidget(QLabel("Board"))
        top.addWidget(self.size_combo)
        top.addWidget(QLabel("MCTS rounds"))
        top.addWidget(self.rounds_spin)
        top.addWidget(QLabel("Games"))
        top.addWidget(self.games_spin)
        top.addWidget(QLabel("Human"))
        top.addWidget(self.side_combo)
        top.addStretch()
        top.addWidget(self.new_btn)
        top.addWidget(self.pass_btn)
        top.addWidget(self.resign_btn)

        root = QVBoxLayout()
        root.addLayout(top)
        root.addWidget(self.info_label)
        root.addWidget(self.board_widget)

        container = QWidget()
        container.setLayout(root)
        self.setCentralWidget(container)

        self.resize(780, 760)
        self._update_mode_controls()
        self._refresh_status_only()
        QTimer.singleShot(0, self.maybe_start_ai_turn)

    def _match_score_text(self) -> str:
        black_wins = self.match_results.get(Player.black, 0)
        white_wins = self.match_results.get(Player.white, 0)
        draws = self.match_results.get(None, 0)
        return f"黑胜: {black_wins}  白胜: {white_wins}  平: {draws}"

    def _reset_match_state(self):
        self.match_active = False
        self.match_target_games = 1
        self.match_games_played = 0
        self.match_results = {Player.black: 0, Player.white: 0, None: 0}
        self.match_total_moves = 0
        self.match_total_time = 0.0
        self.match_agent_choice = {Player.black: None, Player.white: None}
        self._pending_match_advance = False

    def _start_new_game_state(self):
        self.game_state = GameState.new_game(self.config.board_size)
        self._game_start_ts = time.perf_counter()
        self._game_move_count = 0

    def _current_agent_for(self, player):
        if self.match_active and self.match_agent_choice.get(player) is not None:
            selected = self.match_agent_choice[player]
        else:
            selected = (
                self.black_agent_combo.currentText()
                if player == Player.black
                else self.white_agent_combo.currentText()
            )

        if selected == "random":
            return RandomAgent()
        if selected == "minimax":
            return MinimaxAgent(max_depth=self.config.minimax_depth)
        rounds = self.rounds_spin.value()
        return MCTSAgent(num_rounds=rounds)

    def _is_ai_controlled(self, player):
        if self.mode_combo.currentText() == "ai vs ai":
            return True
        return player != self.human_player

    def _refresh_status_only(self):
        if self.game_state.is_over():
            winner = self.game_state.winner()
            winner_name = "draw" if winner is None else winner.name
            if self.match_active:
                self.info_label.setText(
                    f"Game over. Winner: {winner_name}. Round: {self.match_games_played}/{self.match_target_games}. {self._match_score_text()}"
                )
            else:
                self.info_label.setText(f"Game over. Winner: {winner_name}.")
            return
        turn = self.game_state.next_player.name
        mode = self.mode_combo.currentText()
        black_ai = self.black_agent_combo.currentText()
        white_ai = self.white_agent_combo.currentText()
        if self.match_active:
            self.info_label.setText(
                f"Turn: {turn}. Mode: {mode}. Black AI: {black_ai}. White AI: {white_ai}. Round: {self.match_games_played + 1}/{self.match_target_games}. {self._match_score_text()}"
            )
        elif mode == "ai vs ai" and self.games_spin.value() > 1:
            self.info_label.setText(
                f"Turn: {turn}. Mode: {mode}. Black AI: {black_ai}. White AI: {white_ai}. Games: {self.games_spin.value()}."
            )
        else:
            self.info_label.setText(
                f"Turn: {turn}. Mode: {mode}. Black AI: {black_ai}. White AI: {white_ai}."
            )

    def _on_mode_changed(self, _txt):
        self._update_mode_controls()
        self._refresh_status_only()
        QTimer.singleShot(0, self.maybe_start_ai_turn)

    def _update_mode_controls(self):
        human_mode = self.mode_combo.currentText() == "human vs ai"
        ai_mode = self.mode_combo.currentText() == "ai vs ai"
        locked = self.ai_busy or self.match_active
        self.side_combo.setEnabled(human_mode and not locked)
        self.pass_btn.setEnabled(human_mode and not locked)
        self.resign_btn.setEnabled(human_mode and not locked)
        self.games_spin.setEnabled(ai_mode and not locked)

    def _on_size_changed(self, txt):
        self.config.board_size = int(txt)
        self.new_game()

    def _on_side_changed(self, txt):
        self.human_player = Player.black if txt.startswith("black") else Player.white
        if self.mode_combo.currentText() == "human vs ai":
            self.new_game()

    def new_game(self):
        self._cancel_ai_thread()
        self._reset_match_state()

        if self.mode_combo.currentText() == "ai vs ai" and self.games_spin.value() > 1:
            self.match_active = True
            self.match_target_games = self.games_spin.value()
            self.match_agent_choice = {
                Player.black: self.black_agent_combo.currentText(),
                Player.white: self.white_agent_combo.currentText(),
            }

        self._start_new_game_state()
        # Apply control lock immediately for match mode.
        self._set_controls_enabled(True)
        self._refresh_status_only()
        self.board_widget.update()
        QTimer.singleShot(0, self.maybe_start_ai_turn)

    def human_pass(self):
        self._apply_human_move(Move.pass_turn())

    def human_resign(self):
        self._apply_human_move(Move.resign())

    def on_board_click(self, x, y):
        if self.ai_busy:
            return
        if self.game_state.is_over():
            return
        if self._is_ai_controlled(self.game_state.next_player):
            return

        point = self.pixel_to_point(x, y)
        if point is None:
            return
        self._apply_human_move(Move.play(point))

    def _apply_human_move(self, move):
        if self.ai_busy:
            return
        if self.game_state.is_over():
            return
        if self._is_ai_controlled(self.game_state.next_player):
            return
        if not self.game_state.is_valid_move(move):
            self.info_label.setText("Illegal move.")
            return

        self.game_state = self.game_state.apply_move(move)
        self._game_move_count += 1
        self._refresh_status_only()
        self.board_widget.update()
        QTimer.singleShot(0, self.maybe_start_ai_turn)

    def maybe_start_ai_turn(self):
        if self.ai_busy:
            return
        if self.game_state.is_over():
            self._refresh_status_only()
            return
        if not self._is_ai_controlled(self.game_state.next_player):
            self._refresh_status_only()
            return

        self.ai_busy = True
        self._set_controls_enabled(False)
        self.info_label.setText("AI is thinking...")

        agent = self._current_agent_for(self.game_state.next_player)
        self.ai_thread = QThread()
        self.ai_worker = AIWorker(agent, self.game_state)
        self.ai_worker.moveToThread(self.ai_thread)
        self.ai_thread.started.connect(self.ai_worker.run)
        self.ai_worker.finished.connect(self._on_ai_move_ready)
        self.ai_worker.failed.connect(self._on_ai_failed)
        self.ai_worker.finished.connect(self.ai_thread.quit)
        self.ai_worker.failed.connect(self.ai_thread.quit)
        self.ai_thread.finished.connect(self._cleanup_ai_objects)
        self.ai_thread.start()

    def _on_ai_move_ready(self, move):
        if move is None or not self.game_state.is_valid_move(move):
            move = Move.pass_turn()

        self.game_state = self.game_state.apply_move(move)
        self._game_move_count += 1

        max_moves = self.config.board_size * self.config.board_size * 2
        if self._game_move_count > max_moves and not self.game_state.is_over():
            print("[WARN] 步数过多，强制结束（连续两手 pass）")
            self.game_state = self.game_state.apply_move(Move.pass_turn())
            self._game_move_count += 1
            if not self.game_state.is_over():
                self.game_state = self.game_state.apply_move(Move.pass_turn())
                self._game_move_count += 1

        if self.match_active and self.game_state.is_over() and not self._pending_match_advance:
            self._record_match_game_result()
            self._pending_match_advance = True

        self.board_widget.update()
        self._refresh_status_only()

    def _on_ai_failed(self, err):
        QMessageBox.warning(self, "AI Error", f"AI move failed: {err}")

    def _cleanup_ai_objects(self):
        self.ai_busy = False
        self._set_controls_enabled(True)
        if self.ai_worker is not None:
            self.ai_worker.deleteLater()
        if self.ai_thread is not None:
            self.ai_thread.deleteLater()
        self.ai_worker = None
        self.ai_thread = None

        if self.match_active and self._pending_match_advance:
            self._pending_match_advance = False
            if self.match_games_played < self.match_target_games:
                self._start_new_game_state()
                self._refresh_status_only()
                self.board_widget.update()
                QTimer.singleShot(0, self.maybe_start_ai_turn)
                return

            self.match_active = False
            self._set_controls_enabled(True)
            self._show_match_stats()
            return

        QTimer.singleShot(0, self.maybe_start_ai_turn)

    def _cancel_ai_thread(self):
        if self.ai_thread is not None and self.ai_thread.isRunning():
            self.ai_thread.quit()
            self.ai_thread.wait(2000)
        self.ai_busy = False
        self.ai_worker = None
        self.ai_thread = None
        self._pending_match_advance = False
        self._set_controls_enabled(True)

    def _set_controls_enabled(self, enabled):
        # Keep New Game always enabled so user can restart/cancel quickly.
        self.new_btn.setEnabled(True)
        self.mode_combo.setEnabled(enabled and not self.match_active)
        self.pass_btn.setEnabled(enabled)
        self.resign_btn.setEnabled(enabled)
        self.black_agent_combo.setEnabled(enabled and not self.match_active)
        self.white_agent_combo.setEnabled(enabled and not self.match_active)
        self.size_combo.setEnabled(enabled and not self.match_active)
        self.side_combo.setEnabled(enabled)
        self.rounds_spin.setEnabled(enabled and not self.match_active)
        self.games_spin.setEnabled(enabled and not self.match_active)
        self._update_mode_controls()

    def _record_match_game_result(self):
        if self._game_start_ts is None:
            duration = 0.0
        else:
            duration = time.perf_counter() - self._game_start_ts
        winner = self.game_state.winner()

        self.match_results[winner] += 1
        self.match_total_moves += self._game_move_count
        self.match_total_time += duration
        self.match_games_played += 1

    def _show_match_stats(self):
        black_name = self.match_agent_choice.get(Player.black) or self.black_agent_combo.currentText()
        white_name = self.match_agent_choice.get(Player.white) or self.white_agent_combo.currentText()
        games = max(1, self.match_target_games)
        avg_moves = self.match_total_moves / games
        avg_time = self.match_total_time / games

        stats = (
            "\n========== 统计 ==========\n"
            f"对局数: {games}\n"
            f"黑方 ({black_name}) 胜: {self.match_results[Player.black]}\n"
            f"白方 ({white_name}) 胜: {self.match_results[Player.white]}\n"
            f"平局: {self.match_results[None]}\n"
            f"平均步数: {avg_moves:.1f}\n"
            f"平均用时: {avg_time:.2f}s\n"
        )

        print(stats)
        QMessageBox.information(self, "统计", stats.strip())

    def point_to_pixel(self, row, col):
        size = self.game_state.board.num_rows
        left, top, cell = self.board_widget._layout_values(size)
        x = left + (col - 1) * cell
        y = top + (row - 1) * cell
        return x, y

    def pixel_to_point(self, x, y):
        size = self.game_state.board.num_rows
        left, top, cell = self.board_widget._layout_values(size)

        col = round((x - left) / cell) + 1
        row = round((y - top) / cell) + 1

        if not (1 <= row <= size and 1 <= col <= size):
            return None

        px, py = self.point_to_pixel(row, col)
        if ((x - px) ** 2 + (y - py) ** 2) > (cell * 0.45) ** 2:
            return None
        return Point(row, col)

    def closeEvent(self, event):
        self._cancel_ai_thread()
        event.accept()


def main():
    app = QApplication(sys.argv)
    win = GoMainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
