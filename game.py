"""Tic-tac-toe rules, exact evaluation, and neural-guided tree search."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import sqrt
from random import Random
from typing import Callable

LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)


@dataclass(frozen=True)
class Board:
    cells: tuple[int, ...] = (0,) * 9
    player: int = 1

    def outcome(self) -> int | None:
        """Return the winner's mark, zero for a draw, or None during play."""
        for a, b, c in LINES:
            if self.cells[a] and self.cells[a] == self.cells[b] == self.cells[c]:
                return self.cells[a]
        return None if 0 in self.cells else 0

    def legal_moves(self) -> tuple[int, ...]:
        if self.outcome() is not None:
            return ()
        return tuple(i for i, mark in enumerate(self.cells) if mark == 0)

    def play(self, move: int) -> "Board":
        if move not in self.legal_moves():
            raise ValueError("Illegal move")
        cells = self.cells[:move] + (self.player,) + self.cells[move + 1:]
        return Board(cells, -self.player)

    def features(self) -> tuple[int, ...]:
        return tuple(int(cell == mark) for mark in (self.player, -self.player)
                     for cell in self.cells)


@lru_cache(maxsize=None)
def minimax(board: Board) -> int:
    outcome = board.outcome()
    if outcome is not None:
        return outcome * board.player
    return max(-minimax(board.play(move)) for move in board.legal_moves())


def optimal_moves(board: Board) -> tuple[int, ...]:
    value = minimax(board)
    return tuple(move for move in board.legal_moves()
                 if -minimax(board.play(move)) == value)


Evaluator = Callable[[Board], tuple[list[float], float]]


@dataclass
class Node:
    prior: float = 1.0
    visits: int = 0
    total_value: float = 0.0
    children: dict[int, "Node"] = field(default_factory=dict)

    def expand(self, board: Board, priors: list[float]) -> None:
        self.children = {move: Node(priors[move]) for move in board.legal_moves()}

    def score(self, parent_visits: int) -> float:
        # Each child stores its own player's value. The parent wants its negative.
        value = -self.total_value / self.visits if self.visits else 0.0
        return value + 1.5 * self.prior * sqrt(parent_visits) / (1 + self.visits)


def search(board: Board, evaluate: Evaluator, simulations: int,
           noise: Random | None = None) -> list[float]:
    """Return a policy from root visits; optional noise is only for self-play."""
    if simulations < 1 or board.outcome() is not None:
        raise ValueError("Search needs a live board and at least one simulation")
    root = Node(visits=1)
    priors, _ = evaluate(board)
    root.expand(board, priors)
    if noise is not None:
        samples = [noise.gammavariate(0.3, 1.0) for _ in root.children]
        total = sum(samples)
        for child, sample in zip(root.children.values(), samples):
            child.prior = 0.75 * child.prior + 0.25 * sample / total

    for _ in range(simulations):
        position = board
        node = root
        path = [root]
        while node.children:
            move, node = max(node.children.items(),
                             key=lambda item: item[1].score(path[-1].visits))
            position = position.play(move)
            path.append(node)

        outcome = position.outcome()
        if outcome is None:
            priors, value = evaluate(position)
            node.expand(position, priors)
        else:
            value = outcome * position.player
        for node in reversed(path):
            node.total_value += value
            node.visits += 1
            value = -value

    policy = [0.0] * 9
    for move, child in root.children.items():
        policy[move] = child.visits / simulations
    return policy
