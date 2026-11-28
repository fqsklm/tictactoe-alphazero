"""Command-line entry point for training, evaluation, and play."""

from __future__ import annotations

import argparse
from pathlib import Path
from random import Random

import torch

from game import Board, optimal_moves, search
from learning import PolicyValue, initial_model, load_checkpoint, train


def model_player(model, simulations):
    def choose(board):
        policy = search(board, model.evaluate, simulations)
        return max(board.legal_moves(), key=policy.__getitem__)
    return choose


def winning_moves(board: Board) -> tuple[int, ...]:
    return tuple(move for move in board.legal_moves()
                 if board.play(move).outcome() == board.player)


def tactical_player(board, rng):
    wins = winning_moves(board)
    blocks = winning_moves(Board(board.cells, -board.player))
    return rng.choice(wins or blocks or board.legal_moves())


def match(candidate, opponent, openings):
    counts = {1: 0, 0: 0, -1: 0}
    for index, opening in enumerate(openings):
        for seat in (1, -1):
            rng = Random(index)
            board = opening
            while (outcome := board.outcome()) is None:
                move = candidate(board) if board.player == seat else opponent(board, rng)
                board = board.play(move)
            counts[outcome * seat] += 1
    return counts[1], counts[0], counts[-1]


def tactical_positions():
    wins, blocks = [], []
    pending, seen = [Board()], set()
    while pending:
        board = pending.pop()
        if board in seen or board.outcome() is not None:
            continue
        seen.add(board)
        pending.extend(board.play(move) for move in board.legal_moves())
        targets = winning_moves(board)
        if targets:
            wins.append((board, targets))
        else:
            threats = winning_moves(Board(board.cells, -board.player))
            if len(threats) == 1:
                blocks.append((board, threats))
    return wins, blocks


def evaluate(args):
    saved = load_checkpoint(args.checkpoint)
    model = PolicyValue().eval()
    model.load_state_dict(saved["model"])
    initial = initial_model(saved["seed"]).eval()
    candidate = model_player(model, args.simulations)
    baseline = model_player(initial, args.simulations)
    rng = Random(2026)
    openings = [Board().play(first).play(second) for first in range(9)
                for second in range(9) if first != second]
    openings = rng.sample(openings, args.pairs)
    print(f"第 {saved['round']} 轮模型 | 每步 {args.simulations} 次模拟 | 每个开局交换先后手",
          flush=True)
    for name, opponent in (
        ("初始权重", lambda board, rng: baseline(board)),
        ("随机玩家", lambda board, rng: rng.choice(board.legal_moves())),
        ("一步获胜与防守基线", tactical_player),
        ("Minimax", lambda board, rng: rng.choice(optimal_moves(board))),
    ):
        wins, draws, losses = match(candidate, opponent, openings)
        score = (wins + 0.5 * draws) / (wins + draws + losses)
        print(f"{name} | {wins} 胜 {draws} 和 {losses} 负 | 得分率 {score:.1%}", flush=True)

    wins, blocks = tactical_positions()
    tactical_rng = Random(2026)
    for name, family in (("一步获胜", wins), ("唯一一步防守", blocks)):
        positions = tactical_rng.sample(family, 50)
        before_policy = after_policy = before_search = after_search = 0
        for board, targets in positions:
            before, _ = initial.evaluate(board)
            after, _ = model.evaluate(board)
            before_policy += max(board.legal_moves(), key=before.__getitem__) in targets
            after_policy += max(board.legal_moves(), key=after.__getitem__) in targets
            before_search += baseline(board) in targets
            after_search += candidate(board) in targets
        print(f"{name}（50 题） | 网络直出 {before_policy} → {after_policy} "
              f"| 加搜索 {before_search} → {after_search}", flush=True)


def play(args):
    model = PolicyValue().eval()
    model.load_state_dict(load_checkpoint(args.checkpoint)["model"])
    choose = model_player(model, args.simulations)
    human = 1 if args.human == "X" else -1
    board = Board()
    marks = {1: "X", -1: "O"}
    while True:
        squares = [marks.get(mark, str(index + 1)) for index, mark in enumerate(board.cells)]
        print("\n" + "\n---------\n".join(" | ".join(squares[i:i + 3]) for i in (0, 3, 6)))
        outcome = board.outcome()
        if outcome is not None:
            print("和棋" if outcome == 0 else "你赢了" if outcome == human else "AI 赢了")
            return
        if board.player != human:
            move = choose(board)
            print(f"AI 落子 {move + 1}")
        else:
            try:
                reply = input("输入空格上的编号 1–9，或 q 退出：").strip()
            except EOFError:
                return
            if reply.lower() == "q":
                return
            if reply not in {str(move + 1) for move in board.legal_moves()}:
                print("请选择一个空格。")
                continue
            move = int(reply) - 1
        board = board.play(move)


def positive(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return value


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description="3×3 井字棋 AlphaZero 式自弈")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="从随机权重训练或恢复训练")
    training.add_argument("--rounds", type=positive, default=12)
    training.add_argument("--games", type=positive, default=64, help="每轮自弈局数")
    training.add_argument("--updates", type=positive, default=32, help="每轮梯度更新次数")
    training.add_argument("--batch-size", type=positive, default=128)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    training.add_argument("--resume", action="store_true")
    assessment = commands.add_parser("evaluate", help="评估模型和搜索的棋力")
    assessment.add_argument("--pairs", type=positive, default=24, help="交换先后的开局数")
    playing = commands.add_parser("play", help="在终端和 AI 对弈")
    playing.add_argument("--human", choices=("X", "O"), default="X")
    for command, handler in ((training, train), (assessment, evaluate), (playing, play)):
        command.add_argument("--checkpoint", type=Path, default=Path("runs/tictactoe.pt"))
        command.add_argument("--simulations", type=positive, default=32)
        command.set_defaults(handler=handler)
    args = parser.parse_args()
    if args.command == "evaluate" and args.pairs > 72:
        parser.error("--pairs 最多为 72")
    if args.command == "train":
        if args.resume and not args.checkpoint.is_file():
            parser.error("--resume 需要已有的检查点")
        if not args.resume and args.checkpoint.exists():
            parser.error("检查点已存在。使用 --resume，或用 --checkpoint 指定新路径。")
    elif not args.checkpoint.is_file():
        parser.error("找不到检查点。先运行 train，或用 --checkpoint 指定模型路径。")
    args.handler(args)


if __name__ == "__main__":
    main()
