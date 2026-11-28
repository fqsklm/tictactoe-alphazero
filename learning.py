"""The policy/value model and the self-play training loop."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from game import Board, search

Sample = tuple[tuple[int, ...], list[float], int]


class PolicyValue(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(18, 64), nn.ReLU(),
                                   nn.Linear(64, 64), nn.ReLU())
        self.policy = nn.Linear(64, 9)
        self.value = nn.Linear(64, 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(features)
        return self.policy(hidden), self.value(hidden).tanh().squeeze(-1)

    @torch.inference_mode()
    def evaluate(self, board: Board) -> tuple[list[float], float]:
        inputs = torch.tensor([board.features()], dtype=torch.float32)
        logits, value = self(inputs)
        legal = torch.tensor([cell == 0 for cell in board.cells])
        policy = logits[0].masked_fill(~legal, -torch.inf).softmax(dim=0)
        return policy.tolist(), value.item()


def self_play(model: PolicyValue, simulations: int, rng: Random) -> list[Sample]:
    board = Board()
    history = []
    while (outcome := board.outcome()) is None:
        policy = search(board, model.evaluate, simulations, noise=rng)
        history.append((board, policy))
        if len(history) <= 4:
            move = rng.choices(range(9), weights=policy, k=1)[0]
        else:
            move = max(board.legal_moves(), key=policy.__getitem__)
        board = board.play(move)
    return [(position.features(), policy, outcome * position.player)
            for position, policy in history]


def symmetry(mirrored: bool, turns: int) -> tuple[int, ...]:
    """Map each original square to its transformed square."""
    transformed = []
    for square in range(9):
        row, column = divmod(square, 3)
        if mirrored:
            column = 2 - column
        for _ in range(turns):
            row, column = column, 2 - row
        transformed.append(3 * row + column)
    return tuple(transformed)


SYMMETRIES = tuple(symmetry(mirrored, turns) for mirrored in (False, True)
                   for turns in range(4))


def augment(sample: Sample, rng: Random) -> Sample:
    features, policy, value = sample
    mapping = rng.choice(SYMMETRIES)
    augmented_features = [0] * 18
    augmented_policy = [0.0] * 9
    for old, new in enumerate(mapping):
        augmented_features[new] = features[old]
        augmented_features[new + 9] = features[old + 9]
        augmented_policy[new] = policy[old]
    return tuple(augmented_features), augmented_policy, value


def initial_model(seed: int) -> PolicyValue:
    torch.manual_seed(seed)
    return PolicyValue()


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def train(args) -> None:
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    saved = load_checkpoint(args.checkpoint) if args.resume else None
    seed = args.seed if saved is None else saved["seed"]
    model = initial_model(seed).to(device)
    actor = PolicyValue().eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    replay: deque[Sample] = deque(maxlen=20_000)
    rng = Random(seed)
    completed = 0
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        replay.extend(saved["replay"])
        rng.setstate(saved["random_state"])
        completed = saved["round"]

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    print(f"自弈推理 CPU | 参数更新 {device} | 起始轮次 {completed}", flush=True)
    for round_number in range(completed + 1, completed + args.rounds + 1):
        actor.load_state_dict(model.state_dict())
        start = perf_counter()
        games = [self_play(actor, args.simulations, rng) for _ in range(args.games)]
        self_play_seconds = perf_counter() - start
        for game in games:
            replay.extend(game)

        policy_loss_sum = torch.zeros((), device=device)
        value_loss_sum = torch.zeros((), device=device)
        data = list(replay)
        for _ in range(args.updates):
            batch = rng.sample(data, min(len(data), args.batch_size))
            features, target_policy, target_value = zip(*(augment(s, rng) for s in batch))
            inputs = torch.tensor(features, dtype=torch.float32, device=device)
            target_policy = torch.tensor(target_policy, dtype=torch.float32, device=device)
            target_value = torch.tensor(target_value, dtype=torch.float32, device=device)
            logits, value = model(inputs)
            policy_loss = F.cross_entropy(logits, target_policy)
            value_loss = F.mse_loss(value, target_value)
            optimizer.zero_grad(set_to_none=True)
            (policy_loss + value_loss).backward()
            optimizer.step()
            policy_loss_sum += policy_loss.detach()
            value_loss_sum += value_loss.detach()

        temporary = args.checkpoint.with_suffix(args.checkpoint.suffix + ".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "round": round_number, "seed": seed, "replay": data,
                    "random_state": rng.getstate()}, temporary)
        temporary.replace(args.checkpoint)
        positions = sum(map(len, games))
        draws = sum(game[0][2] == 0 for game in games)
        print(f"第 {round_number:02d} 轮 | {positions} 个局面 | {draws}/{len(games)} 盘和棋 "
              f"| 自弈 {positions / self_play_seconds:.1f} 局面/秒 "
              f"| 策略损失 {policy_loss_sum.item() / args.updates:.3f} "
              f"| 价值损失 {value_loss_sum.item() / args.updates:.3f} "
              f"| {perf_counter() - start:.1f} 秒", flush=True)
