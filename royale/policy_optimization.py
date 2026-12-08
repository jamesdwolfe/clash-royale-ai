"""Time-aware return estimation, clipped PPO losses and legal horizontal augmentation."""
from __future__ import annotations

import copy
import numpy as np
import torch


def generalized_advantage(rewards, values, seconds, gamma=.997, lam=.95):
    rewards, values, seconds = [np.asarray(x, np.float64) for x in (rewards, values, seconds)]
    if (rewards.ndim != 1 or rewards.shape != values.shape or rewards.shape != seconds.shape
            or not len(rewards) or not all(np.isfinite(x).all() for x in (rewards, values, seconds))
            or (seconds <= 0).any() or not 0 < gamma <= 1 or not 0 <= lam <= 1):
        raise ValueError("Invalid terminal trajectory for GAE")
    advantage, carry = np.zeros_like(rewards), 0.
    for i in range(len(rewards) - 1, -1, -1):
        next_value = values[i + 1] if i + 1 < len(values) else 0.
        discount = gamma ** seconds[i]
        delta = rewards[i] + discount * next_value - values[i]
        carry = delta + discount * lam ** seconds[i] * carry
        advantage[i] = carry
    return advantage.astype(np.float32), (advantage + values).astype(np.float32)


def clipped_objective(logp, old_logp, advantage, clip=.2):
    ratio = (logp - old_logp).clamp(-20, 20).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()


def return_distribution(targets):
    clipped = targets.clamp(-1, 1)
    return torch.stack(((-clipped).clamp_min(0), 1 - clipped.abs(), clipped.clamp_min(0)), -1)


def mirror_episode(episode):
    """Augment imitation examples only; never reuse mirrored on-policy likelihoods."""
    result = copy.deepcopy(episode)
    for row in result["rows"]:
        for first, second in ((16, 18), (22, 24)):
            row["board"][first:first + 2], row["board"][second:second + 2] = (
                row["board"][second:second + 2].copy(), row["board"][first:first + 2].copy())
        for first, second in ((0, 2), (6, 8)):
            row["context"][first:first + 2], row["context"][second:second + 2] = (
                row["context"][second:second + 2].copy(), row["context"][first:first + 2].copy())
        present = row["entities"][:, 8] > 0
        row["entities"][present, 0] = 1 - row["entities"][present, 0]
        row["entities"][present, 5] *= -1
        if "events" in row:
            known = (row["events"][:, 4] > 0) & (row["events"][:, -1] > 0)
            row["events"][known, 2] = 1 - row["events"][known, 2]
        row["legal"][2:] = row["legal"][2:].reshape(8, 32, 18)[:, :, ::-1].copy().ravel()
    result["actions"] = [a if a < 2 else 2 + (a - 2) // 18 * 18 + 17 - (a - 2) % 18
                         for a in result["actions"]]
    for row, action in zip(result["rows"], result["actions"]):
        if not row["legal"][action]:
            raise ValueError("Mirrored label is illegal")
    return result


def future_targets(rows):
    values, masks = [], []
    for row in rows:
        context, board = row["context"], row["board"]
        values.append([context[i] for i in range(0, 12, 2)] + [board[3], board[28], board[29]])
        masks.append([context[i] for i in range(1, 12, 2)] + [board[4], 1, 1])
    return np.clip(np.asarray(values, np.float32), 0, 1), np.asarray(masks, bool)
