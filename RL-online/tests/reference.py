"""
The learning code as it was before the speed rewrite, kept to test against.

It evaluates every move of every board, computes everything on the training
device with autograd, and steps each layer's weights separately: slow, but a
direct transcription of the formulas. Only the plumbing around it changed
(the batch is passed in, and noise is not resampled so both versions can use
the same noise).
"""

import torch
import torch.nn as nn

from gpu_game import _SCORE_TABLE_NP, _SLIDE_TABLE_NP, compute_afterstates
from model import encode_boards_gpu_log2
from rewards import action_prior, all_action_rewards, board_quality


class NStepAccumulator:
    def __init__(self, n: int, gamma: float):
        self.n = n
        self.gamma = gamma
        self.buffer: list[tuple] = []

    def push(self, state, action, reward, next_state, done, next_legal_mask) -> list[tuple]:
        self.buffer.append((state, action, reward, next_state, done, next_legal_mask))
        if done:
            ready = [self._transition(i, done=True) for i in range(len(self.buffer))]
            self.buffer.clear()
            return ready
        if len(self.buffer) == self.n:
            ready = [self._transition(0, done=False)]
            self.buffer.pop(0)
            return ready
        return []

    def _transition(self, start: int, done: bool) -> tuple:
        ret = sum(self.gamma ** (k - start - 1) * self.buffer[k][2]
                  for k in range(start + 1, len(self.buffer)))
        state, action = self.buffer[start][0], self.buffer[start][1]
        _, _, _, boot_state, _, boot_mask = self.buffer[-1]
        return (state, action, ret, boot_state, done, boot_mask)


def quantile_huber_loss(predicted, target, taus, kappa: float = 1.0):
    delta = target[:, None, :] - predicted[:, :, None]          # (batch, N, N)
    abs_delta = delta.abs()
    huber = torch.where(abs_delta <= kappa, 0.5 * delta ** 2, kappa * (abs_delta - 0.5 * kappa))
    tau_weights = (taus[None, :, None] - (delta < 0).float()).abs()
    loss = (tau_weights * huber / kappa).mean(dim=2).mean(dim=1)
    td_errors = abs_delta.mean(dim=2).mean(dim=1)
    return loss, td_errors


def value_quantiles(net, afterstates_log2, cfg):
    out = net(encode_boards_gpu_log2(afterstates_log2, cfg.num_channels))
    return out.float() + board_quality(afterstates_log2, cfg).unsqueeze(1)


def greedy_actions(net, boards_log2, cfg):
    n = boards_log2.shape[0]
    after, scores = compute_afterstates(boards_log2, torch.from_numpy(_SLIDE_TABLE_NP),
                                        torch.from_numpy(_SCORE_TABLE_NP))
    legal = (after != boards_log2.unsqueeze(1)).flatten(2).any(dim=2).float()
    v = value_quantiles(net, after.reshape(n * 4, 4, 4), cfg)
    q = all_action_rewards(scores, cfg) + cfg.gamma * v.mean(dim=1).reshape(n, 4)
    return (q + action_prior(legal, cfg)).argmax(dim=1)


class ReferenceLearner:
    def __init__(self, online_net, target_net, cfg, device):
        self.online_net, self.target_net, self.cfg, self.device = online_net, target_net, cfg, device
        self.optimizer = torch.optim.Adam(online_net.parameters(), lr=cfg.learning_rate)
        self.slide_table = torch.from_numpy(_SLIDE_TABLE_NP).to(device)
        self.score_table = torch.from_numpy(_SCORE_TABLE_NP).to(device)

    @torch.no_grad()
    def td_targets(self, returns, boot_states, dones):
        cfg = self.cfg
        batch = boot_states.shape[0]
        rows = torch.arange(batch, device=boot_states.device)
        all_boot, boot_scores = compute_afterstates(boot_states, self.slide_table, self.score_table)
        boot_masks = (all_boot != boot_states.unsqueeze(1)).flatten(2).any(dim=2).float()
        boot_rewards = all_action_rewards(boot_scores, cfg)
        v_online = value_quantiles(self.online_net, all_boot.reshape(batch * 4, 4, 4), cfg)
        q_online = boot_rewards + cfg.gamma * v_online.mean(dim=1).reshape(batch, 4)
        best = (q_online + action_prior(boot_masks, cfg)).argmax(dim=1)

        v_target = value_quantiles(self.target_net, all_boot[rows, best], cfg)
        bootstrap = boot_rewards[rows, best].unsqueeze(1) + cfg.gamma * v_target
        discount = cfg.gamma ** (cfg.n_step_returns - 1)
        return returns.unsqueeze(1) + discount * bootstrap * (1.0 - dones).unsqueeze(1)

    def train_step(self, afterstates, returns, boot_states, dones, is_weights):
        """(B, 4, 4) log2 boards and (B,) floats; returns (loss, |TD error|)."""
        cfg = self.cfg
        afterstates, returns, boot_states, dones, is_weights = (
            t.to(self.device) for t in (afterstates, returns, boot_states, dones, is_weights))
        current = value_quantiles(self.online_net, afterstates, cfg)
        targets = self.td_targets(returns, boot_states, dones)
        if self.online_net.num_quantiles > 1:
            per_sample, td_errors = quantile_huber_loss(current, targets, self.online_net.taus)
        else:
            per_sample = nn.functional.smooth_l1_loss(current, targets, reduction="none").squeeze(1)
            td_errors = (current - targets).detach().squeeze(1)
        loss = (is_weights * per_sample).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), cfg.max_grad_norm)
        self.optimizer.step()
        for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
            tp.data.lerp_(op.data, cfg.tau)
        return loss.item(), td_errors.detach().abs().cpu().numpy()
