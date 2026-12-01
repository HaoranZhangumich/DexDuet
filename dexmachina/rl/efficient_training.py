"""Learning-rate options of the efficient setting (EFFICIENT.md). Both are off unless the trainer gets --max_lr or --kl_unbias.

DexMachina's PPO uses rl_games' adaptive learning rate (AdaptiveScheduler, KL target 0.008): after each pass over the batch
the rate is divided by 1.5 if the KL estimate is above 0.016 and multiplied by 1.5 if it is below 0.004, within 1e-6 and
1e-2. The estimate is rl_games' torch_ext.policy_kl, which adds 1e-5 to the variance. For a Gaussian policy that has not
changed, with standard deviation s_d in action dimension d, it reads

    b = sum_d [ log(1 + 1e-5) + s_d^2 / (2 (s_d^2 + 1e-5)) - 1/2 ]

instead of 0. b is negative and grows in size as the policy's action noise shrinks, so late in training the rule sees a KL
below the true one and keeps raising the learning rate. --kl_unbias subtracts b, computed from the policy's current standard
deviation, before the rule sees the estimate. --max_lr lowers the ceiling of the rule.
"""
import math

import torch
from rl_games.common.schedulers import AdaptiveScheduler


def kl_estimate_bias(log_std):
    """policy_kl of an unchanged diagonal Gaussian with log standard deviation log_std (any shape; summed)."""
    s2 = torch.exp(2.0 * log_std.detach().double())
    return float((math.log1p(1e-5) + s2 / (2.0 * (s2 + 1e-5)) - 0.5).sum())


class UnbiasedKLAdaptiveScheduler(AdaptiveScheduler):
    """AdaptiveScheduler whose rule sees the KL estimate minus kl_estimate_bias(log_std())."""

    def __init__(self, kl_threshold, log_std):
        super().__init__(kl_threshold)
        self.log_std = log_std

    def update(self, current_lr, entropy_coef, epoch, frames, kl_dist, **kwargs):
        return super().update(current_lr, entropy_coef, epoch, frames, kl_dist - kl_estimate_bias(self.log_std()), **kwargs)


def configure_scheduler(agent, config):
    """Apply config['kl_unbias'] and config['max_lr'] to an agent built with the adaptive learning-rate schedule."""
    max_lr, unbias = config.get('max_lr'), bool(config.get('kl_unbias', False))
    if max_lr is None and not unbias:
        return
    if type(agent.scheduler) is not AdaptiveScheduler:
        raise ValueError('--max_lr and --kl_unbias need the adaptive learning-rate schedule')
    if unbias:
        old, net = agent.scheduler, agent.model.a2c_network
        agent.scheduler = UnbiasedKLAdaptiveScheduler(old.kl_threshold, lambda: net.sigma_act(net.sigma))
        agent.scheduler.min_lr, agent.scheduler.max_lr = old.min_lr, old.max_lr
    if max_lr is not None:
        if not agent.scheduler.min_lr < float(max_lr):
            raise ValueError('--max_lr must be above the schedule minimum 1e-6')
        agent.scheduler.max_lr = float(max_lr)
