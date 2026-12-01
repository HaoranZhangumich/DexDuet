"""Environments whose simulator state became non-finite (option --release_nan_lanes, EFFICIENT.md).

BaseEnv flags an environment whose robot or object state holds a NaN in `nan_envs`, and in the released code that flag is
never cleared. A flagged environment ends its episode at every step (`_get_dones`) and is reset at every step, and A-RSI
scores each of these resets as a failed episode of the environment's start segment: one flagged environment adds 32 failed
episodes per update, one per step of the rollout. On Ketchup-300 a few environments per run reach such states near the end of
the demonstration. About 16 of them are enough to keep the failure share of the frame-0 segment above the 20% at which its
assistance may be lowered, so the assistance is never withdrawn, whatever the policy does.

With the option, in training only (evaluation and Contact-AUC recording are unchanged):
  * the first non-finite episode of an environment still ends, is scored as a failed episode and gets the usual reward;
  * a reset of an environment that was already reset for a non-finite state one step earlier is not scored by A-RSI;
  * after a reset the flag is cleared when the state read back from the simulator is finite.
"""
import torch


class NanLaneRelease:
    def __init__(self, num_envs, device):
        self.prev = torch.zeros(num_envs, dtype=torch.bool, device=device)   # reset for a non-finite state at the last reset
        self.counts = dict(nan_episodes=0, resets_not_scored=0, flags_cleared=0, flags_kept=0)

    def before_reset(self, env, env_idxs):
        """Call at the start of BaseEnv.reset_idx. Returns the flagged environments among env_idxs, or None."""
        ids = torch.as_tensor(env_idxs, device=env.device).long()
        nan_now = env.nan_envs[ids].clone()
        lanes = None
        if bool(nan_now.any()):
            stepped = env.episode_length_buf[ids] - env.episode_start_buf[ids]
            repeat = nan_now & self.prev[ids] & (stepped <= 1)
            curriculum = getattr(env, 'curriculum', None)
            if bool(repeat.any()) and curriculum is not None and hasattr(curriculum, 'rsi_env_active'):
                curriculum.rsi_env_active[ids[repeat].cpu()] = False   # A-RSI scores only active environments
            self.counts['nan_episodes'] += int((nan_now & ~repeat).sum())
            self.counts['resets_not_scored'] += int(repeat.sum())
            lanes = ids[nan_now]
        self.prev[ids] = nan_now
        return lanes

    def after_reset(self, env, lanes):
        """Call at the end of BaseEnv.reset_idx with the return value of before_reset."""
        if lanes is None:
            return
        still = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for robot in env.robots.values():
            still |= robot.get_nan_envs().to(env.device)
        for obj in env.objects.values():
            still |= obj.get_nan_envs().to(env.device)
        keep = still[lanes]
        env.nan_envs[lanes] = keep
        self.counts['flags_cleared'] += int((~keep).sum())
        self.counts['flags_kept'] += int(keep.sum())
