"""The efficient setting (EFFICIENT.md): the unbiased KL estimate and the learning-rate ceiling, the handling of environments
with a non-finite state, the periodic-checkpoint check, and the launcher's --efficient command. The paper's commands are
unchanged (tests/test_launcher_hand.py).

  CUDA_VISIBLE_DEVICES= PYTHONPATH=. python -m pytest -q tests/test_efficient.py
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from rl_games.algos_torch import torch_ext
from rl_games.common.schedulers import AdaptiveScheduler

from dexmachina.envs.nan_lanes import NanLaneRelease
from dexmachina.rl.efficient_training import configure_scheduler, kl_estimate_bias

ROOT = Path(__file__).resolve().parents[1]


def launcher():
    spec = importlib.util.spec_from_file_location('launcher_efficient', ROOT / 'scripts' / 'train_coordinates_hand.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def agent_with(log_std):
    net = SimpleNamespace(sigma=torch.nn.Parameter(log_std.clone()), sigma_act=torch.nn.Identity())
    return SimpleNamespace(scheduler=AdaptiveScheduler(0.008), model=SimpleNamespace(a2c_network=net))


def test_bias_is_the_reading_of_an_unchanged_policy():
    torch.manual_seed(0)
    for scale in (0.0, -2.0, -4.0):
        log_std = scale + 0.3 * torch.randn(24, dtype=torch.float64)
        mu, sigma = torch.randn(1, 24, dtype=torch.float64), torch.exp(log_std)[None]
        reading = float(torch_ext.policy_kl(mu, sigma, mu, sigma, True))
        assert kl_estimate_bias(log_std) == pytest.approx(reading, abs=1e-12)
    assert kl_estimate_bias(torch.full((24,), -4.0)) < -0.01    # small action noise: a reading far below 0


def test_rule_sees_the_unbiased_estimate_and_the_ceiling():
    log_std = torch.full((24,), -3.5)
    bias = kl_estimate_bias(log_std)
    assert bias < -0.004
    stock = agent_with(log_std)
    configure_scheduler(stock, {})
    assert type(stock.scheduler) is AdaptiveScheduler and stock.scheduler.max_lr == 1e-2
    fixed = agent_with(log_std)
    configure_scheduler(fixed, {'kl_unbias': True, 'max_lr': 3e-3})
    true_kl = 0.006                                   # inside the target band: the rate must stay
    reading = true_kl + bias                          # what policy_kl reports for that change
    assert stock.scheduler.update(1e-4, 0.0, 1, 0, reading)[0] == pytest.approx(1.5e-4)   # stock rule raises the rate
    assert fixed.scheduler.update(1e-4, 0.0, 1, 0, reading)[0] == pytest.approx(1e-4)
    assert fixed.scheduler.update(2.5e-3, 0.0, 1, 0, bias)[0] == pytest.approx(3e-3)       # unchanged policy: capped raise
    with pytest.raises(ValueError):
        configure_scheduler(SimpleNamespace(scheduler=object()), {'max_lr': 3e-3})


class Part:
    def __init__(self, n):
        self.nan = torch.zeros(n, dtype=torch.bool)

    def get_nan_envs(self):
        return self.nan.clone()


def fake_env(n=4):
    env = SimpleNamespace(device=torch.device('cpu'), num_envs=n, nan_envs=torch.zeros(n, dtype=torch.bool),
                          episode_length_buf=torch.zeros(n, dtype=torch.int32),
                          episode_start_buf=torch.zeros(n, dtype=torch.int32),
                          robots=dict(left=Part(n)), objects=dict(obj=Part(n)),
                          curriculum=SimpleNamespace(rsi_env_active=torch.ones(n, dtype=torch.bool)))
    return env


def test_non_finite_environment_is_scored_once_and_released():
    env, release = fake_env(), NanLaneRelease(4, torch.device('cpu'))
    env.episode_length_buf[:] = 50
    env.nan_envs[1] = True                                       # lane 1 turns non-finite after 50 steps
    lanes = release.before_reset(env, torch.tensor([1]))
    assert lanes.tolist() == [1] and bool(env.curriculum.rsi_env_active[1])   # this episode is scored, as failed
    env.episode_length_buf[1] = 0                                # the reset
    release.after_reset(env, lanes)
    assert not bool(env.nan_envs[1])                             # finite after the reset: flag cleared
    # the lane is non-finite again one step later: the reset is not scored
    env.episode_length_buf[1] = 1
    env.robots['left'].nan[1] = True
    env.nan_envs[1] = True
    lanes = release.before_reset(env, torch.tensor([1, 2]))
    assert not bool(env.curriculum.rsi_env_active[1]) and bool(env.curriculum.rsi_env_active[2])
    release.after_reset(env, lanes)
    assert bool(env.nan_envs[1])                                 # still non-finite after the reset: flag kept
    assert release.counts == dict(nan_episodes=1, resets_not_scored=1, flags_cleared=1, flags_kept=1)


def test_a_new_non_finite_episode_after_a_healthy_one_is_scored():
    env, release = fake_env(), NanLaneRelease(4, torch.device('cpu'))
    env.nan_envs[0] = True
    env.episode_length_buf[0] = 30
    release.after_reset(env, release.before_reset(env, torch.tensor([0])))
    release.before_reset(env, torch.tensor([0]))                 # a healthy reset in between
    env.episode_length_buf[0] = 1
    env.nan_envs[0] = True
    release.before_reset(env, torch.tensor([0]))
    assert bool(env.curriculum.rsi_env_active[0]) and release.counts['nan_episodes'] == 2


def test_periodic_checkpoint_check(tmp_path):
    from dexmachina.rl.final_checkpoint import periodic_checkpoint
    nn = tmp_path / 'run' / 'nn'
    nn.mkdir(parents=True)
    good = nn / 'last_inspire_hand_ep_1900_rew_150.5.pth'
    torch.save(dict(epoch=1900), good)
    checkpoint, selection = periodic_checkpoint(tmp_path / 'run', good, {'name': 'inspire_hand'})
    assert checkpoint == good.resolve() and selection == dict(selection='periodic_checkpoint', epoch=1900, completed_updates=1900)
    wrong = nn / 'last_inspire_hand_ep_2000_rew_1.0.pth'
    torch.save(dict(epoch=1900), wrong)
    for path, name in ((wrong, 'inspire_hand'), (good, 'allegro_hand'), (nn / 'inspire_hand.pth', 'inspire_hand')):
        torch.save(dict(epoch=1900), path) if not path.exists() else None
        with pytest.raises(RuntimeError):
            periodic_checkpoint(tmp_path / 'run', path, {'name': name})


def test_launcher_efficient_command():
    lau = launcher()
    for task, budget in lau.EFFICIENT_UPDATES.items():
        paper = lau.training_command(task, 15, 'x', 'p', 'python')
        fast = lau.training_command(task, 15, 'x', 'p', 'python', efficient=True)
        value = lambda cmd, flag: cmd[cmd.index(flag) + 1]
        assert value(fast, '--max_epochs') == str(budget) and value(fast, '--rsi_min_gap') == '2'
        assert value(fast, '--save_freq') == '100' and fast[-len(lau.EFFICIENT_ADD):] == lau.EFFICIENT_ADD
        assert value(paper, '--rsi_min_gap') == '40' and '--kl_unbias' not in paper and '--release_nan_lanes' not in paper
        changed = {i for i, (a, b) in enumerate(zip(paper, fast)) if a != b}
        assert {paper[i - 1] for i in changed} <= {'--max_epochs', '--rsi_min_gap', '--save_freq'}
    smoke = lau.training_command('Box-200', 15, 'x', 'p', 'python', efficient=True, smoke=True)
    assert smoke[smoke.index('--max_epochs') + 1] == '20' and smoke[smoke.index('--save_freq') + 1] == '10'
