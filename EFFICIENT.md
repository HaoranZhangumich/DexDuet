# Efficient training

This branch adds an efficient training setting for DexDuet. On the Inspire hand and the seven demonstrations of the DexMachina suite, 5 seeds each, it trains with **3.1 times fewer updates** and reaches the same ADD-AUC as the released checkpoints: **90.6 against 90.0** over all 35 runs, with Contact-AUC 79.9 against 80.5. 34 of the 35 runs succeed.

Every change is an option that is off by default. Without `--efficient` the code trains and evaluates exactly as on `main`, and the paper, the released checkpoints and their numbers are unchanged. This branch adds code only: no checkpoints are released for the efficient setting.

## What changes

The terms are those of the paper and of [docs/METHOD.md](docs/METHOD.md).

| Part | Paper (`main`) | Efficient setting | Option |
|---|---|---|---|
| A-RSI: withdrawal of the object assistance | A start segment's assistance is lowered one step when at least 80% of its episodes since its last change succeed, at most once every 40 updates | The same rule, at most once every 2 updates | `--rsi_min_gap 2` |
| Training length | DexMachina's stopping rule: training ends 1,500 updates after the assistance is withdrawn in every segment, or at the cap (5,000 to 13,000 updates) | A fixed budget: 1,500 updates for Box-200, Ketchup-100 and Mixer-170; 2,000 updates for the four 300-frame demonstrations | `--max_epochs` |
| Checkpoint | The checkpoint with the best training reward | Every 100th checkpoint is evaluated with the paper's protocol, and the one with the highest ADD-AUC among those with 100% SP-SR and MP-SR is kept. A run without such a checkpoint counts as failed and is reported at its last checkpoint | `--save_freq 100` and the launcher's selection |
| Adaptive learning rate | DexMachina's PPO rule: multiply or divide the rate by 1.5 to keep the KL estimate near 0.008, with a ceiling of 1e-2 | Ceiling 3e-3, and the rule sees the KL estimate with its bias removed | `--max_lr 0.003 --kl_unbias` |
| Environments with a non-finite state | Scored by A-RSI as a failed episode at every step | Scored once, then released | `--release_nan_lanes` |

**Why the last two.** rl_games' KL estimate adds 1e-5 to the variance, so for a policy that has not changed it reads below zero, and the more so the smaller the policy's action noise. Late in training the rule therefore sees less change than there is and keeps raising the learning rate. Without the correction, 8 of 28 runs in our tests broke down late in training and A-RSI had to give back assistance; the breakdowns we could trace each followed a single very large policy update. With the correction, no run broke down after the assistance was withdrawn ([dexmachina/rl/efficient_training.py](dexmachina/rl/efficient_training.py)).

An environment whose robot or object state becomes non-finite stays flagged in the released code: it is reset at every step, and each reset counts as a failed episode of its start segment, 32 per update. On Ketchup-300 a few environments per run reach such states near the end of the demonstration. In one run they kept the failure share of the frame-0 segment above the 20% at which its assistance may be lowered, so the assistance was never withdrawn. The option counts such an environment once and clears its flag when its state is finite after the reset ([dexmachina/envs/nan_lanes.py](dexmachina/envs/nan_lanes.py)). It acts only when a state becomes non-finite, which happened in the five Ketchup-300 runs and in none of the others. With the paper's settings the same environments occur, and the deadline of A-RSI withdraws the assistance in the end.

## Run

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_coordinates_hand.py --task Box-200 --seed 15 --efficient
```

This trains for the task's budget with a checkpoint every 100 updates, evaluates every checkpoint with the paper's protocol (three at a time on the same GPU, `--selection-workers`), writes the choice to `best_checkpoint.json` in the run folder, and scores Contact-AUC of the chosen checkpoint. `--dry-run` prints the training command, and `--skip-train` repeats the selection for an existing run. Only the Inspire hand was run with this setting.

## Results

Inspire hand, DexMachina suite, seeds 15, 24, 42, 66 and 113. Every seed is counted, the failed run included. Released: the checkpoints of `main` for the same task and seed. Hours on one NVIDIA A100 80GB GPU with 12,000 environments. Ours are measured: training, plus the evaluation of the periodic checkpoints for the selection. The released runs' hours are estimated as their number of updates times the time per update of our run with the same task and seed.

| Demonstration | Successful runs | ADD-AUC ↑ ours | ADD-AUC ↑ released | Contact-AUC ↑ ours | Contact-AUC ↑ released | Updates ours | Updates released | Hours ours, training + selection | Hours released, estimated |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Box-200 | 5 of 5 | 97.8 | 95.6 | 93.6 | 92.1 | 1,500 | 4,498 | 6.0 + 0.5 | 18.0 |
| Ketchup-100 | 5 of 5 | 93.3 | 84.1 | 81.1 | 70.8 | 1,500 | 4,980 | 6.9 + 0.4 | 23.1 |
| Mixer-170 | 5 of 5 | 98.1 | 95.4 | 87.3 | 86.5 | 1,500 | 4,812 | 5.5 + 0.5 | 17.9 |
| Ketchup-300 | 5 of 5 | 86.8 | 86.9 | 74.6 | 78.4 | 2,000 | 4,622 | 8.7 + 0.6 | 20.2 |
| Mixer-300 | 5 of 5 | 96.5 | 92.7 | 88.4 | 85.8 | 2,000 | 6,620 | 7.5 + 0.6 | 24.6 |
| Notebook-300 | 4 of 5 | 68.5 | 84.5 | 59.8 | 77.3 | 2,000 | 9,150 | 6.1 + 0.6 | 27.9 |
| Waffleiron-300 | 5 of 5 | 93.5 | 90.9 | 74.1 | 73.0 | 2,000 | 4,594 | 8.2 + 0.6 | 19.0 |
| **All 35 runs** | **34 of 35** | **90.6** | **90.0** | **79.9** | **80.5** | **1,786** | **5,611** | **7.0 + 0.5** | **21.5** |

- ADD-AUC is higher than released in 24 runs, lower in 10 and equal in 1.
- Per run, the setting takes 7.5 hours against an estimated 21.5, 2.9 times less, with the selection counted.
- **The checkpoint choice favours these numbers.** The selection uses the same evaluation as the reported ADD-AUC; the released runs keep the best training reward. With the last checkpoint of every run instead, ADD-AUC over the 35 runs is 89.3. The difference comes mostly from Ketchup-100, where the last checkpoint of seed 15 loses the bottle.

<details><summary>Every run</summary>

| Demonstration | Seed | ADD-AUC ours | ADD-AUC ours, last checkpoint | ADD-AUC released | Contact-AUC ours | Contact-AUC released | Selected update | Updates released | Hours ours | Hours released, estimated |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Box-200 | 15 | 98.4 | 98.4 | 96.1 | 94.4 | 94.2 | 1,500 | 4,430 | 6.5 | 17.7 |
| Box-200 | 24 | 98.5 | 98.5 | 96.4 | 95.8 | 93.0 | 1,500 | 4,350 | 6.5 | 17.4 |
| Box-200 | 42 | 97.6 | 97.6 | 95.2 | 93.4 | 89.5 | 1,500 | 4,810 | 6.5 | 19.3 |
| Box-200 | 66 | 96.9 | 96.9 | 97.0 | 90.6 | 91.1 | 1,500 | 4,550 | 6.5 | 18.5 |
| Box-200 | 113 | 97.6 | 97.6 | 93.4 | 94.0 | 92.8 | 1,500 | 4,350 | 6.3 | 16.9 |
| Ketchup-100 | 15 | 93.3 | 49.5 | 86.6 | 82.3 | 74.5 | 1,400 | 5,000 | 7.4 | 23.4 |
| Ketchup-100 | 24 | 91.4 | 91.4 | 89.9 | 71.9 | 80.8 | 1,400 | 4,940 | 7.4 | 23.0 |
| Ketchup-100 | 42 | 91.6 | 91.6 | 90.3 | 83.2 | 80.0 | 1,500 | 4,960 | 7.2 | 22.4 |
| Ketchup-100 | 66 | 95.5 | 95.5 | 92.1 | 89.8 | 83.3 | 1,500 | 5,000 | 7.3 | 23.1 |
| Ketchup-100 | 113 | 94.7 | 94.7 | 61.9 | 78.5 | 35.5 | 1,500 | 5,000 | 7.6 | 23.9 |
| Mixer-170 | 15 | 98.2 | 98.2 | 94.9 | 88.3 | 85.2 | 1,300 | 4,990 | 6.0 | 18.5 |
| Mixer-170 | 24 | 98.2 | 98.2 | 92.9 | 87.2 | 85.8 | 1,300 | 4,750 | 5.9 | 17.4 |
| Mixer-170 | 42 | 98.4 | 98.4 | 94.4 | 87.1 | 91.5 | 1,400 | 5,000 | 6.3 | 19.7 |
| Mixer-170 | 66 | 98.1 | 98.1 | 96.9 | 87.7 | 86.7 | 1,500 | 4,900 | 6.0 | 18.3 |
| Mixer-170 | 113 | 97.5 | 97.5 | 97.7 | 86.5 | 83.3 | 1,500 | 4,420 | 5.8 | 15.8 |
| Ketchup-300 | 15 | 85.1 | 84.8 | 87.7 | 78.1 | 83.4 | 1,900 | 4,590 | 9.9 | 21.3 |
| Ketchup-300 | 24 | 87.2 | 86.7 | 85.6 | 79.1 | 79.0 | 1,900 | 4,420 | 9.4 | 19.5 |
| Ketchup-300 | 42 | 87.1 | 87.1 | 84.1 | 73.0 | 72.7 | 2,000 | 4,590 | 9.2 | 19.7 |
| Ketchup-300 | 66 | 86.2 | 86.2 | 87.1 | 65.3 | 74.7 | 2,000 | 4,420 | 8.9 | 18.4 |
| Ketchup-300 | 113 | 88.2 | 88.2 | 89.8 | 77.4 | 82.0 | 2,000 | 5,090 | 9.4 | 22.3 |
| Mixer-300 | 15 | 97.1 | 97.1 | 96.1 | 89.8 | 90.0 | 2,000 | 4,630 | 8.7 | 18.8 |
| Mixer-300 | 24 | 96.0 | 95.9 | 86.3 | 91.4 | 72.8 | 1,800 | 7,430 | 8.0 | 27.7 |
| Mixer-300 | 42 | 96.2 | 96.2 | 93.0 | 83.7 | 86.2 | 2,000 | 6,570 | 8.1 | 24.7 |
| Mixer-300 | 66 | 96.2 | 96.2 | 97.9 | 89.0 | 90.6 | 2,000 | 6,410 | 7.8 | 23.1 |
| Mixer-300 | 113 | 97.2 | 97.2 | 90.1 | 88.1 | 89.6 | 2,000 | 8,060 | 7.7 | 28.8 |
| Notebook-300 | 15 | 84.7 | 84.7 | 87.0 | 69.8 | 80.2 | 2,000 | 7,370 | 6.6 | 22.3 |
| Notebook-300 | 24 | 7.2 | 7.2 | 78.1 | 1.0 | 64.9 | none, failed | 11,500 | 6.5 | 34.3 |
| Notebook-300 | 42 | 82.3 | 82.2 | 82.3 | 70.3 | 78.8 | 1,900 | 9,240 | 6.6 | 27.8 |
| Notebook-300 | 66 | 83.0 | 83.0 | 84.3 | 78.0 | 80.1 | 2,000 | 8,380 | 6.9 | 26.6 |
| Notebook-300 | 113 | 85.2 | 85.2 | 90.9 | 79.8 | 82.4 | 1,900 | 9,260 | 6.8 | 28.5 |
| Waffleiron-300 | 15 | 95.4 | 95.4 | 92.6 | 78.5 | 72.4 | 2,000 | 4,670 | 8.3 | 18.1 |
| Waffleiron-300 | 24 | 94.8 | 94.8 | 90.8 | 78.6 | 73.9 | 2,000 | 4,860 | 8.5 | 19.3 |
| Waffleiron-300 | 42 | 92.2 | 92.2 | 91.7 | 71.0 | 74.2 | 1,900 | 4,560 | 9.0 | 19.3 |
| Waffleiron-300 | 66 | 91.0 | 91.0 | 90.4 | 67.9 | 71.5 | 2,000 | 4,460 | 9.4 | 19.6 |
| Waffleiron-300 | 113 | 93.8 | 93.8 | 88.8 | 74.7 | 72.8 | 2,000 | 4,420 | 8.9 | 18.4 |

</details>

## Limits

- **One run fails: Notebook-300 seed 24.** Its assistance is not withdrawn within 2,000 updates. With the small assistance it still trains with, the policy completes the demonstration, but its running task reward drops just under the early-reset threshold where the lid opens, so A-RSI counts about a third of its frame-0 episodes as failed and does not lower the assistance further. Without assistance the policy loses the notebook. With more updates and no other change the same seed succeeds: continued to 4,600 updates, it reaches ADD-AUC 83.5 (in a run with the learning-rate ceiling but without the KL correction). The released run of this seed also needed its deadline, 11,500 updates in total.
- Ketchup-300 and Notebook-300 stay below the released Contact-AUC.
- Only the Inspire hand was run. The Allegro, XHand and Schunk rows of the paper's main table were not repeated.
- One run per task and seed. The evaluation is the paper's: 100 rollouts from frame 0, evaluation seed 1042, deterministic actions, the frozen start state of the released runs.
