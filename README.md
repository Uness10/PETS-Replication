# Replicating the PETS model ranking on cartpole

Course project (UM6P, Advanced AI Topics) by Othmane Azoubi and Youness Anouar.

We test one claim from Chua et al. (2018), *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models* ([arXiv:1805.12114](https://arxiv.org/abs/1805.12114)): with the same MPC planner, final reward ranks the dynamics models as **PE > P > DE > D** (probabilistic ensemble, single probabilistic network, deterministic ensemble, single deterministic network; Fig. 4, Sec. 7.2). We run it on cartpole swing-up with the authors' own code, 5 seeds per model, and add 10% action noise as an extension (cf. Fig. A.12).

This repository is a fork of the authors' code, [kchua/handful-of-trials](https://github.com/kchua/handful-of-trials). Their original README is kept as [README_ORIGINAL.md](README_ORIGINAL.md).

## Results in brief

| Model | Without noise | With 10% action noise | Best return reached (no noise) | Paper Fig. 4 (read off the plot) |
| --- | --- | --- | --- | --- |
| PE-TSinf | 179.6 ± 0.7 | 174.5 ± 1.9 | 181.7 | ~181.5 |
| P-DS | 179.0 ± 0.6 | 168.4 ± 3.3 | 181.2 | ~181.5 |
| DE-TSinf | 177.6 ± 2.5 | 168.0 ± 5.2 | 181.5 | ~181.5 |
| D-E | 156.5 ± 12.0 | 160.8 ± 11.9 | 179.6 | ~180 |

Final reward = mean return over the last 5 of 50 trials (maximum 200), mean ± std over 5 seeds. "Best return reached" is the highest return seen in 50 trials, averaged over seeds.

- **The ranking replicates in order of means, but only the bottom is clear.** D is last in 100% of bootstrap resamples. PE, P and DE are within 2 points of each other and not statistically distinguishable, as in the paper, which notes PE is not best on cartpole.
- **Our best returns match the paper's Fig. 4 within about 1 point for every model.** D learns as well as the others at its best, but keeps dropping episodes afterwards. This instability shows in the mean of the last trials, not in the Fig. 4 bars.
- **With noise, PE is the clear leader** and loses only 5 points. P and DE lose about 10.
- **Noise does not hurt D more** (our hypothesis H4 is not supported). D loses nothing, which also matches the paper's own Fig. A.12(a).
- With 5 seeds, only large gaps are detectable. The D gap reaches Holm-corrected p ≈ 0.07, so we rely mainly on bootstrap shares.

![Final reward by model](results/analysis/final_reward_bars.png)

![Learning curves without noise](results/analysis/curves_clean.png)

Full statistics: [results/analysis/report.txt](results/analysis/report.txt). Noise learning curves: [results/analysis/curves_noise.png](results/analysis/curves_noise.png).

## Setup

| Setting | Value |
| --- | --- |
| Task | MuJoCo cartpole swing-up, 200 steps per episode, actions in [-3, 3] |
| Training | 1 random rollout, then 50 trials; 5 epochs of model training per trial |
| Planner | CEM, 400 samples, 40 elites, 5 iterations, horizon 25 (identical for every model) |
| Models | D-E, P-DS, DE-TSinf, PE-TSinf; 5 networks per ensemble, 20 particles; 3 × 500 swish layers |
| Seeds | 0-4 for every model and condition (40 runs in total) |
| Noise extension | Gaussian noise on each executed action, std 0.6 (10% of the action range), clipped; the planner is not told |
| Software | TensorFlow 1.15.5 in NVIDIA's `23.03-tf1-py3` container, MuJoCo 1.31, mujoco-py 0.5.7, gym 0.9.4 |
| Hardware | NVIDIA RTX 4500 Ada; about 40-55 minutes per run, 3 runs in parallel |

All settings are the code's cartpole defaults (`dmbrl/config/cartpole.py`). Model, planner and environment code are unchanged.

## What we changed in the authors' code

| File | Change |
| --- | --- |
| `scripts/mbexp.py` | Added a `-seed N` option (seeds Python, NumPy, TensorFlow and the environment) |
| `dmbrl/misc/MBExp.py` | Log folder names use `-` instead of `:`, which Windows-mounted folders reject |
| `dmbrl/config/cartpole.py` | Optional `TF_NUM_THREADS` cap on CPU threads per run |

The full diff is in [replication/code_changes.patch](replication/code_changes.patch). GPU runs are not bit-exact, so seeds make runs repeatable in distribution, not identically.

## Repository layout

```
replication/
  RUNBOOK.md          step-by-step instructions to reproduce every run
  Dockerfile.gpu      GPU image for recent NVIDIA cards (TF 1.15 on CUDA 12)
  run_grid.sh         runs the pilot, clean, noise and optional blocks; resumable
  analyze.py          metrics, bootstrap CIs, tests and figures
  code_changes.patch  our changes to the authors' code
results/
  clean/<model>/seed<N>/<timestamp>/   logs.mat, config.txt, seed.txt (+ stdout.log, seconds.txt one level up)
  noise/<model>/seed<N>/...            same, with action noise
  pilot/                               3-trial timing runs
  analysis/                            report.txt, summary_*.json, figures
```

Trained model weights (`model.mat`, `model.nns`, about 250 MB) are not committed.

## Reproducing

Full instructions, including troubleshooting, are in [replication/RUNBOOK.md](replication/RUNBOOK.md). In short, on a machine with Docker and an NVIDIA GPU (driver 530 or later):

```bash
docker build -f replication/Dockerfile.gpu -t pets-gpu .
docker run -it --gpus all --ipc=host --name pets -v "$PWD":/root/handful-of-trials pets-gpu

# inside the container
bash replication/run_grid.sh pilot                          # timing check
bash replication/run_grid.sh clean "0 1 2 3 4" 3 0          # 4 models x 5 seeds, 3 runs in parallel
bash replication/run_grid.sh noise "0 1 2 3 4" 3 0          # same with action noise
python3 replication/analyze.py --results results            # tables and figures
```

## Differences from the paper

- **Statistic:** Fig. 4's caption does not say what it plots. Our mean of the last 5 trials is lower than its bars for D; our best return reached matches them.
- **Software:** TF 1.15.5 / CUDA 12 instead of the authors' TF 1.x / CUDA 9 image, because CUDA 9 does not support recent GPUs.
- **Training speed:** the paper's Fig. A.12 curves take 40-50 iterations to converge; ours take about 8, closer to the paper's Fig. 3. Fig. A.12 was probably run with settings not in the released config.
- **P under noise:** Fig. A.12 shows P-E; we ran P-DS, which is one of the Fig. 4 bars.
- **Seeds:** the paper does not state its seed count for Fig. 4; we used 5.

Not run: all four models with propagation E, and P-E with noise. Both are available as `run_grid.sh control` and `run_grid.sh noise_pe`.

## References

- Chua, K., Calandra, R., McAllister, R., & Levine, S. (2018). Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models. NeurIPS 2018. [arXiv:1805.12114](https://arxiv.org/abs/1805.12114)
- Authors' code: [kchua/handful-of-trials](https://github.com/kchua/handful-of-trials)
- Chu, M., Zhang, X. B., Lin, K. Q., et al. (2026). Agentic World Modeling: Foundations, Capabilities, Laws, and Beyond. arXiv:2604.22748 (the survey that motivated this choice of paper)..
