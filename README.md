# NEAT Arcade

Two original arcade games and two players evolved from scratch with [NEAT](https://github.com/CodeReclaimers/neat-python). Every frame of every generation's champion is recorded next to its live neural network.

**Watch:** https://arjunkshah12345-hash.github.io/neat-arcade/ · full-length recordings in [release v1](https://github.com/arjunkshah12345-hash/neat-arcade/releases/tag/v1)

| Game | Result on seeds never used in training |
|---|---|
| **Sky Gap**: flap through gaps that shrink as the world speeds up | Survived the full 10 minutes in 99 of 100 runs (mean 307.4 gaps, max 313) |
| **Dunk Duel**: one-button physics basketball with random gravity, height and ball size | 124 wins, 8 losses, 68 draws in 200 matches against the scripted bot (382–47 on points) |

## Files

- `games.py`: both games, headless and deterministic per seed. Every Sky Gap sequence is clearable at any speed: spacing scales with speed, and each gap stays within reach of a perfect climb.
- `train.py`: NEAT training (150 genomes per generation). Each generation's champion is replayed and saved frame by frame with its node activations, then benchmarked on held-out seeds.
- `render.py`: draws every recorded frame (game, network, fitness chart) into an MP4 with no skipping.
- `highlights.sh`: cuts a ~90 s reel from the full recording.
- `.github/workflows/train.yml`: runs both games in parallel on GitHub Actions and uploads the runs as artifacts.

## Run locally

```sh
python3 -m venv .venv && .venv/bin/pip install neat-python==2.0.0 pillow   # ffmpeg must be on PATH
.venv/bin/python train.py --game skygap --gens 150 --pop 150 --out runs/skygap
.venv/bin/python render.py runs/skygap
```
