# tuxkart-ai

An RL agent that learns to race in [SuperTuxKart](https://supertuxkart.net) through
[pystk](https://github.com/philkr/pystk). The design follows world models: a frozen VAE compresses
each frame, and a small PPO policy drives from the compressed frames plus a few race facts.

![demo window](assets/demo_window.png)

*`demo.py`: model inputs on top, the race in the middle, model outputs below.*

## Architecture (V1)

```
game frame 144x96 grey ──► VAE encoder (frozen) ──► z (64) ─┐
                                                            ├─ 5-frame stack (320) ─┐
race state (31) ────────────────────────────────────────────┼───────────────────────┴─► obs (351)
                                                                                         │
                                                  actor MLP 256-256 ─► 6 action heads ◄──┤
                                                  critic MLP 256-256 ─► value V(s)  ◄────┘
```

- **VAE** (`src/vae/model.py`, 4.0M params): 4 conv layers (32/64/128/256, stride 2) down to
  256x6x9, then `z = 64`. Trained once on 100k frames from random tracks, karts and directions
  (AI and random driving), then frozen.
- **Policy** (`src/model.py`, 315k params): separate actor and critic MLPs (tanh), orthogonal init.
- **PPO** (`src/ppo.py`): GAE (0.99 / 0.95), clip 0.2, 4 epochs, minibatch 512, entropy 0.01.
  Time-limit truncation bootstraps from `V(terminal_obs)` instead of treating it as a crash.
- **Speed** (M1 Pro): the VAE runs on MPS and the policy on CPU. 12 envs collect about
  500–740 decisions/s. Fixed-track resets use `race.restart()` (about 3 ms instead of about 600 ms).

The VAE keeps the road, the horizon and the karts, and blurs the rest:

![VAE reconstructions](assets/vae_recon.png)

*Top: frames. Bottom: VAE reconstructions.*

### Inputs

| Part | Size | What |
|---|---|---|
| VAE latents | 5 x 64 | the last 5 frames, encoded |
| nitro, place | 2 | nitro tank; race position scaled to [0, 1] |
| powerup, attachment | 11 + 6 | one-hot |
| speed | 1 | m/s / 30 |
| heading sin, cos | 2 | kart direction vs the track direction |
| track offset, on track | 2 | signed distance from the centre line / half width (clipped to ±2); 0/1 |
| lap progress | 1 | overall distance / lap length |
| previous action | 6 | last action taken, scaled |

### Outputs

Six independent categorical heads: accelerate (2), brake (2), steer (left / straight / right), fire
(2), drift (2), nitro (2). Each decision is held for 2 sim steps (0.09 s).

### Reward

Computed every sim step (`STKReward` in `src/env.py`), clipped to [-5, 5]:

| Term | Value |
|---|---|
| time penalty | -0.02 every step |
| forward progress | + metres gained (capped at 5 per step) |
| finish the lap | +1 |
| gain / lose a place | +0.5 / -0.5 |
| speed up (or above 29 m/s) | +0.4 |
| off the track | -0.4 |
| going backwards | -0.7 |
| no movement for 5 steps | -0.2 |
| jump started | -0.3 |
| nitro, drift (above 10 m/s), use a powerup | +0.2 each, when the action does something |
| collect a powerup | +0.2 |
| early end | -1 |

An episode ends early when the kart is off the track for 50 steps in a row (about 2.25 s), goes
backwards 50 times, makes 20+ jumps, or gains no new metre for 200 steps. A hard cap of 4000 sim
steps truncates the episode instead.

## Results

![training curves](assets/training_curves.png)

*Each run warm-starts from the one before it.*

| Run | Tracks | Decisions | Laps finished (deterministic eval) |
|---|---|---|---|
| lighthouse | 1 | 2M | lighthouse 2/3 (46–48 s) |
| 6 tracks | 6, one track per env | 4M | 14/18 on its tracks; 11/42 on 14 unseen (lighthouse only: 3/42) |
| 16 tracks | 16, 4 episodes per drawn track | 8M | 28/48 on its tracks; 10/20 on 4 held-out tracks |

More tracks give better generalization up to a point. After that the frozen VAE + MLP levels off
around 0.7 lap progress. stk_enterprise, minigolf and xr591 are still hard.

## Usage

Python 3.10, torch, pystk 1.1.2, gym 0.21, stable-baselines3 1.8 (vec envs only), tensorboard,
raylib (demo only).

```bash
python train_vae.py                                   # collect frames, train the VAE
python train.py --track lighthouse --total_steps 2000000 --save_dir models/lighthouse
python train.py --track lighthouse zengarden hacienda --pin_tracks --num_envs 12 \
  --init_from models/lighthouse/ppo-latest.pth --save_dir models/mix
python eval.py --model_path models/mix/ppo-latest.pth --track hacienda --episodes 3
python demo.py --model_path models/mix/ppo-latest.pth --track lighthouse
tensorboard --logdir tensorboard
pytest -m "not slow"                                  # add the slow tests with plain `pytest`
```

With more tracks than envs, use `--stick_episodes K` instead of `--pin_tracks`: each env races a
drawn track for K episodes before it draws another.

## TODO:

- [ ] keep a moving finish line?
- [ ] clean up encoding infos
- [ ] use stackedvec - stable_baselines_3
- [ ] train VAE on RGB images instead of using grayscale image as model input
- [ ] another regularization step (maybe) would be to take `x` number of actions randomly, like not
      sample from the dist but totally random steps and have the model recover from that - so as to see
      how the model recovers from that state?
- [ ] V2: end-to-end CNN policy instead of the frozen VAE
- [ ] V2: try pystk's other frames (depth, instance / semantic) as inputs

## Observations:

* Half Precision doesn't work
* Training on RGB image absolutely does nothing
* A frozen VAE + MLP learns one track fast (laps finished after ~300k decisions) but plateaus across
  many tracks
* Off-track counting must be consecutive: a running total ends every episode at the first few corner
  cuts

## References

- https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py
- https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/ppo/ppo.py
- https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html
- https://youtu.be/WxQfQW48A4A
- https://youtu.be/5P7I-xPq8u8
- https://github.com/colinskow/move37/blob/master/ppo/ppo_train.py
- https://github.com/higgsfield/RL-Adventure-2/blob/master/3.ppo.ipynb
- https://math.stackexchange.com/questions/1905533/find-perpendicular-distance-from-point-to-line-in-3d
- https://onlinemschool.com/math/library/analytic_geometry/p_line/
- https://mathworld.wolfram.com/Point-LineDistance3-Dimensional.html
- https://github.com/philkr/pystk/blob/master/pystk_cpp/state.cpp
- https://deeplearning.lipingyang.org/2016/12/29/model-free-vs-model-based-methods/
- https://youtu.be/V8f8ueBc9sY
- https://cs.stackexchange.com/questions/70518/why-do-we-use-the-log-in-gradient-based-reinforcement-algorithms
- https://ai.stackexchange.com/questions/7685/why-is-the-log-probability-replaced-with-the-importance-sampling-in-the-loss-fun
- https://costa.sh/blog-understanding-why-there-isn't-a-log-probability-in-trpo-and-ppo's-objective.html
- https://www.reddit.com/r/reinforcementlearning/comments/s18hjr/help_understanding_ppo_algorithm/
- https://github.com/dalmia/David-Silver-Reinforcement-learning


- https://stats.stackexchange.com/questions/394582/why-is-binary-cross-entropy-or-log-loss-used-in-autoencoders-for-non-binary-da
- https://stats.stackexchange.com/questions/370179/why-binary-crossentropy-can-be-used-as-the-loss-function-in-autoencoders
- https://stackoverflow.com/questions/52441877/how-does-binary-cross-entropy-loss-work-on-autoencoders/52443301#52443301
- https://towardsdatascience.com/what-a-disentangled-net-we-weave-representation-learning-in-vaes-pt-1-9e5dbc205bd1
- https://towardsdatascience.com/with-great-power-comes-poor-latent-codes-representation-learning-in-vaes-pt-2-57403690e92b
