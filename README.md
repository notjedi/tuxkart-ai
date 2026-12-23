# tuxkart-ai

An RL agent that learns to race in [SuperTuxKart](https://supertuxkart.net) through
[pystk](https://github.com/philkr/pystk). The design follows world models: a frozen encoder reads
each frame, and a small PPO policy drives from what it read plus a few race facts.

![demo window](assets/demo_window.png)

*`demo.py`: model inputs on top, the race in the middle, model outputs below. The map shows every kart and how
fast each tenth of the track was driven (purple: record, green: own best, yellow: slower). It is for us; the model
does not get it.*

| `play.py`, drive yourself | the other style (press V, or `--style cards`) |
|---|---|
| ![play window, timing tower](assets/play_tower.webp) | ![play window, cards](assets/play_cards.webp) |

| V1.5, `hacienda` | V1.5, `scotland` reversed | V1.5, `candela_city` (never trained on) | V1.3 on the same track |
|---|---|---|---|
| ![lap](assets/v1.5_hacienda.webp) | ![lap](assets/v1.5_scotland_reversed.webp) | ![lap](assets/v1.5_candela_city_held_out.webp) | ![lap](assets/v1.3_candela_city_held_out.webp) |
| 55.9 s, 1st of 5 | 58.6 s, 2nd of 5 | 51.1 s, 1st of 5 | leaves the road at 42% of the lap |

## Versions

| Version | What changed | Outcome |
|---|---|---|
| **V1** ([`v1.0.0`](https://github.com/notjedi/tuxkart-ai/tree/v1.0.0)) | Frozen VAE (64 latents, 5 frames) + MLP policy. Also fed the track offset, heading and lap progress. | Finishes about half its laps, but drives from the track facts and ignores the picture |
| **V1.1** ([`v1.1.0`](https://github.com/notjedi/tuxkart-ai/tree/v1.1.0)) | Only what a player knows as input. Simpler reward: no pay for pressing buttons. Two tracks held out for good. A full log per run, `compare.py`. | Finishes no lap: the VAE does not tell it where the road goes |
| **V1.2** ([`v1.2.0`](https://github.com/notjedi/tuxkart-ai/tree/v1.2.0)) | Road encoder instead of the VAE. Actor and critic get a short memory (GRU). 2 frames instead of 5. | Best on forward laps, from the picture alone |
| **V1.3** ([`v1.3.0`](https://github.com/notjedi/tuxkart-ai/tree/v1.3.0)) | Starts from V1.2. Practice starts at items, +2 for hitting a rival, reversed tracks, 6.8 s instead of 2.3 s to get back on the road. | Level with V1.2 |
| **between V1.3 and V1.4** | Progress measured from the kart's position ([`0838450`](https://github.com/notjedi/tuxkart-ai/commit/0838450)), so good reversed laps no longer end as "Stuck". Road encoder that reads grey + depth ([`b3b00bd`](https://github.com/notjedi/tuxkart-ai/commit/b3b00bd)). `play.py` to drive yourself. | Encoder reads 94% of sharp turns on held-out tracks, was 86% |
| **V1.4** ([`v1.4.0`](https://github.com/notjedi/tuxkart-ai/tree/v1.4.0)) | Encoder only, no new policy yet. It also spots boxes, nitro, bananas and rivals, from grey + depth + colour. Fixed share of rare scenes in every training batch. | Finds 99% of close boxes and 82% of close bananas on held-out tracks; road reading no worse |
| **V1.5** ([`v1.5.0`](https://github.com/notjedi/tuxkart-ai/tree/v1.5.0)) | New policy on the V1.4 encoder, trained from scratch. Rescue button, drifts that last long enough for the boost, what the screen shows as inputs, rewards for bananas, nitro and passing the bomb on, a fixed share of practice starts. | Finishes 157 of 180 laps on the training tracks (V1.3: 104) and 17 of 20 forward on tracks it never saw. First to win often |

Each version is a git tag: `git checkout v1.2.0` gives the code that trained it. The VAE and the policy
without memory are gone from the current code; V1 and V1.1 models need their own tag.

## Architecture (V1.5)

![V1.5 architecture: inputs, encoder, observation, policy, outputs](assets/architecture_v1.5.svg)

- **Road encoder** (`src/road.py`, 0.8M params): a small CNN trained to answer "where does the road
  go?" from one frame: road points 5 to 40 m ahead, offset, heading, width, on the road or not.
  Track geometry labels its training frames and is never an input. It hands the policy its 15 answers
  and 64 features. Trained on 122k frames from the 18 training tracks in both directions, then frozen.
  V1.2 and V1.3 read the grey picture (`models/road.pth`, 79 values a frame). V1.5 drives on the V1.4
  encoder (`models/road-items.pth`), which also reads depth and colour and adds items (below).
- **The newer encoders' training frames** come from 5 s drives that start anywhere on a lap: half driven by the game's
  AI (the normal view), half by a script that wanders and swerves (bends, edges, bad angles).
- **Policy** (`src/model.py`): actor and critic each have a short memory (GRU), wiped at every new
  episode. PPO trains it on sequences of 16 decisions.
- **PPO** (`src/ppo.py`): GAE (0.995 / 0.95), clip 0.2, 4 epochs, minibatch 512, entropy 0.01.
  Time-limit truncation bootstraps from `V(terminal_obs)` instead of treating it as a crash.
- **Speed** (M1 Pro): the encoder runs on MPS and the policy on CPU. Fixed-track resets use
  `race.restart()` (about 3 ms instead of about 600 ms).

### The V1.4 encoder

- **Item CNN** (`ItemFinder`, 0.1M params): asks of every cell "is one here, and how near?". The policy gets
  the nearest one of each kind: how sure, left or right, how near (4 x 3 numbers). The game's instance map
  labels the training frames and is never an input. The two CNNs share no layers.
- **Colour** is two extra layers: how much redder and bluer than grey each spot is. The game renders at
  288x192 and is averaged down to 144x96, which costs about 12% of its speed.
- **Every training batch has a fixed mix**: sharp turns 25%, boxes and nitro 20%, bananas 20%, rivals within
  20 m 15%, off the road or backwards 10%, normal driving 10%.
- **Calibration**: the raw confidence is too high, so it is corrected on 4 tracks left out of a second training.
- How well it does on tracks it never saw is under [Results](#encoder).

### Inputs

The policy only gets what a player gets: the picture, and what the screen or the controls tell you.
V1 also fed it the track offset, heading and lap progress; it drove from those and ignored the
picture (blanking the frames changed nothing), so V1.1 removed them.

| Part | Size | What |
|---|---|---|
| encoder | 2 x 91 | the last 2 frames, encoded: road, and nearest box, nitro, banana, rival |
| place | 1 | race position scaled to [0, 1] |
| powerup, attachment | 11 + 6 | one-hot |
| forward, sideways speed | 2 | m/s / 30, relative to where the kart points |
| speed change | 1 | since the last decision |
| previous action | 6 | drive and steer as -1 / 0 / 1, the rest 0 / 1 |
| on the screen | 4 | how many of the powerup are left (pystk always says 0, so this one tells nothing), seconds left on the attachment (the bomb's timer), on the shield, in the air or not |
| drift, rescue | 2 | how long this drift has lasted, being rescued or not |
| nearest rival ahead | 2 | how near (within 40 m) and on which side; rivals behind are not reported |

V1.2 and V1.3 had 2 x 79 encoder values, 5 previous actions and none of the last three rows.

The 91 encoder numbers of one frame. Right is positive, left is negative:

| Numbers | Size | What they mean | Example |
|---|---|---|---|
| road ahead, sideways | 5 | how far to the side the middle of the road is 5, 10, 20, 30 and 40 m along it, divided by that distance | -0.07 at 20 m = 1.4 m to the left |
| road ahead, forward | 5 | the same points, how far in front | 1 = straight ahead, much less = a sharp bend |
| offset | 1 | where the kart is across the road | 0 = middle, 1 = right edge |
| heading | 2 | sine and cosine of the angle between kart and road | (0, 1) = along the road, cosine below 0 = backwards |
| half width | 1 | half the road's width, in metres / 10 | 0.6 = a 12 m wide road |
| on the road | 1 | on it or not | 1 = on, 0 = off |
| box, nitro, banana, rival: sure | 4 | chance that there is one within 40 m | 0.9 = almost certain |
| the same four: where | 4 | place in the picture of the nearest one, times that chance | -1 = left edge, 1 = right edge |
| the same four: how near | 4 | 1 - distance / 40 m, times that chance | 0.75 = 10 m away, if certain |
| features | 64 | what the road CNN found useful; no fixed meaning | - |

### Outputs

Six independent choices, one from each group. Each decision is held for 2 sim steps (0.09 s).

| Output | Choices | What it does |
|---|---|---|
| drive | brake, coast, accelerate | brake also reverses once the kart stands still |
| steer | left, straight, right | always full steering; gentle turns come from switching quickly |
| fire | no, yes | uses the powerup it holds |
| drift | no, yes | slides through a turn and earns a speed boost |
| nitro | no, yes | burns collected nitro |
| rescue | no, yes | calls the bird that puts the kart back on the road |

The network gives a probability for every choice. Training draws from them, so it keeps trying things;
`demo.py` and `eval.py` take the most likely one. The critic's single number, the reward it expects from here
on, is only used in training.

Two buttons do something over time (`src/buttons.py`):

- **Drift**: chosen once in a turn above 10 m/s, it is held for at least 1.08 s, then for as long as it stays
  chosen. The game's speed boost needs 1 s; pressing 11 decisions in a row by chance never happened before.
- **Rescue**: one press calls the bird, then the button does nothing for 3 s. It costs time and ground.

### Reward

Per sim step (`STKReward` in `src/env.py`). Track geometry is used for scoring only.

| Term | Value |
|---|---|
| forward progress | +0.05 per metre of new ground (about 50 a lap) |
| time | -0.01 every step |
| place won / lost | +1 / -1 |
| finish the lap | +10, plus 10 / 6 / 3 for 1st / 2nd / 3rd |
| an item we fired really hits a rival | +2 |
| our bomb goes over to a rival | +2, if we had it for 1 s |
| banana or gum | -0.5 |
| item box, nitro | +0.3, +0.2, fading to 0 by the middle of training |
| off the track | -0.03 |
| going backwards | -0.05 |
| early end | -5 |

An episode ends early when the kart is off the track for more than 150 steps in a row (about 6.8 s), moves
back for 50 steps without reaching new ground, or gains no new metre for 200 steps. Progress is
measured from the kart's position: the game's own distance freezes or jumps on some tracks. A hard cap of 4000 sim steps truncates
the episode instead.

### Practice starts

Drifts, items and rescues are rare in a normal lap, so most training episodes are short practice drives
(`src/starts.py`), cut off after about 12 s with no finish bonus. The shares are fixed:

| Start | Share | What |
|---|---|---|
| bend | 30% | 20-45 m before a sharp bend, to learn drifting |
| item | 25% | 5-18 m before a box, nitro or banana, rivals around |
| lost | 20% | beside the road or turned away, to learn getting back and the rescue button |
| grid | 15% | a normal full race |
| bomb | 10% | holding a bomb, a rival just ahead to pass it to |

A track without bananas has no bomb starts; the others take their share. Evaluation always races full laps.
After a rescue in practice the kart is put down where it left the road: the game would bring it back to the
last place it remembers, which can be hundreds of metres away after a practice start.

A hit counts only when it is ours: a rival is thrown up by an explosion within 3 s of our bowling
ball or cake, ahead of us and close, with no rival firing one too; or a rival gets a parachute or
anvil right after we fire one. Other items leave no clear trace, so they earn nothing directly.

### Reversed tracks

`--reverse random` drives every training track both ways, which doubles the variety. Use it with
`--stick_episodes 10`: a change of direction rebuilds the race (~0.6 s). Evaluation during training races forward; `eval.py --reverse true` scores
the other direction.

### Held-out tracks

`xr591` and `candela_city` are never trained on (`train.py` refuses them) and never pick a
checkpoint. The road encoder has never seen them either (`train_road.py` refuses them too).

## Results

Laps finished, one lap against 4 AI karts, actions picked without randomness: 5 laps on each of the 18
training tracks and 10 on each held-out track.

| Version | Decisions | Forward | Reversed | Held-out forward | Held-out reversed |
|---|---|---|---|---|---|
| V1 | 8M | 46/90 | - | 6/20 | - |
| V1.1 | 2M | 0/90 | - | 0/20 | - |
| V1.2 | 2M | 56/90 | 50/90 | 0/20 | 0/20 |
| V1.3 | 2M more | 53/90 | 51/90 | 2/20 | 0/20 |
| V1.5 | 8M | **76/90** | **81/90** | **17/20** | **3/20** |

- V1 had the track offset and heading as inputs, which likely explains its lead on the held-out tracks.
  It trained on 16 of the 18 training tracks (not `scotland` and `volcano_island`).
- V1 and V1.1 were scored with the older rule that ends a lap after 2.3 s off the road. V1.2, V1.3
  and V1.5 were scored with today's rules.
- Differences of a few laps are noise. Up to V1.3 the kart came first in 0 to 3 of the
  110 laps of a run. V1.5 did in 29 forward and 33 reversed.
- V1.5 drifts about 8 times a lap (V1.3 never held one long enough) and calls the rescue bird about 1.5 times.
- V1.5 changed many things at once and trained longer, so the gain cannot be pinned on one of them. After
  0.5M decisions, before it drifted, it already finished 140 of 180.
- Counting each direction as its own track, V1.5 finishes at least one lap on 37 of 40 (V1.3: 28) and every lap on 26.
  It never finishes these three, and fails at about the same spot almost every time: `fortmagma` forward (80-82% of the lap,
  going backwards), `volcano_island` forward (71-76%, stuck or off the road) and `xr591` reversed (mostly 48-51%, going backwards).
- Also weak: `stk_enterprise` both ways and `candela_city` reversed.
- The score is the last checkpoint, `ppo-latest.pth`. `ppo-best.pth` is only replaced by a higher score on 12
  laps, and it got all 12 after 0.5M decisions. The choice was made on training tracks.

<details>
<summary>Laps per track (forward, unless it says reversed)</summary>

| Track | V1 | V1.2 | V1.3 | V1.5 | V1.5 reversed |
|---|---|---|---|---|---|
| abyss | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| black_forest | 3/5 | 3/5 | 4/5 | 5/5 | 4/5 |
| cocoa_temple | 3/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| cornfield_crossing | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| fortmagma | 0/5 | 0/5 | 0/5 | 0/5 | 3/5 |
| gran_paradiso_island | 5/5 | 4/5 | 3/5 | 4/5 | 5/5 |
| hacienda | 3/5 | 4/5 | 5/5 | 5/5 | 5/5 |
| lighthouse | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| minigolf | 0/5 | 0/5 | 0/5 | 4/5 | 4/5 |
| olivermath | 1/5 | 1/5 | 0/5 | 5/5 | 4/5 |
| ravenbridge_mansion | 4/5 | 4/5 | 2/5 | 5/5 | 5/5 |
| sandtrack | 3/5 | 0/5 | 3/5 | 5/5 | 5/5 |
| scotland | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| snowmountain | 2/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| snowtuxpeak | 0/5 | 2/5 | 0/5 | 5/5 | 5/5 |
| stk_enterprise | 0/5 | 0/5 | 0/5 | 3/5 | 2/5 |
| volcano_island | 3/5 | 4/5 | 1/5 | 0/5 | 4/5 |
| zengarden | 2/5 | 4/5 | 5/5 | 5/5 | 5/5 |
| candela_city (held out) | 6/10 | 0/10 | 0/10 | 10/10 | 3/10 |
| xr591 (held out) | 0/10 | 0/10 | 2/10 | 7/10 | 0/10 |

</details>

### Encoder

On 4,000 frames of the two held-out tracks, with random starts and bad angles (harder than the frames
behind the 94% above, which are not comparable):

| Encoder | Sharp turns, right side | Error 20 m ahead, in turns |
|---|---|---|
| grey (V1.2, V1.3) | 78% | 9.0 m |
| grey + depth | 86% | 6.4 m |
| V1.4 | 88% | 6.1 m |

| V1.4 on held-out tracks | Found within 15 m | Reported when there is none |
|---|---|---|
| box | 99% | 4% |
| nitro | 93% | 17% |
| banana, gum | 82% | 32% |
| rival | 92% | 17% |

Bananas are the weak spot: 99% found on `candela_city`, 68% on `xr591`.

## Usage

### Install

Needs Python 3.10 and [Git LFS](https://git-lfs.com), which holds the two trained models. Without LFS a clone
only gets small placeholder files and the demo cannot load them.

```bash
git lfs install
git clone https://github.com/notjedi/tuxkart-ai && cd tuxkart-ai
python3.10 -m venv .venv && source .venv/bin/activate
pip install "pip<24.1" setuptools==65.5.0 wheel==0.38.4    # gym 0.21 needs these older ones
pip install -r requirements.txt --no-build-isolation
```

The macOS arm64 build of pystk may fail to import with a missing `_png_init_filter_functions_neon`: it
needs a stub library that defines that symbol.

### Watch it race, or race yourself

The trained V1.5 models are in the repo: `models/driving-v1.5.pth` (policy) and `models/road-items.pth`
(encoder, found by itself). Run everything from the repo's folder.

```bash
python demo.py --model_path models/driving-v1.5.pth --track hacienda
python play.py --track lighthouse                     # drive a kart yourself
python play.py --track lighthouse --difficulty 2
python play.py --random                               # any track, in either direction
```

To let openpilot steer instead, see [Openpilot](#openpilot).

### Test

```bash
python eval.py --model_path models/driving-v1.5.pth --laps 5 --held_out_laps 10 --out_dir runs/v1.5-forward
python eval.py --model_path models/driving-v1.5.pth --laps 5 --held_out_laps 10 --reverse true --out_dir runs/v1.5-reversed
python compare.py runs/v1.5-forward runs/other        # side by side, per track
pytest -m "not slow"                                  # add the slow tests with plain `pytest`
```

Give each direction its own `--out_dir`: a second test in the same folder replaces the first one's scores.
Add `--video` to `eval.py` to record laps on the held-out tracks.

### Train

The encoder first, then the policy on top of it:

```bash
# 1. label frames on the training tracks
python train_road.py --collect
# 2. an encoder with 4 tracks left out, to correct the confidence of the real one
python train_road.py --val_tracks hacienda zengarden snowmountain scotland --out models/road-items-val.pth
# 3. the real encoder
python train_road.py --out models/road-items.pth --calibration models/road-items-val.pth
# 4. the policy
python train.py --run_name v1.5 --quality ld --pin_tracks --num_envs 18 --reverse random --stick_episodes 10 --total_steps 8000000
# watch the training
tensorboard --logdir runs
```

Step 3 replaces the encoder in the repo, and `driving-v1.5.pth` only runs with the one it was trained on. Use
another `--out`, and pass it to `train.py` as `--encoder_path`, to keep both.

A run keeps everything in `runs/<name>/`: `config.json` (arguments, reward, commit),
`episodes.jsonl`, `updates.jsonl`, `evals.jsonl`, `final.jsonl`, `videos/`, `tb/` and checkpoints.

#### Faster training on Linux

The policy sees every second step of the game, but pystk draws all of them. A small patch
([`tools/pystk-draw.patch`](tools/pystk-draw.patch)) adds `race.draw`: set to `False`, the game moves on without
drawing. The build needs git, cmake, g++ and the OpenGL and EGL headers (`libgl-dev`, `libegl-dev`).

```bash
tools/build_pystk.sh build                            # gets pystk 1.1.2, patches it, builds build/pystk-fast
export PYTHONPATH=$PWD/build/pystk-fast               # use it instead of the installed one
python -c "import pystk; print(hasattr(pystk.Race, 'draw'))"    # True: the patched game is in use
```

`train.py` uses it by itself, and works as before without it. With many CPU cores also set `--num_envs`,
`--games_at_once` (a bit more than the CPU has threads) and `--update_threads`; 16 threads ran well with 36, 22 and 8.

## Openpilot

[openpilot](https://github.com/commaai/openpilot) is comma.ai's driving model for real cars. `demo_openpilot.py`
lets it steer the kart, as an experiment: it has never seen this game.

![openpilot steering the kart on snowtuxpeak](assets/openpilot_snowtuxpeak.webp)

*The whole drive at three times game speed: 78% of a lap on `snowtuxpeak`, its best track. Green is the path it plans, red
is where it thinks the road ends. Below: the two camera views it gets.*

### Set it up

After the normal [install](#install), from the repo's folder:

```bash
pip install -r requirements-openpilot.txt
# the driving model of openpilot 1.0.1 (70 MB, MIT licence)
curl -fL -o models/openpilot.onnx https://media.githubusercontent.com/media/commaai/openpilot/104c687d8e2f854fd5d6c0e219bff2ef0ca56561/openpilot/selfdrive/modeld/models/driving_supercombo.onnx
python demo_openpilot.py --track snowtuxpeak --speed 5                    # live window, the drive above
python demo_openpilot.py --track snowtuxpeak --speed 5 --video out.mp4    # no window, writes a video
```

It runs on the CPU. On an M1 Pro the window plays at a bit under half the game's speed, because the model has to
run three times per picture.

### How it is connected

- **Eyes**: the game's camera sits about 1.2 m up, like openpilot's. `src/openpilot.py` cuts its narrow and wide
  view out of the game frame, turned to look along the kart.
- **Steering**: the kart follows the path openpilot plans, 5 m ahead (`--look_ahead`). It is alone on the track and held at
  6 m/s, 22 km/h (`--speed`).
- **Slow motion**: openpilot sees the game 3 times slower (`--slow`). It turns as gently as a car should, and
  kart bends are much tighter; slowed down, they look more like road bends.

### How well it does

One lap on each of the 20 tracks, over after 2.25 s off the road. Only 4 of them were used to pick the settings.
The video is a later run: speed picked for that track, and 6.75 s allowed off the road, as in training.

| Steering | Tracks | Finished | Average share of the lap |
|---|---|---|---|
| none, straight on | 4 | 0 | 4% |
| openpilot | 20 | 0 | 13% (11% on the 16 tracks not used for settings) |
| the true middle of the road, same steering code | 4 | 4 | 100% |

- It does see the road: while the game's AI drove, its planned path pointed the right way in 91% of the
  frames in a bend.
- It fails because it plans turns too gently, thinks the kart is slower than it is, and does not
  recover once it has drifted wide.
- The first and last row drove at 8 m/s, openpilot at 6.
- These runs were on a Linux box. Runs differ by a few percent of a lap between machines.

## Layout

| Path | What |
|---|---|
| `train_road.py`, `src/road.py`, `src/items.py` | encoder: frame collection, labels, network, training |
| `train.py`, `src/ppo.py`, `src/model.py`, `src/rollout.py`, `src/frame_stack.py` | policy training |
| `src/env.py`, `src/features.py`, `src/buttons.py`, `src/starts.py`, `src/geometry.py`, `src/utils.py` | the game: env, reward, inputs, drift and rescue, practice starts, tracks |
| `src/checkpoint.py`, `src/device.py`, `src/runlog.py` | loading models, picking a device, run logs |
| `eval.py`, `compare.py`, `src/evaluate.py` | score a model, compare runs |
| `demo.py`, `play.py`, `bench.py` | watch the model, drive yourself, measure speed |
| `demo_openpilot.py`, `src/openpilot.py`, `requirements-openpilot.txt` | openpilot steering the kart |
| `models/`, `data/`, `runs/` | encoders and policies, encoder training frames, one folder per run (in git: only the two V1.5 models) |

## TODO:

- [ ] keep a moving finish line?
- [ ] clean up encoding infos
- [ ] use stackedvec - stable_baselines_3
- [ ] train VAE on RGB images instead of using grayscale image as model input
- [ ] another regularization step (maybe) would be to take `x` number of actions randomly, like not
      sample from the dist but totally random steps and have the model recover from that - so as to see
      how the model recovers from that state?
- [ ] V2: end-to-end CNN policy instead of the frozen VAE
- [x] V2: try pystk's other frames (depth, instance / semantic) as inputs (depth is an input since V1.4; the
      instance map only labels training frames)
- [ ] V2: let the kart look back
- [ ] V2: pictures twice the size (288x192) for the encoder
- [ ] encoder: rescale the road answers and make small misses count; a gentle bend is now as small as the usual error
- [ ] `ppo-best.pth`: score place or lap time too; finishing 12 laps is too easy, so it froze after 0.5M decisions
- [ ] find out what goes wrong at the three spots V1.5 never gets past

## Observations:

* Half Precision doesn't work
* Training on RGB image absolutely does nothing (with the VAE; for spotting small items colour helps a lot, see below)
* A frozen VAE + MLP learns one track fast (laps finished after ~300k decisions) but plateaus across
  many tracks
* Off-track counting must be consecutive: a running total ends every episode at the first few corner
  cuts
* Depth helps the road encoder most: on 4 tracks left out of training it got 90% of sharp turns right,
  against 84% for grey, 79% for colour and 85% for grey at twice the size
* Given the track offset and heading, the policy ignores the picture. With those gone, the VAE features
  were not enough to finish a lap in 2M decisions; an encoder trained to read the road was
* 2M more decisions on items and reversed tracks (V1.3) did not make the kart finish more laps
* Most crashes are misread roads: at 12 spots where the kart always failed, giving it the true road
  position got it through 20 times out of 36, its own reading 0 out of 36
* The game's `overall_distance` freezes or jumps on some reversed tracks, so measure progress from the
  kart's position
* Encoder frames collected from the start line only left up to 55% of a lap unseen; start anywhere
* Colour is what makes small items visible: on 4 tracks left out of training, close nitro found went from 24%
  to 91% and bananas from 51% to 80%. Twice the picture size or a 5x5 kernel without colour hardly helped
* pystk only draws the instance map for the first game of a process; later ones get an empty map
* A button that must be held (drift) is not found by chance. Holding it for the policy and starting episodes
  before bends took the kart from no real drifts to about 8 a lap
* Practice starts for 85% of the episodes did not hurt full races: V1.5 finishes more of them than any version
* A kart's position can turn into NaN in rare games, which stops training if it reaches the policy
* The powerup count from pystk is always 0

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
- https://github.com/commaai/openpilot


- https://stats.stackexchange.com/questions/394582/why-is-binary-cross-entropy-or-log-loss-used-in-autoencoders-for-non-binary-da
- https://stats.stackexchange.com/questions/370179/why-binary-crossentropy-can-be-used-as-the-loss-function-in-autoencoders
- https://stackoverflow.com/questions/52441877/how-does-binary-cross-entropy-loss-work-on-autoencoders/52443301#52443301
- https://towardsdatascience.com/what-a-disentangled-net-we-weave-representation-learning-in-vaes-pt-1-9e5dbc205bd1
- https://towardsdatascience.com/with-great-power-comes-poor-latent-codes-representation-learning-in-vaes-pt-2-57403690e92b
