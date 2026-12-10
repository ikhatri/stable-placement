# Plan: Implement DSRL (Diffusion Steering via Reinforcement Learning) for Guided π0.5

## Context & Hypothesis

Our base policy is Physical Intelligence's **π0.5** (`lerobot/pi05_libero_finetuned`), wrapped in `CustomPI05Policy` / `GuidedPI05Pytorch` (`policy/pi05_stable.py`) with inference-time stability guidance from `resting_rigid_bodies_torch.StabilityGuidance`. During rollout (`simulator/libero_simulator.py`), stability guidance turns on once `GraspDetector` detects the object is held off its support, adding a gradient term to the flow velocity $v_t$ at each Euler denoising step.

**Problem:** Stability guidance pushes the denoised action chunk toward orientations that maximize resting stability, which can pull π0.5 toward out-of-distribution actions (e.g., awkward wrist rotations, colliding with the target fixture, premature release, or failing to reach the target surface).

**Hypothesis:** Treating the **guided** flow-matching policy $\pi_{\text{guided}}^{\mathcal{W}}(s, w)$ as a black-box deterministic mapping from initial noise $w \in \mathcal{W}$ to action chunks, we can use **DSRL** (Wagenmaker et al., 2025, arXiv:2506.15799) to train a lightweight latent-noise policy $\pi^{\mathcal{W}}(s)$ via RL so that steering the initial noise recovers (or improves) task success while keeping stability guidance active.

---

## Key Design Decisions

### 1. Algorithm: **DSRL-SAC** (not DSRL-NA)
Following Section 5.5 and Appendix C.5 (Table 11) of the DSRL paper for steering π0 on LIBERO:
- **Why DSRL-SAC:** DSRL-NA requires running batched forward passes of $\pi_{\text{dp}}^{\mathcal{W}}(s, w)$ inside every gradient step to distill $Q^{\mathcal{A}}$ into $Q^{\mathcal{W}}$. That is fast for a small MLP diffusion policy, but intractable for a 3B-parameter VLM + 10-step flow matching + CPU C++ stability-guidance gradient per denoising step. With **DSRL-SAC**, π0.5 is only called during environment rollouts (once per action chunk); all high-UTD (`utd=20`) RL gradient updates only touch the tiny actor/critic networks.
- **Standalone PyTorch implementation in `policy/dsrl/` (no new dependencies):**
  - The nested submodules `dsrl/stable-baselines3` and `dsrl/dppo` in `dsrl/` are uninitialized and target Python 3.9 + legacy `gym` + `d4rl` + a forked SB3, which would conflict with our pinned `gymnasium==1.4.0`, `torch==2.14.1+cu130`, `lerobot`, and Python 3.12.
  - Furthermore, the paper's π0 LIBERO recipe (Table 11) uses features stock SB3 SAC does not cleanly expose: **10-critic ensemble with mean aggregation (`clipped_double_q=False`)**, **separate `actor_lr` (`1e-4`) and `critic_lr` (`3e-4`)**, **LayerNorm on all hidden layers**, and **CNN/VLM encoders with critic-only vision updates**.
  - We mirror the wrapper structure, rollout collection (`collect_rollouts`), action-magnitude clamping (`[-b_W, b_W]`), and logging design from `dsrl/` (`env_utils.py`, `utils.py`, `train_dsrl.py`) in clean, `dltype`-checked PyTorch modules under `policy/dsrl/` (avoiding import collision with the root `dsrl/` submodule).

### 2. Noise Parameterization ($w \in \mathcal{W} \to \mathbb{R}^{1 \times 50 \times 32}$)
LeRobot's `PI05Policy.select_action` and `PI05Policy.predict_action_chunk` already accept `noise: Tensor | None` shaped `(B, chunk_size, max_action_dim)` = `(B, 50, 32)` (LIBERO uses the first 7 dims; dims `7..31` are padded).

Following Appendix C.5 (single-step repeated noise across the chunk axis), we support three configurable `noise_mode` options:
1. **`repeat_full` (default, matches DSRL paper Appendix C.5):** $\pi^{\mathcal{W}}$ outputs $w \in [-b_{\mathcal{W}}, b_{\mathcal{W}}]^{32}$, repeated across the 50-step chunk axis to `(1, 50, 32)`.
2. **`repeat_active`:** $\pi^{\mathcal{W}}$ outputs $w \in [-b_{\mathcal{W}}, b_{\mathcal{W}}]^{7}$ for the 7 active LIBERO action channels, repeated across 50 steps; padded channels `7..31` are zero-filled (deterministic, 4.5× smaller latent space).
3. **`chunk_active`:** $\pi^{\mathcal{W}}$ outputs $w \in [-b_{\mathcal{W}}, b_{\mathcal{W}}]^{n_{\text{act}} \times 7}$ for the `n_action_steps` executed steps (e.g., `10 × 7 = 70`), zero-padded to `(1, 50, 32)`.

Before training, we will run a quick sanity check comparing base π0.5 with i.i.d. `(1, 50, 32)` noise vs repeated single-step noise to verify repeating across the chunk axis does not degrade base performance.

### 3. Observation Space (`obs_mode`)
We support three observation modes behind a unified encoder interface:
- **`pixels_state` (default, matches DSRL Table 11 for LIBERO):** Both LIBERO cameras (`observation.images.image` and `observation.images.image2`) resized to `64×64` (`uint8` in replay buffer; 50k chunk transitions ≈ 1.2 GB RAM), stacked to 6 channels and passed through a 4-layer CNN `(32, 32, 32, 32)` (critic-only gradients to CNN, optional DrQ random-shift augmentation), concatenated with 8-D proprioceptive state (`observation.state`) and a 1-D `grasped` flag (so the noise policy knows when stability guidance is active).
- **`vlm_state` (matches DSRL real-world π0-DROID):** Extracts the 2048-D final-token hidden state from π0.5's PaliGemma prefix pass (`prefix_output` in `sample_actions`, which is otherwise discarded) + 8-D proprio + 1-D `grasped` flag. Requires zero extra VLM forward passes (we split `sample_actions` into `encode_prefix` → `actor(obs)` → `denoise_from_prefix`) and trains much faster than a CNN.
- **`state_privileged` (fast simulation diagnostic):** 8-D proprio + object world position (3) + object rotation (6-D continuous representation) + relative vector to target surface (3) + current `face_angle_deg` (1) + `grasped` flag (1). Ideal for rapidly validating the core hypothesis before scaling to pixels/VLM features.

### 4. Reward Design & Episode Termination (Avoiding the Early-Drop Suicide Bug)
In `simulator/libero_simulator.py`, an episode terminates `settle_steps` (40 steps = 4 chunks) after object release and succeeds iff `PlaceChecker.placed` holds for all of the last `stable_steps` (20 steps).

**Subtlety:** Using `-1` per chunk step (DSRL's stock LIBERO reward) with early termination on settled *failure* creates a reward-hacking trap: dropping the object immediately terminates in ~5 chunks (`return = -5`), whereas trying to place it and failing at step 300 gives `return = -30`.

**Solution:**
- **`reward_mode="sparse"` (default):** `0.0` on every non-terminal chunk, `+1.0` on terminal placement success, `0.0` on failure/timeout. With `gamma = 0.99`, faster successful placement still achieves higher discounted return ($\gamma^t$), while early failure gets `0` (strictly worse than success, never rewarded). Matches DSRL Section 5.4's 0-1 sparse reward.
- **`reward_mode="shaped"` (optional fallback for 0%-baseline tasks):** Adds small bounded progress shaping (grasp bonus, object-to-surface xy proximity while grasped, stability angle bonus on release) plus a dominant `+1.0` terminal placement success bonus, in case a task starts at 0% guided success where pure sparse reward has no initial learning signal.

### 5. Steering Scope (`steer_mode`)
- **`all` (default):** DSRL chooses initial noise $w$ for every action chunk in the episode (can improve both pre-grasp approach and post-grasp guided placement).
- **`after_grasp` (ablation):** Uses standard $\mathcal{N}(0, I)$ noise until `GraspDetector` fires; DSRL only observes, acts, and records transitions from grasp through release/settle. Failed pre-grasp episodes still count toward logged episode success rate (not silently dropped).

---

## Architecture & File Plan

### 1. Shared Episode Lifecycle (`simulator/libero_simulator.py`)
- Extract the grasp/release/settle/success state machine from `run_episode()` into a small, reusable `PlacementEpisodeTracker` class (wrapping `GraspDetector`, `release_streak`, `end_step`, `conditions` history, and the final `PlaceChecker.placed` window check).
- Refactor `run_episode()` to use `PlacementEpisodeTracker` with identical behavior.
- Add optional `--dsrl-checkpoint <path>` and `--dsrl-deterministic` CLI flags to `simulator/libero_simulator.py` so trained DSRL policies can be evaluated with the exact baseline harness (producing identical `summary.json`, MP4s, and optional `--save-traj` `.npz` files).

### 2. Noise & Prefix Hooks in `policy/pi05_stable.py`
- Add `encode_prefix(...)` and `denoise_from_prefix(...)` methods to `GuidedPI05Pytorch` (splitting `PI05Pytorch.sample_actions` cleanly without modifying stock `sample_actions` behavior).
- Add `@dltyped()` helper `expand_latent_noise(w, chunk_size, max_action_dim, mode, n_action_steps)` to map actor outputs to `(B, 50, 32)` noise tensors.
- Add thin convenience methods on `CustomPI05Policy`:
  - `encode_prefix(batch)` → `(vlm_feat, prefix_pad_masks, past_key_values)`
  - `denoise_from_prefix(prefix_pad_masks, past_key_values, noise)` → unpadded `(B, chunk_size, action_dim)` actions.

### 3. New `policy/dsrl/` Package
- **`policy/dsrl/__init__.py`**: Public exports.
- **`policy/dsrl/config.py`**: Typed dataclasses (`DSRLConfig`, `SACConfig`, `EnvConfig`, `TrainConfig`) with YAML load/save and sensible Table-11 defaults:
  - `actor_lr=1e-4`, `critic_lr=3e-4`, `alpha_lr=3e-4`, `batch_size=256`, `gamma=0.99`, `tau=0.005`
  - `hidden_dim=256` (configurable, e.g. `128` for pixels per Table 11 or `1024`/`2048` for state/VLM), `num_layers=3`, `use_layer_norm=True`, `activation="tanh"`
  - `num_critics=10`, `critic_backup_combine="mean"` (Table 11: `clipped_double_q=False`; also supports `"min"`)
  - `target_entropy_mode="half_neg_dim"` (`-d/2` per Table 11; also supports `"zero"` or explicit float)
  - `action_magnitude=1.5` ($b_{\mathcal{W}}$), `utd=20`, `init_rollout_episodes=20`
- **`policy/dsrl/networks.py`**:
  - `PixelEncoder`: 4-layer CNN `(32, 32, 32, 32)` on `64×64` stacked RGB images + optional random-shift augmentation.
  - `SquashedGaussianActor`: LayerNorm MLP outputting $(\mu, \log\sigma)$, sampling $a \in [-1, 1]^d$ via `tanh` with exact log-prob Jacobian correction (scaled to $[-b_{\mathcal{W}}, b_{\mathcal{W}}]^d$ at the env boundary). Detaches visual encoder features so only the critic shapes visual representations.
  - `EnsembleCritic`: `num_critics` LayerNorm MLPs with vectorized forward pass, `"mean"` / `"min"` backup aggregation, and Polyak target copy.
  - All tensor methods annotated with `@dltyped()` and `FloatTensor[...]`.
- **`policy/dsrl/replay_buffer.py`**:
  - Fixed-capacity ring buffer storing chunk transitions `(obs, action, reward, next_obs, terminated)`.
  - Stores images as `uint8` (`(2, 3, 64, 64)` or `(6, 64, 64)`) and vectors as `float32`/`float16`, converting to float `[0, 1]` on GPU only when sampling a batch.
- **`policy/dsrl/sac.py`**:
  - `DSRLSACAgent`: `select_action(obs, deterministic)`, `update(buffer, utd)`, automatic entropy temperature $\alpha$, target updates, checkpoint `save()` / `load()`, and diagnostic metrics (`critic_loss`, `actor_loss`, `alpha`, `entropy`, `q_mean`, `w_abs_mean`, `w_sat_frac`).
- **`policy/dsrl/env_wrapper.py`**:
  - `DSRLLiberoEnv(gymnasium.Env)`: Wraps `CustomLiberoEnv` + `CustomPI05Policy` + LeRobot processors + `PlacementEpisodeTracker`.
  - One `step(w_unit)` call:
    1. Scales $w = b_{\mathcal{W}} \cdot w_{\text{unit}}$ and expands to `(1, 50, 32)`.
    2. Sets stability guidance on `policy` iff `tracker.grasped and guidance_scale > 0`.
    3. Denoises one action chunk (`predict_action_chunk` or `denoise_from_prefix` when `obs_mode="vlm_state"`), slices `[:n_action_steps]`, and postprocesses.
    4. Executes up to `n_action_steps` steps in `CustomLiberoEnv`, updating `PlacementEpisodeTracker` at every step and stopping early at `end_step`.
    5. Computes next observation (including running `encode_prefix` once for `vlm_state`), reward (`sparse` or `shaped`), `terminated`, `truncated`, and rich `info` (`success`, `grasped`, `release_step`, `place_conditions`, `env_steps`).

### 4. Training Script (`scripts/train_dsrl.py`)
- Loads a task from `simulator/libero_bddl/tasks.yaml` or `our_tasks.yaml` using `libero_tasks.load_tasks` + `prepare_task`.
- Workflow:
  1. **Step-0 baseline evaluation:** Evaluates unsteered π0.5 (with configured `guidance_scale` and $w \sim \mathcal{N}(0, I)$) on fixed eval seeds to record the exact starting success rate.
  2. **Initial rollouts:** Collects `init_rollout_episodes` episodes sampling $w \sim \text{clip}(\mathcal{N}(0, I), -b_{\mathcal{W}}, b_{\mathcal{W}})$ into the replay buffer (matching `dsrl/utils.py:collect_rollouts` and Section 5.4).
  3. **Online DSRL-SAC loop:** Interleaves chunk rollouts with `utd` SAC gradient updates per chunk step (optionally every chunk after `learning_starts`).
  4. **Periodic evaluation & checkpointing:** Evaluates both deterministic and stochastic $\pi^{\mathcal{W}}$ every `eval_interval` episodes, saves best/latest checkpoints (`dsrl_best.pt`, `dsrl_latest.pt`), optional eval MP4s, and logs to TensorBoard (`outputs/dsrl/<run>/tb`) + optional W&B (`--wandb`).

### 5. Unit Tests (`tests/test_dsrl.py`)
- Add `tests` to `[tool.pytest.ini_options].testpaths` in `pyproject.toml`.
- Test suite covering:
  - `expand_latent_noise` shapes/values/determinism for `repeat_full`, `repeat_active`, `chunk_active`.
  - `SquashedGaussianActor` bounds, log-prob numerical stability, and deterministic output.
  - `EnsembleCritic` `"mean"` vs `"min"` aggregation and Polyak updates.
  - `PixelEncoder` gradient isolation (actor loss does not update encoder weights; critic loss does).
  - `ReplayBuffer` capacity wrap-around, `uint8` image round-trip, and sampling shapes.
  - `DSRLSACAgent` convergence on a synthetic 2-D quadratic reward bandit (`r(w) = -||w - w*||^2`), verifying actor moves toward `w*` and checkpoint save/load reproduces identical actions.

---

## Verification Plan

1. **Unit tests & linting:**
   - `uv run pytest` passes (both existing `resting-rigid-bodies-torch` tests and new `tests/test_dsrl.py`).
   - `uv run ruff check` and `uv run ruff format --check` pass cleanly.
2. **Repeated-noise sanity check:**
   - Compare 5 episodes of base π0.5 with i.i.d. `(1, 50, 32)` noise vs repeated `(1, 1, 32)` noise on a target task to confirm repeated noise preserves base policy competence.
3. **End-to-end training & eval smoke test:**
   - Run `MUJOCO_GL=egl uv run python scripts/train_dsrl.py --tasks-file simulator/libero_bddl/our_tasks.yaml <task> --guidance-scale 10 --init-rollout-episodes 2 --total-episodes 5 --eval-every 3 --eval-episodes 1 --utd 2` (and test `--obs-mode state_privileged`, `vlm_state`, and `pixels_state`).
   - Verify: no NaNs, stability guidance activates on grasp, replay buffer grows, TensorBoard scalars are written, checkpoint saves cleanly.
   - Run `MUJOCO_GL=egl uv run python simulator/libero_simulator.py --tasks-file simulator/libero_bddl/our_tasks.yaml <task> --guidance_scale 10 --dsrl-checkpoint <ckpt> --n-episodes 2` and verify it produces `summary.json` and MP4s cleanly.
4. **Core scientific ablation (once verified):**
   Run the 2×2 matrix on 1–2 tasks from `our_tasks.yaml` where stability guidance causes a noticeable drop in task completion:
   | Condition | Guidance Scale | Initial Noise $w$ |
   |---|---|---|
   | Base π0.5 | `0` | $\mathcal{N}(0, I)$ |
   | Guided π0.5 | `G` | $\mathcal{N}(0, I)$ |
   | Base π0.5 + DSRL | `0` | $\pi^{\mathcal{W}}(s)$ |
   | Guided π0.5 + DSRL | `G` | $\pi^{\mathcal{W}}(s)$ |

---

## Open Questions Before Implementation

1. **First `obs_mode` to prioritize in initial experiments:** We plan to implement all three (`pixels_state`, `vlm_state`, `state_privileged`). Do you want to validate the hypothesis first with `state_privileged` (fastest sim turnaround) or jump straight to `vlm_state` / `pixels_state`?
2. **Target task(s) & `guidance_scale`:** Which task(s) from `simulator/libero_bddl/our_tasks.yaml` (or `tasks.yaml`) currently show the clearest guidance-induced performance drop so we can use them as our primary testbed?
3. **Reward shaping vs pure sparse:** On tasks where guided π0.5 already gets >0% success (e.g., 20–60%), pure `0/1` sparse reward works out of the box. If your target task currently gets 0% under guidance, should we enable `reward_mode="shaped"` for initial runs?

---

## Implementation Notes (v1)

Per user approval, v1 implements **DSRL-SAC with `state_privileged` (22-D) observations and sparse (`0/1`) terminal placement reward**:

- **Latent-noise helpers** in [policy/pi05_stable.py](file:///home/ikhatri/Research/stable-placement/policy/pi05_stable.py): `NOISE_MODES`, `latent_noise_dim`, and `@dltyped()` `expand_latent_noise` supporting `repeat_full` (32-D), `repeat_active` (7-D), and `chunk_active` (`n_action_steps × 7`).
- **Episode tracker & eval hook** in [simulator/libero_simulator.py](file:///home/ikhatri/Research/stable-placement/simulator/libero_simulator.py): extracted `PlacementEpisodeTracker` from `run_episode()` so training and evaluation share identical grasp/release/settle/stability checks, plus `--dsrl-checkpoint` / `--dsrl-stochastic` CLI flags.
- **DSRL-SAC package** under `policy/dsrl/`:
  - [config.py](file:///home/ikhatri/Research/stable-placement/policy/dsrl/config.py): `DSRLConfig`, `SACConfig`, `EnvConfig`, `TrainConfig` with YAML round-trip.
  - [networks.py](file:///home/ikhatri/Research/stable-placement/policy/dsrl/networks.py): `@dltyped()` `SquashedGaussianActor` and `EnsembleCritic` (LayerNorm MLPs, 10-critic mean/min backup aggregation).
  - [replay_buffer.py](file:///home/ikhatri/Research/stable-placement/policy/dsrl/replay_buffer.py): ring-buffer `ReplayBuffer` and `TransitionBatch`.
  - [sac.py](file:///home/ikhatri/Research/stable-placement/policy/dsrl/sac.py): `DSRLSACAgent` with automatic entropy tuning, Polyak target updates, and checkpoint `save`/`load`.
  - [env_wrapper.py](file:///home/ikhatri/Research/stable-placement/policy/dsrl/env_wrapper.py): `DSRLLiberoEnv`, `build_privileged_state` (22-D), `compute_goal_center`, `step_random_latent`, and `step_unsteered_iid`.
- **Training CLI**: [scripts/train_dsrl.py](file:///home/ikhatri/Research/stable-placement/scripts/train_dsrl.py) with baseline eval, initial random-latent rollouts, online UTD updates, TensorBoard + optional W&B logging, and periodic eval/checkpointing.
- **Tests**: [tests/test_dsrl.py](file:///home/ikhatri/Research/stable-placement/tests/test_dsrl.py) (registered in [pyproject.toml](file:///home/ikhatri/Research/stable-placement/pyproject.toml)).
- **Deferred to future iterations**: `pixels_state` / `vlm_state` observation encoders (`encode_prefix` / `denoise_from_prefix`) and stability-score reward shaping in `_compute_reward`.

