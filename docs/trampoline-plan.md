# Trampoline backflip: implementation plan

Written 2026-11-29 from the team handoff, after merging
`MichaelDimi/microduck-trampoline` main (Saumya's `trampoline_backflip`
behavior + spring-plate scene + ONNX, Namitha's `trampoline.py` cloth model and
`check_contacts.py`). Goal: stand on the CLOTH mat, build height over a few
bounces, backflip on the last one, land upright. Target: >= 70 % of >= 100
trials, no head/body contact, upright 2 s after landing, feet move < 0.5 m.

## What is already there (measured)

- `behaviors/trampoline.py`: 23-term reward, 5-stage reverse curriculum, three
  spawn families (landed / mid-air / bounce drop 8-26 cm), flip phase written
  into mirror-invariant obs slots 57 and 59. Scene = rigid plate on a slide
  spring (K=450, C=1.0) fitted to the 4 % cloth, geom named `floor` so every
  contact reader in the walk env treats the plate as the ground.
- Shipped `policy.onnx`: 10/10 flips on the plate (standing and drop-in), but
  the scorer counts a flip at >= 298 deg and tolerates 0.06-0.18 s of beak
  contact, so the strict metric has NOT been measured yet. On cloth: 1/1 from
  standing, 0/3 from 8-18 cm drops.
- `tests/test_trampoline.py`: 6 tests, all pass. In a worktree set
  `MICRODUCK_RL_DIR=/Users/michaeldimitrov/microduck-lab/microduck_rl` or the
  scene builder cannot find the upstream MJCF.
- No trainable checkpoint in the repo: `runs/tramp-v3-s6/{model.zip,
  vecnormalize.pkl}` are on Saumya's machine. Without them every cloth run
  starts from scratch (his chain was 10.2 M steps).

## Where it stands (2026-11-29, end of day) — read this first

**The deliverable is `microduck_local/policies/trampoline_backflip_cloth/`**:
Saumya's backflip policy on Namitha's cloth mat. It drops in, flips and lands
on its feet 100/100 (his reading) from 8-18 cm drops and from a stand; the
proposal's strict metric reads 0/100 because the beak brushes the mat at the
bottom of every flip. Its README has the numbers and the commands to score,
watch and rebuild it.

**What this branch adds to the repo** (all tested, `tests/test_trampoline.py`):
the cloth in the trainer (`trampoline_scene.py`: `MICRODUCK_TRAMP_MAT=cloth`,
pretension kept through `mj_setConst`, the 2 cm/1 cm contact that stops the
feet tunnelling), a finer physics step and a flex-aware contact scan
(`walk_env.py`), `distill --behavior` (a trick's ONNX back into trainable
form), the scorer (`scripts/eval_trampoline.py`) and checkpoint scorer, lab
launch bodies (`scripts/teach_cloth_dropin.json`, `teach_cloth_curriculum.json`),
and in the recipe: `head_clear` airborne-only, `landed_hold` gated on head and
tilt, a one-time `stuck_landing` bonus, and an optional head-rest terminal
(`MICRODUCK_TB_HEAD_REST_S`).

**What did NOT work, so nobody repeats it**: eight training runs on the cloth
(seven fine-tunes, one 7-stage chain from scratch) never beat the policy
above. With a plate-fitted critic the flip collapsed; with a cloth-fitted
critic the flip survived but every landing drifted into a beak-supported
pose within 200-400 k steps; the from-scratch chain never learned to launch
(stage 5: 0.3 flights/episode, 1 cm of air). Details, numbers and the
reasoning for each are in the run log below.

**Not merged**: the standing-start bounce task (`trampoline_bounce`, the
launch skill this chain lacked) is on branch `claude/sharp-taussig-19b8aa`.

---

## 2026-11-29, late: why every fine-tune slid, and the run that did not

Three plate fine-tunes in a row (`train-behavior` at ~7,000 steps/s on the
plate, 5 min per 2 M steps, scored on the original seeds):

| run | change | best checkpoint | final (2 M) |
|---|---|---|---|
| 0b189b | `calm_landed` 1 -> 8, `stuck_landing` 25 -> 60 | 100 k: 9/10 holds | 0/10 holds, swing 223 deg |
| e5efba | + `calm_landed` gated on BOTH FEET DOWN (it was gated on the rotation counter and charged the spin in the air) | 100 k: 10/10 holds, beak 0.27 s | 2/10 holds, swing 265 deg |
| **38af94** | + `MICRODUCK_FREEZE_OBS_NORM=1` | — | **10/10 holds, beak 0.24 s, body 0.01 s; every checkpoint 8-10/10** |

**The slide was the observation normalizer.** A warm start loads
`vecnormalize.pkl` and SB3 leaves it `training=True`, so its running
mean/variance keep moving under the policy for the whole run. Every warm
start of the day — plate and cloth, three economies, two critics — peaked at
100-300 k and then degraded; with the statistics frozen the same recipe
holds its gains through 2 M. `train_behavior.py` has the knob; it is on in
`scripts/teach_plate_dropin.json`.

The user's eye drove the two reward changes: the post-landing swing (95-98
deg peak-to-peak, priced at -0.04/step) and the forward lean at touchdown
(+12-20 deg). With 38af94: lean +11 deg plate / +9 cloth, swing 121 / 71.
What the intermediate run had taught (0.42 m of backward travel, 8/10 off
the mat, landing the drop on its trunk base) is measured in the log below
and gone in 38af94 — see the probe table in the chat log of that evening.

## Status 2026-11-29 (evening): cloth tuned, trainer wired, ready to launch

Everything below Phase 0-2 of the original plan is DONE and measured; what
remains is the training itself (Phase 2 step 7) and the standing-start
curriculum (Phase 3). Numbers are from `scripts/eval_trampoline.py`, the one
scorer, 10 episodes each unless stated.

### The cloth, as measured

| question | answer |
|---|---|
| does the cloth match the plate? | yes at Namitha's defaults: 15 cm ball drop rebounds 10.8 cm on the cloth, 10.7 on the plate (72 % vs 71 % returned). The plate was fitted to this mat; nothing to retune. |
| edge damping | inert: 0.02..0.4 moves the rebound 0.04 cm |
| young | 9e6 matches the plate's dip (9.1 vs 8.7 cm) but returns less (10.1 cm); 6e6 kept |
| largest stable physics step | **0.5 ms** (implicit or implicitfast; Euler needs 0.25). 1 ms is unstable at every mesh (7/9/11), with or without pretension, and Rayleigh damping makes it WORSE. A 0.8 kg mat holds 1 ms but rebounds 13.9 cm; not the same trampoline. |
| stiffness margin at 0.5 ms | x1.05 blows up, x0.6 fine: the DR band is **softer only**, 0.67..1.0 |
| `mj_setConst` (DR reset, BAM) | slackens the mat: rest lengths 0.100 -> 0.104, rebound 10.8 -> 7.4 cm. `reassert_pretension` restores them; `_tb_reset` calls it. |
| the duck's feet | **tunnel through** a 4 mm-radius mat (feet 26 cm under it, trunk on top) while a 5 cm ball never does. Contact **margin 1 cm** stops it; **radius 2 cm** (grid lowered so the top stays 0.254 m) lands best: standing flips hold 6/6, least body contact. |
| throughput | 272 steps/s for one env standing (40 substeps); the trainer at 8 envs: **616-625 steps/s** aggregate, so a 2 M-step stage is ~55 min at 8 envs, less at 32. |

### Saumya's policy, rescored (plate policy, no DR)

| mat / start | flips >= 340 | landed + held 2 s (his reading) | head brush | body contact | strict metric |
|---|---|---|---|---|---|
| plate / standing | 10/10 | 10/10 | 10/10 eps, 0.19 s | 0/10 | **0/10** |
| plate / drop 8-18 cm | 10/10 | 10/10 | 10/10, 0.27 s | 7/10 | **0/10** |
| cloth / standing | 10/10 | 10/10 | 10/10, 0.4-1.2 s | 10/10, 0.2-1.7 s | **0/10** |
| cloth / drop 8-18 cm | 10/10 | 10/10 | 10/10, 0.2-1.5 s | 10/10, 1-7 s | **0/10** |
| cloth / drop, zero action | 0/4 | 0/4 | lies on its head | | 0/4 |

So his README's 10/10 reproduce under his reading, on BOTH mats once the
mat's contact is fixed (his 0/3 cloth drops were the tunnelling). The strict
metric fails every trial for the same two reasons on both mats: the beak
brushes the mat on the way round, and after a drop-in the duck sits or
kneels on the mat for seconds before (or instead of) standing. Those are the
training targets, not the physics.

### What was built

- `trampoline_scene.py`: `mat="cloth"` (MICRODUCK_TRAMP_MAT), pretension,
  rest-length restore, dent height under the trunk.
- `walk_env.py`: `physics_dt` (substeps derived, control step unchanged),
  `surface_flex` + `_surface_partners`, the one contact scan that sees a flex.
  Head/body readers in `behaviors/headstand.py` route through it on cloth.
- `behaviors/trampoline.py`: cloth-aware surface height, stiffness DR,
  `MICRODUCK_TB_DROP_LO/HI`, stages 6-7 (cloth drop-in, cloth standing).
- `distill.py --behavior`: clones a trick's ONNX inside its BehaviorEnv.
  `runs/tramp-clone-s6` is Saumya's policy back in SB3 form (mse 0.00011
  rad^2, critic fitted), scoring identically on the plate. **This is the
  answer to the missing checkpoint**: the actor and normalizer are in the
  ONNX; only the optimizer state is lost.
- `scripts/eval_trampoline.py`: the proposal's metric, both mats, both
  starts, zero-action floor. `scripts/teach_cloth_dropin.json`: the launch.
- 13 tests in `tests/test_trampoline.py`.

### The launch (stage 6, cloth drop-in, from the clone)

Through the lab, so it is watched:

    curl -s -X POST http://127.0.0.1:8788/teach -H 'content-type: application/json' \
         -d @microduck_local/scripts/teach_cloth_dropin.json

Weights over Saumya's stage 6: `head_clear` 2.5 -> 3.0, `gentle_head`
2.0 -> 4.0 (the brush is the strict metric's first failure; a moderate
raise, since a heavy attempt tax stops the trick). Drop window 8-18 cm,
80 % drop-in spawns, 6 s episodes, mat DR on, 2 M steps. Score with the
scorer on cloth drops: the numbers to beat are 10/10 flips, 0/10 strict.
Then stage 7 (standing start) the same way with `MICRODUCK_SPAWN_FAMILY_PROBS`
0.05,0.10,0.35 and 8 s episodes.

### Replay of one cloth drop with the clone (seed 0), and what it found

- **Beak first touches at 0.58 s, 170 deg, inverted.** `head_clear`'s gate was
  open there but the term read 0.000: the head was already inside its 5 cm
  dead band, having paid 1.5/step until 0.46 s. `gentle_head` fired -2.0 on
  the touch and -1.2 per frame after. Not a missed signal on a standing
  start.
- **On drop-ins it WAS missed.** Surveyed over 10 episodes per row with the
  clone, first contact comes at 291-337 deg on the plate and 280-325 on the
  cloth, and the gate closed at 286 deg (5.0 rad): `head_clear` paid in
  0/95 plate brush frames and 10/274 cloth ones. Fixed: open until both feet
  are down (`_tb_head_clear`, pinned by
  `test_head_clear_pays_through_the_landing_phase_while_airborne`). After
  the fix it pays on the step before the brush in 5/10 drop-ins per mat;
  the other 5 are already inside the dead band and ramped earlier.
- **The body penalty fires on the kneel** (-2.5/step, 184 of 300 frames) and
  zeroes `landed_hold` in every one of those frames. Caveat: most of those
  contacts are the shins (`leg`, `leg_2`) and the trunk base INSIDE the 1 cm
  contact margin (dist +0.002..+0.009), where the mat pushes weakly. Left as
  is (cloth fixed for this experiment); it inflates "body contact" in the
  strict metric and is the thing to revisit before the final 100-trial eval.
- **A lab launch inherits `MICRODUCK_ACTUATOR=bam` from the lab's own
  environment.** The first launch (e3b674) recorded it and was stopped at
  65k steps; everything else here (Saumya's chain, the clone, the scorer)
  runs the XML servos. The launch body now pins `MICRODUCK_ACTUATOR=xml`.
  Read the knobs back off `behavior.json` before describing a run.

### Run 1, cf8856: stopped at 850 k — landed_hold paid an arch on beak and feet

Watched at ~800 k (`watch-training`, video in `docs/media/trampoline/`): the
mat collision is right, but the policy finished every drop-in lying ARCHED
on its beak and both feet with the trunk clear of the mat — head on the mat
5 s/episode, body contacts 0, hold 0/6 — and `landed_hold` paid it 500-800
an episode (its `upright` factor had a 0.25 floor for a horizontal trunk and
it never looked at the head), more than `gentle_head` charged. Reward went
968 -> -120 (360 k, the warm-start dip) -> 540 (810 k) climbing INTO that
pose. Fixed: `landed_hold` is zero when the head touches the mat or the
trunk is past 45 deg (`test_landed_hold_pays_nothing_for_an_arch_on_beak_and_feet`).
Its 500 k checkpoint is still scored below for the record.

### Run 2, 74dd96 (the live one)

`teach-trampoline_backflip-74dd96`: same launch body, fixed reward. Early
reward reads much lower (195 at 74 k vs 1171 for run 1) because the clone's
crouched, shin-touching drop-in landings no longer count as a hold — the
floor moved, not the policy.

### Run 2, 74dd96: stopped at 820 k — the warm start's flip was destroyed

With the arch no longer paid, the dip turned destructive: reward -660 at
320 k crawling to -320 at 820 k, no flips at all (27-53 deg on every drop),
every episode ending in a tilted crouch with the beak on the mat. Not a
reward hole this time: a 1e-3 learning rate on a CLONED policy erased the
flip before the landing could be reshaped (the first run kept its flips under
the same rate only because the arch paid as well as a stand did).

### Run 3, 0cb521: a bit-identical replica of run 2 — the LR knob was a no-op

`MICRODUCK_LR_START/END` only set the from-scratch schedule; a warm start
already runs the hardcoded fine-tune schedule 2e-4 -> 3e-5
(`train_behavior.py`, "cool fine-tune schedule"). Same seed, same rewards to
three decimals, same collapse. Which also says the collapse is not the
learning rate.

**The cause, read off the term trace (both runs):** between 106 k and 213 k
`flip_progress` fell 1.58 -> 0.31/step while `head_clear` rose 0.28 ->
0.95/step. `head_clear` paid at ANY angle between 0.2 rad and the landing,
feet down or not — so a duck that starts a flip, aborts, and stands tall
with the rotation counter stuck above 0.2 rad collected ~0.95 x 3 per step
for whole episodes, more than a finished flip earns. The arch had hidden
this in run 1 by paying even better. Fixed: `head_clear` pays only while
AIRBORNE (either foot down closes it), pinned in the test. On the clone it
now reads 34/episode on drops and 3 from a stand — the flight only — with
`landed_hold` 1224-1340 and `flip_progress` ~530 dominating an episode of
~2000, which is the economy a flip-then-stand policy should see.

### Run 4 (the live one): same body, airborne-only head_clear

LR knobs dropped from the launch body (they were inert).

### Run 5, 1221fb: the flip survives once the critic matches the env

Re-distilled the teacher INSIDE the cloth drop-in env under the current
economy (`runs/tramp-clone-cloth`, mse 0.00014, critic fitted to cloth
returns, 9/10 flips at 340 deg, 10/10 holds). Fine-tuning from it, the flip
never degrades — 10/10 at every checkpoint — so the earlier collapses were
the plate-fitted critic's garbage advantages, as this repo's distill notes
warn. (`runs/tramp-clone-s6-original` is the untouched plate clone.)

| checkpoint | flips >= 340 | upright 2 s | beak contact |
|---|---|---|---|
| cloth clone | 9/10 | 10/10 | 0.85 s |
| 33k | 10/10 | 10/10 | 1.78 s |
| 57k | 10/10 | 10/10 | 2.32 s |
| 82k | 10/10 | 9/10 | 3.76 s |
| 106k | 10/10 | 8/10 | 1.92 s |
| live 385k | 10/10 | 6/10 | 2.30 s |

What fails now is the LANDING: beak contact never improves and between
344 k and 401 k `landed_hold` fell 1.9 -> 0.6/step while `gentle_head`
doubled — the beak-down landing crouch again. Stopped at ~410 k; the 33 k
checkpoint is kept as `runs/tramp-flip-33k`.

### Run 6 (the live one): the landing stage on cloth, from the 33 k checkpoint

Two changes, both asked for: drop-ins 12-24 cm (more energy and airtime to
come all the way round), and a new one-time term `stuck_landing` (weight
40): paid once per episode at the first both-feet touchdown after the flip,
(rot/2pi)^2 x uprightness, nothing with the head on the mat — the instant
that went wrong had no price before. Priced on the 33 k policy: 5-20 per
episode, paid on 3-8 of 8 touchdowns; zero action 0. Spawns are Saumya's
stage 2 on cloth: 35 % standing holds, 45 % mid-flip at 240-327 deg, 20 %
drop-ins; 1 M steps, checkpoints every 100 k. Scored on the ORIGINAL 10
drops (8-18 cm) for comparability.

### Run 6, 4d11bf: the landing stage traded the flip away — stopped at ~600 k

The stand after landing improved (upright 5/6 on the probe) but the flip
itself degraded, measured on the same 12-24 cm drops against the cloth clone:
touchdowns before the flip completes **1.5 -> 5.1**, head on the mat while
airborne **0.26 -> 1.04 s**, rotation at touchdown **341 -> 330 deg**, flip
done at **0.8 -> 1.9 s**, 6/8 completed. With 80 % of episodes starting
mid-flip or standing — and a standing hold paying the economy's biggest term
all episode — the policy learned to land the drop, stand, and flip late from
a near-stand, hitting its head on the way round. Practising the landing in
isolation is not the route.

### Run 7 (the live one), b49408: drop-ins first, the bonus shapes the landing

From the cloth clone (clean flip), 70 % drop-ins at 12-24 cm, 25 % mid-flip
landings, 5 % standing holds, `stuck_landing` 40, 2 M steps, checkpoints
every 100 k. Scored against the clone on the original 10 drops; the flip-
quality probe (aborts, head in flight, rotation at touchdown) is the second
read. Open metric question for the user: the strict scorer counts shins
brushing the mat inside the 1 cm contact margin as a body collision, which
no crouched landing passes.

### Run 7, b49408: flip intact, landing lost again — stopped at ~600 k

Flips 10/10 at every checkpoint (360 deg in every probe episode), but the
landing drifted the same way as runs 5 and 6: upright holds 9 -> 2 -> 7 of
10 at 100/200/300 k, beak contact 3.5 -> 5.6 -> 6.7 s. Final poses: four of
five with the trunk horizontal, feet down, beak on the mat; the fifth
upright with the neck folded 90 deg onto the mat (a tripod). The
touchdown bonus paid ~11/episode and did not change it.

### Where that leaves the fine-tune route (2026-11-29 evening)

Seven fine-tunes, none better than the cloth clone on any strict axis. Once
the critic matched the env the flip always survived; the landing always
drifted into a beak-supported pose within 200-400 k steps — easy to balance
in, found by exploration before a true stand on a soft mat, and taken
despite being priced. Practising landings alone (run 6) eroded the flip
instead. Switching strategy, on the user's call:

1. **Score the clone as the deliverable** (`scripts/eval_trampoline.py`,
   100 trials per row): elevated start, self-lift start, and the clone with
   a handoff to the shipped `alpha_stand` at touchdown (10/10 handoffs, 9/10
   end upright and head-clear on a 10-drop test; `--handoff`). The scorer
   now also reports body contact counting only PENETRATING contacts
   (`body_pen_s`, `success_pen`) so the margin question is a number: on a
   3-drop smoke it did not rescue the strict score (3/3 still penetrate).
2. **The from-scratch cloth curriculum** (`scripts/teach_cloth_curriculum.json`):
   all 7 stages on the cloth, 10 M steps split 0.77/1.15/1.15/1.54/2.31/
   1.54/1.54 M, ~3.7 h at 750 steps/s, checkpoints every 500 k. A policy
   that learns to bounce on the cloth from the start should flip higher
   than the plate clone (whose mid-flip beak brush is the other strict
   failure).

### The 100-trial table (cloth clone, proposal metric)

| 100 trials | flip >= 340 | flip >= 298 | flip + upright 2 s | beak contact | body penetrating | strict |
|---|---|---|---|---|---|---|
| drop-in 8-18 cm | 98 | 100 | 100 | 0.95 s mean | 99/100 trials, 0.08 s | 0 |
| drop-in -> alpha_stand handoff | 100 | 100 | 26 | 1.83 s | 100/100 | 0 |
| standing start | 100 | 100 | 100 | 0.65 s | 0/100 | 0 |

The handoff is dropped (alpha_stand holds 26/100 on the cloth). The strict
zero is the beak brush at the bottom of the arc in EVERY trial (never under
0.1 s): the plate-trained flip is too low. Videos:
`docs/media/trampoline/cloth-clone-dropin-ep0.mp4`, `cloth-clone-standing-ep0.mp4`.

### Run 8 (the live one): the 7-stage curriculum from scratch on cloth

`teach-trampoline_backflip-f338fa-s1..s7`, launched 2026-11-29 18:40 from
`scripts/teach_cloth_curriculum.json`: no warm start, cloth, xml servos,
drops 12-24 cm, weights get_air 4.5 / head_clear 3 / gentle_head 4 /
stuck_landing 40 / stick_it 1.2, 10 M steps split 0.77/1.15/1.15/1.54/2.31/
1.54/1.54 M, checkpoints every 500 k, ~3.7 h. Stage 1 = stand steady on the
cloth. Scored per stage on the original 10 drops and 10 stands when the
chain ends.

### The run (launch body)

`teach-trampoline_backflip-0cb521`: 2 M steps, 32 envs, cloth drop-in
8-18 cm, warm start `tramp-clone-s6`, checkpoints every 500 k
(`MICRODUCK_CHECKPOINT_EVERY`, new env knob). Scored afterwards with

    uv run python scripts/score_trampoline_checkpoints.py runs/teach-trampoline_backflip-0cb521 \
        --mat cloth --start drop --episodes 10 --teacher runs/tramp-clone-s6/policy.onnx

(seeds 0-9, the same drops as the baseline table). Multi-bounce starts and
fall recovery are deliberately left for later.

---

# Original plan (2026-11-29, morning)

## Phase 0: baseline and the real scorer (30-60 min)

1. Ask Saumya for `runs/tramp-v3-s6/model.zip` + `vecnormalize.pkl` and his
   cloth eval script. Drop them into `microduck_local/runs/tramp-v3-s6/`.
2. `render-rollout --policy policies/trampoline_backflip/policy.onnx
   --behavior trampoline_backflip` from the standing and bounce spawns; read
   the contact sheet, confirm the 10/10 by eye.
3. Write `scripts/eval_trampoline.py`, the ONE scorer every later number comes
   from: flip >= 2*pi - tol (say 340 deg; state the tolerance), zero head and
   body mat contacts over the whole episode, upright for 2 s after touchdown,
   foot displacement < 0.5 m, N >= 100, elevated-start and self-lift reported
   as separate rows, scene selectable (plate / cloth). Score the shipped
   policy with it on the plate first. That number, not 10/10, is the baseline.

## Phase 1: tune the cloth (30-90 min)

Run from the repo root: `uv run --project microduck_local python trampoline.py --test`.

1. Record the plate's own drop numbers (`--plate`): dip, contact time,
   rebound %. They are the target, since the policy was trained against them.
2. Sweep `--young` then `--damping`, one at a time, at tension 0.04. Pick the
   cloth that reproduces the plate's rebound and contact time within ~10 %.
   Write the table into this file.
3. Timestep sweep, same drop: the cloth runs at 0.25 ms against the plate's
   2 ms, which is 8x the substeps per 50 Hz control step and will set the
   training throughput. Find the largest of 0.25 / 0.5 / 1.0 ms with no
   MuJoCo warnings at the chosen stiffness.
4. `check_contacts.py` with the chosen params: five poses, nothing falls
   through, no UNSTABLE flag, feet and head are the parts reported.

## Phase 2: cloth into the trainer, first drop-in run (2-4 h)

Files: `trampoline_scene.py`, `behaviors/env.py`, `behaviors/trampoline.py`,
`walk_env.py`, `behaviors/headstand.py` (the contact helpers live there),
`tests/test_trampoline.py`.

1. Scene: `scene_trampoline_xml(mat="plate" | "cloth")`, chosen by
   `MICRODUCK_TRAMP_MAT`. The cloth variant emits Namitha's `<flexcomp>` block
   plus the timestep override, keeps the duck first (freejoint at qpos[0:7],
   servos at qpos[7:21]) and pads every keyframe by the flex dof count the
   way `_patch_keyframes` pads one zero for the spring today.
2. Pretension is a POST-COMPILE edit (rest lengths are fixed at compile), so
   the env needs a model hook after `MjModel` loads; call Namitha's
   `pretension()` there. Assert the mat is taut (edge length > rest length).
3. Contacts: `_foot_contacts`, `_head_on_floor`, `_body_floor_contacts`,
   `_gentle_plant_pen` all test `geom == floor_geom`. A cloth contact carries
   geom = -1 and the mat in `contact.flex`. Add one env predicate
   `_on_surface(i)` (floor geom OR mat flex id) and route all four through it.
   Test: drop the duck upright and on its back on the cloth, assert feet
   register in the first case and body contacts in the second.
4. Surface height: `_tb_surface_z` reads `geom_xpos[floor_geom]`; on cloth
   read `data.flexvert_xpos` under the trunk (mean z of vertices within ~8 cm
   of the trunk xy). `_tb_spawn_mid_air` hardcodes `surf = 0.254`; use the
   same function. `_tb_get_air`'s pump term (`0.250 - surf`) then measures the
   real mat dip.
5. DR: `_tb_reset` randomises `jnt_stiffness` of the spring; on cloth
   randomise whichever of `flex_edgestiffness` / `flex_edgedamping` is
   runtime-writable in MuJoCo 3.10 (check; if young is not, vary it per run).
6. Throughput: a 20 k-step smoke run on the cloth scene, read steps/s, write
   it here. Everything below is sized by it.
7. Launch through the lab (`POST /teach`, not a bare `train-behavior`):
   `--init-from runs/tramp-v3-s6`, stage-6 knobs, cloth scene, bounce family
   weighted up, `_tb_spawn_bounce` range narrowed to 8-18 cm for the
   comparison. Score with `eval_trampoline.py` drop-in rows against Saumya's
   0/3. Price zero action on the same spawns first (episode length and score).

## Phase 3: standing start, several bounces (0.5-1 day)

1. Bounce counter in `_tb_update`: a bounce counts on the airborne -> both
   feet down transition, only after the feet have actually left the mat.
   Expose it in obs slot 55 (free and mirror-invariant, like 57 and 59) as
   `min(bounces, N) / N` so pre-flip bounces do not alias.
2. Terms: `bounce_apex` (feet clearance at each apex, gated rot < 0.3) and
   `bounce_count` (per upright bounce). Flip terms gated behind
   `MICRODUCK_TB_MIN_BOUNCES`.
3. Curriculum stages 7-8: (7) standing start on cloth, bounce terms on, flip
   terms off, until mean bounces >= 2 with rising apex; (8) flip terms on
   after N bounces, standing start, 8 s episodes. Read `env.reward_sums` at
   each rung before trusting a new term.
4. Render one rollout stand -> bounces -> flip -> landing, keep the mp4.

## Phase 4: final evaluation

`eval_trampoline.py` on cloth, N >= 100 per row, DR/noise/delay on:
drop-in (elevated start) and standing (self-lift) reported separately.

## Risks

- Throughput: 8x substeps could make a 2 M-step stage take a day on CPU.
  Phase 1 step 3 is the lever.
- No `model.zip` means a from-scratch cloth chain (~10 M steps).
- Beak contact already present on the plate; the strict scorer may read well
  under 10/10 before any cloth work starts.
