# trampoline_backflip on the CLOTH mat — the drop-flip-land policy (2026-11-29)

`policy.onnx` is Saumya's `trampoline_backflip` policy carried onto Namitha's
cloth trampoline: his `policies/trampoline_backflip/policy.onnx` distilled
inside the cloth drop-in env (`distill --behavior trampoline_backflip`, 250
episodes, actor mse 0.00014 rad², critic fitted on cloth returns). Same 61-obs
/ 14-action contract, normalizer baked in, 50 Hz. `model.zip` +
`vecnormalize.pkl` are the trainable form (`train-behavior --init-from`), the
files that never left Saumya's machine for the plate policy.

## What it does, measured (`scripts/eval_trampoline.py`, cloth, xml servos)

| 100 trials | flip ≥ 340° | flip ≥ 298° | flip + upright 2 s | beak contact | strict proposal metric |
|---|---|---|---|---|---|
| drop-in 8–18 cm | 98 | 100 | **100** | 0.95 s mean | 0 |
| drop-in 12–24 cm | 97 | 99 | **97** | 0.99 s mean | 0 |
| standing start | 100 | 100 | **100** | 0.65 s mean | 0 |

It drops onto the mat, bounces, completes the flip (touchdown at ~341°), lands
on both feet and holds. The strict column is zero for one reason: the beak
brushes the mat at the bottom of the arc in every trial (never under 0.1 s),
because the flip is as low as it was on the plate. Videos:
`docs/media/trampoline/deliverable-clone-drop12-24-ep{0,1,2}.mp4`,
`cloth-clone-dropin-ep0.mp4`, `cloth-clone-standing-ep0.mp4`.

## Replicate

```bash
cd microduck_local
uv run --with pytest pytest tests/test_trampoline.py -q           # 18 tests: cloth scene, contacts, terms
# score it (seeds 0-9 are the comparison set used all day)
uv run python scripts/eval_trampoline.py --policy policies/trampoline_backflip_cloth/policy.onnx \
    --mat cloth --start drop --drop-lo 0.08 --drop-hi 0.18 --episodes 100
uv run python scripts/eval_trampoline.py --policy policies/trampoline_backflip_cloth/policy.onnx \
    --mat cloth --start stand --episodes 100
# watch it
uv run render-rollout --policy policies/trampoline_backflip_cloth/policy.onnx --behavior trampoline_backflip \
    --out /tmp/rr --episodes 3 --seconds 5 --env MICRODUCK_TRAMP_MAT=cloth --env MICRODUCK_ACTUATOR=xml \
    --env MICRODUCK_SPAWN_FAMILY_PROBS=0,0,1 --env MICRODUCK_TB_DROP_LO=0.12 --env MICRODUCK_TB_DROP_HI=0.24
# rebuild the clone from Saumya's ONNX (deterministic; ~8 min)
MICRODUCK_TRAMP_MAT=cloth MICRODUCK_TRAMP_DR=1 MICRODUCK_ACTUATOR=xml MICRODUCK_SPAWN_FAMILY_PROBS=0.05,0.15,0.80 \
MICRODUCK_TB_DROP_LO=0.08 MICRODUCK_TB_DROP_HI=0.18 MICRODUCK_EPISODE_S=6 \
uv run distill --behavior trampoline_backflip --teacher policies/trampoline_backflip/policy.onnx \
    --run-name tramp-clone-cloth --episodes 250 && uv run export-walk runs/tramp-clone-cloth
```

The cloth itself: `MICRODUCK_TRAMP_MAT=cloth` on any trampoline env (0.5 ms
physics step, mat contact radius 2 cm + margin 1 cm, young 6e6). Why each of
those numbers, and everything that was tried on top of this policy and did
not beat it, is in `docs/trampoline-plan.md`.
