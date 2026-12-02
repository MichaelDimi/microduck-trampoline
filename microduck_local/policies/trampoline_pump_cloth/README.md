# trampoline_pump_cloth — standing multi-bounce pump policy on cloth

`policy.onnx` is the standing multi-bounce pump policy trained on `mat="cloth"` (`runs/multibounce-cloth`, `MICRODUCK_TB_MIN_BOUNCES=2`, 61-D obs / 14-D actions at 50 Hz, `VecNormalize` baked in).

Pair it with `policies/trampoline_backflip_cloth/policy.onnx` on the second bounce (`obs[55] = 0.0` at handoff):

- Jump 1 builds ~12 cm upright foot clearance on the cloth (`docs/media/trampoline/cloth-standing-jump-flip.mp4`).
- Handoff on bounce 2 launches into the backflip and lands upright (`8/10` flips `>= 340 deg` and `10/10` upright when handed off at `bounces >= 1` and `step >= 34`, with `0.26 s` mean physical head contact `dist <= 0`).
