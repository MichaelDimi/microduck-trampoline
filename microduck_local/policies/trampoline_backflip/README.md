# trampoline_backflip — trained MicroDuck ONNX policy

`policy.onnx` is the trained `trampoline_backflip` policy (`runs/tramp-v3-s6`, 6-stage reverse curriculum, `10.2M` total PPO steps). It takes the `61-D` MicroDuck observation vector (with `VecNormalize` statistics baked in) and outputs `14-D` joint position targets at `50 Hz`.

## Observation Phase Contract (`_tb_obs`)

Because pre-flip standing (`rot = 0°`) and post-flip standing (`rot = 360°`) alias in raw joint/IMU gravity observations, deployment must populate the two mirror-invariant `body_cmd` slots (`obs[57]` and `obs[59]`):

- `obs[57]` (`body_cmd[2]`): `clip(rot / (2 * pi), 0.0, 1.0)` where `rot` integrates `-gyro[1] * 0.02` and latches lower bound `5.2 rad` once `rot >= 5.2 rad`.
- `obs[59]` (`body_cmd[4]`): `1.0` if `rot >= 5.2` else `-1.0`.

## Evaluation Summary

| Condition | Episodes | Flips (`>=298°`) | Landed Upright | Mean Max Pitch | Mean Head Contact (`jaw_soft`) | Mean Stand Hold |
|---|---:|---:|---:|---:|---:|---:|
| Spring-plate standing | 10 | 10/10 | 10/10 | 357.9° | 0.06–0.18 s | 7.28 s |
| Spring-plate drop-in bounce | 10 | 10/10 | 10/10 | 357.8° | 0.00 s (7/10), 0.02–0.04 s (3/10) | 5.97 s |
| Spring-plate standing + DR/noise/delay/yaw | 10 | 10/10 | 10/10 | — | — | 7.03 s |
| Hardware BAM actuator + DR/noise/delay/yaw | 10 | 10/10 | 10/10 | — | — | 6.92 s |
| Deformable `<flexcomp>` cloth (`trampoline.py`, `0.00 m` stand) | 1 | 1/1 | 1/1 | 356.6° | — | 4.12 s |
| Deformable `<flexcomp>` cloth (`0.08–0.18 m` drops) | 3 | 0/3 | 0/3 | 31.2°–79.4° | — | 0.00 s |

**Known Limitations**:
1. From stationary standing, the beak (`jaw_soft`) lightly brushes the mat for `0.06–0.18 s` near `~317°` before feet touch down (`body_mat_s = 0.0` across all episodes).
2. Zero-shot transfer onto the deformable `<flexcomp>` cloth mat (`trampoline.py`) succeeds from stationary standing (`0.00 m` drop), whereas drop-ins of `0.08–0.18 m` stall.
