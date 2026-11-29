from .airflip import *  # noqa: F401,F403 — cascades the full upstream namespace

# ---------------------------------------------------- trampoline_backflip
# Airborne backflip assisted by the elastic trampoline mat (trampoline.py's
# spring-plate model, K=450 N/m, C=1.0 N*s/m). Unlike `backflip` (floor
# somersault that presses the head/back against the ground), this behavior
# rewards jumping clear of the mat, tucking in mid-air for fast backward
# spin, opening before touchdown, and sticking the landing upright.


def _tb_update(env) -> None:
    """Integrate backward pitch rotation, latching completion once past _BF_DONE."""
    w = env._gyro
    lo = _BF_DONE if env._bf_rot >= _BF_DONE else 0.0
    env._bf_rot = min(max(env._bf_rot - C.CTRL_DT * float(w[1]), lo), _BF_FULL)


def _tb_obs(env) -> None:
    """Write onboard IMU flip progress into mirror-invariant body_cmd slots.

    Prevents pre-flip upright (rot=0) and post-flip upright (rot=2*pi) from
    aliasing to the exact same 61-D observation vector. Both slots (body_cmd[2]
    = z, body_cmd[4] = pitch) do not negate under bilateral mirroring.
    """
    rot = float(getattr(env, "_bf_rot", 0.0))
    env.body_cmd[2] = float(np.clip(rot / _BF_FULL, 0.0, 1.0))
    env.body_cmd[4] = 1.0 if rot >= _BF_DONE else -1.0


def _tb_surface_z(env) -> float:
    """Current world z of the trampoline jumping mat top surface."""
    return float(env.data.geom_xpos[env.floor_geom][2]) + 0.004


def _tb_stand_clearance(env) -> float:
    """Standing trunk clearance above the unloaded trampoline surface."""
    return float(env.stand_z) - 0.254


def _tb_airborne(env) -> bool:
    c = env.foot_contact_state
    return not (c["left"] or c["right"])


def _tb_landed_hold(env) -> float:
    """Standing upright on both feet on the trampoline after flipping."""
    if env._bf_rot < _BF_DONE:
        return 0.0
    c = env.foot_contact_state
    if not (c["left"] and c["right"]) or _body_floor_contacts(env) > 0:
        return 0.0
    g = env._projected_gravity()
    d2 = float(g[0] ** 2 + g[1] ** 2)
    upright = (0.25 + 0.45 * float(np.exp(-d2 / 0.5))
               + 0.30 * float(np.exp(-d2 / 0.05)))
    # Measure trunk height relative to the sagging trampoline mat surface.
    clr = float(env._trunk_xpos[2]) - _tb_surface_z(env)
    dz2 = (clr - _tb_stand_clearance(env)) ** 2
    tall = (0.5 * float(np.exp(-dz2 / 0.08 ** 2))
            + 0.5 * float(np.exp(-dz2 / 0.03 ** 2)))
    return upright * (0.15 + 0.85 * tall)


def _tb_stand_pose(env) -> float:
    """Finish in DEFAULT_POSE, gated by uprightness so falling pays 0."""
    if env._bf_rot < _BF_DONE:
        return 0.0
    c = env.foot_contact_state
    if not (c["left"] and c["right"]):
        return 0.0
    return float(_upright(env)) * _bf_stand_pose(env)


def _tb_get_air(env) -> float:
    """Both feet clear of the trampoline mat + mat-pump / upward launch slope."""
    if env._bf_rot >= 4.9:
        return 0.0
    surf = _tb_surface_z(env)
    c = env.foot_contact_state
    air_score = 0.0
    if not (c["left"] or c["right"]):
        zl = float(env.data.geom_xpos[env.foot_geoms["left"]][2]) - surf
        zr = float(env.data.geom_xpos[env.foot_geoms["right"]][2]) - surf
        air_score = float(np.clip(min(zl, zr) / 0.16, 0.0, 1.0))
    # Early pump/launch slope (rot < 0.8): reward compressing the trampoline mat
    # (storing elastic energy) and rebounding upward into flight.
    pump = 0.0
    if env._bf_rot < 0.8:
        vz = float(env.data.qvel[env._root_qvel + 2])
        dip = float(np.clip((0.250 - surf) / 0.06, 0.0, 1.0))
        up = float(np.clip(vz / 1.4, 0.0, 1.0))
        pump = max(0.35 * dip, 0.55 * up)
    return min(1.0, max(air_score, pump))


def _tb_flip_progress(env) -> float:
    """Backward-rotation progress [0, 1] with linear+quadratic slope from 0."""
    p = env._bf_rot / _BF_FULL
    return float(0.25 * p + 0.75 * (p ** 2))


def _tb_head_clear(env) -> float:
    """Keep the head well above the trampoline mat during the flip."""
    if not (0.2 < env._bf_rot < 5.0):
        return 0.0
    hz = float(env.data.xpos[_jaw_bid(env)][2]) - _tb_surface_z(env)
    return float(np.clip((hz - 0.05) / 0.10, 0.0, 1.0))


def _tb_push_off(env) -> float:
    """Backward pitch rate during launch (rot < 70 deg), peaked ~8 rad/s."""
    if env._bf_rot >= 1.2:
        return 0.0
    rate = max(0.0, -float(env._gyro[1]))
    bell = float(np.exp(-((rate - 8.0) ** 2) / (3.0 ** 2)))
    return 0.6 * bell + 0.4 * min(1.0, rate / 8.0)


def _tb_spin_back(env) -> float:
    """Airborne backward spin rate while flipping."""
    if env._bf_rot >= _BF_DONE:
        return 0.0
    if not (_tb_airborne(env) or env._bf_rot < 1.0):
        return 0.0
    return min(1.0, max(0.0, -float(env._gyro[1])) / 10.0)


def _tb_tuck_spin(env) -> float:
    """Compact inertia while spinning backward in the air."""
    if not (0.8 < env._bf_rot < 4.7) or not _tb_airborne(env):
        return 0.0
    return _af_tuck_spin(env)


def _tb_body_contact_pen(env) -> float:
    """Penalty for trunk/hips/legs touching the trampoline mat (<= 0)."""
    n = _body_floor_contacts(env)
    return -min(1.0, float(n) / 2.0)


def _tb_head_contact_pen(env) -> float:
    """Penalty for head hitting or resting on the trampoline mat (<= 0)."""
    pen = _gentle_plant_pen(env)
    if _head_on_floor(env):
        pen = min(0.0, pen - 0.6)
    return float(max(-1.0, min(0.0, pen)))


def _tb_no_jaw_parking_pen(env) -> float:
    """Pre-flip jaw parking penalty relative to the trampoline surface (<= 0)."""
    if getattr(env, "_bf_rot", 0.0) >= 0.3:
        return 0.0
    z = float(env.data.xpos[_jaw_bid(env)][2]) - _tb_surface_z(env)
    if z > 0.12:
        return 0.0
    return -min((0.12 - z) / 0.06, 1.0)


def _tb_reset(env) -> None:
    """Optionally randomize trampoline spring stiffness/damping per episode."""
    if not os.environ.get("MICRODUCK_TRAMP_DR"):
        return
    try:
        j = env.model.joint("spring")
    except KeyError:
        return
    r = env._rng
    env.model.jnt_stiffness[j.id] = r.uniform(300.0, 480.0)
    env.model.dof_damping[j.dofadr[0]] = r.uniform(0.8, 1.3)


def _tb_spawn_landed(env):
    """Standing upright on the trampoline with flip credited."""
    env._bf_rot = _BF_FULL
    return env._get_obs()


def _tb_spawn_bounce(env):
    """Dropped upright onto the trampoline to practice bounce-launch absorption."""
    r = env._rng
    rq = env._root_qpos
    env.data.qpos[rq + 2] += r.uniform(0.08, 0.26)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env.prev_joint_vel = env._joint_vel().copy()
    env._bf_rot = 0.0
    return env._get_obs()


def _tb_spawn_mid_air(env):
    """Airborne mid-flip spawn above the trampoline mat with backward spin."""
    r = env._rng
    d, m = env.data, env.model
    lo = float(_spawn_knob(env, "MICRODUCK_TB_SPAWN_LO", "1.4"))
    hi = float(_spawn_knob(env, "MICRODUCK_TB_SPAWN_HI", "5.3"))
    rot = r.uniform(lo, hi)
    pitch = -rot
    d.qpos[:] = 0.0
    rq, rv = env._root_qpos, env._root_qvel
    d.qpos[rq + 3:rq + 7] = [np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]

    # Tucked while spinning through inverted; opening legs for landing past ~250 deg.
    if rot < 4.4:
        hip = r.uniform(0.8, 1.3)
        knee = r.uniform(0.9, 1.4)
        for adr in env.joint_qpos_adr:
            d.qpos[adr] = r.uniform(-0.08, 0.08)
        d.qpos[env.joint_qpos_adr[2]] = -hip
        d.qpos[env.joint_qpos_adr[11]] = hip
        d.qpos[env.joint_qpos_adr[3]] = -knee
        d.qpos[env.joint_qpos_adr[12]] = knee
        d.qpos[env.joint_qpos_adr[5]] = r.uniform(-1.3, -0.7)
        d.qpos[env.joint_qpos_adr[6]] = r.uniform(-1.3, -0.7)
    else:
        for i, adr in enumerate(env.joint_qpos_adr):
            d.qpos[adr] = float(env.default_pose[i]) + r.uniform(-0.1, 0.1)

    surf = 0.254
    d.qpos[rq + 2] = surf + r.uniform(0.16, 0.34)
    d.qvel[:] = 0.0
    # Airborne vertical velocity appropriate to flip phase (rising early, falling late).
    if rot < 1.2:
        d.qvel[rv + 2] = r.uniform(0.8, 1.8)
    elif rot < 2.6:
        d.qvel[rv + 2] = r.uniform(0.2, 1.2)
    elif rot < 4.2:
        d.qvel[rv + 2] = r.uniform(-0.4, 0.4)
    else:
        d.qvel[rv + 2] = r.uniform(-1.1, -0.2)
    d.qvel[rv + 4] = -r.uniform(6.0, 12.0)  # backward pitch spin
    d.ctrl[:] = d.qpos[env.joint_qpos_adr]
    mujoco.mj_forward(m, d)
    env.prev_joint_vel = env._joint_vel().copy()
    env._bf_rot = rot
    return env._get_obs()


_register(Behavior(
    id="trampoline_backflip",
    emoji="🤸",
    title="Trampoline backflip",
    description=(
        "Bounce on the elastic trampoline mat, launch into the air, tuck "
        "through a full backward flip, and land upright on both feet."
    ),
    how_it_learns=(
        "The trampoline's spring mat returns bounce energy so the duck can "
        "get airborne without external forces. A reverse curriculum teaches "
        "standing balance on the compliant mat first, then landing, mid-air "
        "tucking and spin, bounce launch, and full flips from standing."
    ),
    keywords=("trampoline backflip", "trampoline flip", "trampoline",
              "bounce backflip", "bouncy backflip"),
    terms=(
        RewardTerm("landed_hold", "Big points for standing upright on the trampoline after flipping",
                   8.0, _tb_landed_hold),
        RewardTerm("flip_progress", "Points as the backward flip rotation adds up",
                   2.0, _tb_flip_progress),
        RewardTerm("get_air", "Points for jumping clear of the trampoline mat",
                   3.0, _tb_get_air),
        RewardTerm("head_clear", "Points for keeping the head off the mat during the flip",
                   1.5, _tb_head_clear),
        RewardTerm("push_off", "Points for generating backward rotation at launch",
                   2.0, _tb_push_off),
        RewardTerm("head_throw", "Points for throwing the head back at launch",
                   2.0, _af_head_throw),
        RewardTerm("spin_back", "Points for spinning backward in the air",
                   2.5, _tb_spin_back),
        RewardTerm("tuck_spin", "Points for tucking tight while spinning in mid-air",
                   2.5, _tb_tuck_spin),
        RewardTerm("head_straight", "Points for keeping the flip straight in the sagittal plane",
                   1.0, _af_head_straight),
        RewardTerm("land_tall", "Points for opening the legs before touching down",
                   2.5, _bf_land_tall),
        RewardTerm("stand_pose", "Points for finishing upright in the normal standing pose",
                   2.0, _tb_stand_pose),
        RewardTerm("body_contact", "Penalty for trunk or hips touching the trampoline",
                   2.5, _tb_body_contact_pen, is_penalty=True),
        RewardTerm("gentle_head", "Penalty for head contact with the trampoline",
                   2.0, _tb_head_contact_pen, is_penalty=True),
        RewardTerm("straight_flip", "Penalty for twisting sideways out of the flip",
                   0.75, _bf_straight_pen, is_penalty=True),
        RewardTerm("still_head", "Penalty for turning the head sideways mid-flip",
                   0.5, _bf_still_head_pen, is_penalty=True),
        RewardTerm("stick_it", "Penalty for still rolling once the flip completes",
                   0.75, _bf_brake_pen, is_penalty=True),
        RewardTerm("calm_landed", "Penalty for wobbling after landing",
                   1.0, _bf_calm_landed_pen, is_penalty=True),
        RewardTerm("no_jaw_parking", "Penalty for resting the jaw on the trampoline before flipping",
                   1.0, _tb_no_jaw_parking_pen, is_penalty=True),
        RewardTerm("stay_home", "Penalty for drifting off the center of the trampoline",
                   0.6, _stay_home_pen, is_penalty=True),
        RewardTerm("no_limit_parking", "Penalty for driving joints against end stops",
                   1.0, _limit_parking_pen, is_penalty=True),
        RewardTerm("smooth_moves", "Penalty for jerky action changes",
                   0.5, _action_rate_pen, is_penalty=True),
        RewardTerm("gentle_joints", "Penalty for excessive joint velocities",
                   0.4, _joint_vel_pen, is_penalty=True),
        RewardTerm("save_energy", "Penalty for straining the motors",
                   0.4, _torque_pen, is_penalty=True),
    ),
    default_steps=3_000_000,
    success_metric="full airborne 360 backward flips on the trampoline that land standing",
    episode_s=8.0,
    scene="trampoline",
    terminate_on_fall=False,
    height_termination=False,
    state_fn=_tb_update,
    obs_fn=_tb_obs,
    reset_fn=_tb_reset,
    spawn_families=((0.0, _tb_spawn_landed), (0.0, _tb_spawn_mid_air), (0.0, _tb_spawn_bounce)),
    curriculum=(
        CurriculumStage("stand steady on trampoline", 1_000_000,
                        {"MICRODUCK_SPAWN_FAMILY_PROBS": "1.0,0.0,0.0",
                         "MICRODUCK_EPISODE_S": "6"},
                        detail="Learn to balance and absorb mat compliance while standing on the trampoline."),
        CurriculumStage("landing and bounce stability", 1_500_000,
                        {"MICRODUCK_TB_SPAWN_LO": "4.2",
                         "MICRODUCK_TB_SPAWN_HI": "5.7",
                         "MICRODUCK_SPAWN_FAMILY_PROBS": "0.35,0.45,0.20",
                         "MICRODUCK_EPISODE_S": "6"},
                        detail="Catch the end of an airborne flip and absorb trampoline landings into standing."),
        CurriculumStage("airborne tuck and spin", 1_500_000,
                        {"MICRODUCK_TB_SPAWN_LO": "1.6",
                         "MICRODUCK_TB_SPAWN_HI": "4.5",
                         "MICRODUCK_SPAWN_FAMILY_PROBS": "0.15,0.75,0.10",
                         "MICRODUCK_EPISODE_S": "6"},
                        detail="Tuck tight through inverted airborne rotation, then open and land."),
        CurriculumStage("bounce-to-flip launch", 2_000_000,
                        {"MICRODUCK_TB_SPAWN_LO": "0.25",
                         "MICRODUCK_TB_SPAWN_HI": "2.0",
                         "MICRODUCK_SPAWN_FAMILY_PROBS": "0.05,0.40,0.55",
                         "MICRODUCK_EPISODE_S": "6"},
                        detail="Compress the trampoline from drop-ins and launch into backward rotation."),
        CurriculumStage("full flip from standing", 3_000_000,
                        {"MICRODUCK_TB_SPAWN_LO": "0.25",
                         "MICRODUCK_TB_SPAWN_HI": "3.0",
                         "MICRODUCK_SPAWN_FAMILY_PROBS": "0.05,0.10,0.10",
                         "MICRODUCK_EPISODE_S": "8"},
                        detail="75% pure standing starts on the trampoline mat, stitching pump, flip, and landing."),
    ),
))

__all__ = [n for n in dir() if not n.startswith("__")]
