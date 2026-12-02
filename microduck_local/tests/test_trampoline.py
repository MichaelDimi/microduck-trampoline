"""Tests for trampoline scene integration, trampoline_backflip recipe, and shipped ONNX."""

from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import pytest

from microduck_local.behaviors import BEHAVIORS, BehaviorEnv, match_behavior
from microduck_local.behaviors.trampoline import _tb_obs, _tb_update
from microduck_local.symmetry import OBS_PERM, OBS_SIGN
from microduck_local.trampoline_scene import PLATE_C, PLATE_K, PLATE_MASS, scene_trampoline_xml


def test_trampoline_scene_compiles_with_spring_plate():
    xml_path = scene_trampoline_xml()
    assert xml_path.exists()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    spring_id = model.joint("spring").id
    assert model.jnt_stiffness[spring_id] == pytest.approx(PLATE_K)
    assert model.dof_damping[model.joint("spring").dofadr[0]] == pytest.approx(PLATE_C)
    # Duck freejoint + 14 servos must stay at qpos[0:21], before plate spring joint.
    assert model.joint("spring").qposadr[0] == 21
    plate_id = model.body("plate").id
    assert model.geom("floor").bodyid[0] == plate_id
    # Visual-only hardware on the plate must not change its mass or collision surface.
    assert model.body_mass[plate_id] == pytest.approx(PLATE_MASS)
    floor_id = model.geom("floor").id
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == plate_id and g != floor_id:
            assert model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0


def test_trampoline_behavior_registration_and_matcher():
    assert "trampoline_backflip" in BEHAVIORS
    b = BEHAVIORS["trampoline_backflip"]
    assert b.scene == "trampoline"
    assert match_behavior("trampoline backflip").id == "trampoline_backflip"


def test_trampoline_phase_slots_are_mirror_invariant():
    assert OBS_PERM[57] == 57 and OBS_SIGN[57] == 1
    assert OBS_PERM[59] == 59 and OBS_SIGN[59] == 1


def test_trampoline_rotation_latch_and_obs(monkeypatch):
    monkeypatch.delenv("MICRODUCK_TRAMP_DR", raising=False)
    env = BehaviorEnv("trampoline_backflip", obs_noise=False, domain_rand=False,
                      action_delay=False, random_yaw=False, seed=0)
    env.reset(seed=0)

    # Pre-completion: obs[59] == -1.0
    env._bf_rot = 2.0
    _tb_obs(env)
    assert env.body_cmd[2] == pytest.approx(2.0 / (2.0 * np.pi))
    assert env.body_cmd[4] == pytest.approx(-1.0)

    # Once past 5.2 rad, backward pitch drop cannot pull rot below 5.2
    env._bf_rot = 5.3
    env._gyro = np.array([0.0, 20.0, 0.0], dtype=np.float32)  # forward pitch rate
    _tb_update(env)
    assert env._bf_rot >= 5.2
    _tb_obs(env)
    assert env.body_cmd[4] == pytest.approx(1.0)


def test_trampoline_compliance_domain_randomization(monkeypatch):
    monkeypatch.setenv("MICRODUCK_TRAMP_DR", "1")
    env = BehaviorEnv("trampoline_backflip", obs_noise=False, domain_rand=False,
                      action_delay=False, random_yaw=False, seed=42)
    env.reset(seed=42)
    spring_id = env.model.joint("spring").id
    dof_id = env.model.joint("spring").dofadr[0]
    assert 300.0 <= float(env.model.jnt_stiffness[spring_id]) <= 480.0
    assert 0.8 <= float(env.model.dof_damping[dof_id]) <= 1.3


def test_shipped_trampoline_policy_onnx_contract():
    onnx_path = (
        Path(__file__).resolve().parents[1]
        / "policies" / "trampoline_backflip" / "policy.onnx"
    )
    assert onnx_path.exists()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: np.zeros((1, 61), dtype=np.float32)})[0]
    assert out.shape == (1, 14)
    assert np.isfinite(out).all()


# ------------------------------------------------------------------ the cloth
# The deformable mat Namitha built (trampoline.py), as the trainer sees it.
# Plate tests above are untouched: MICRODUCK_TRAMP_MAT defaults to "plate".

from microduck_local import contract as C  # noqa: E402
from microduck_local.behaviors.headstand import (  # noqa: E402
    _body_floor_contacts, _head_on_floor)
from microduck_local.behaviors.trampoline import _tb_reset, _tb_surface_z  # noqa: E402
from microduck_local.trampoline_scene import (  # noqa: E402
    CLOTH_DT, CLOTH_FREE_DOF, TRAMP_TENSION, cloth_surface_z,
    prepare_cloth_model, reassert_pretension)

CLOTH = {"MICRODUCK_TRAMP_MAT": "cloth", "MICRODUCK_SPAWN_FAMILY_PROBS": "1.0,0.0,0.0"}


def _cloth_env(seed=0, **ov):
    return BehaviorEnv("trampoline_backflip", obs_noise=False, domain_rand=False,
                       action_delay=False, random_yaw=False, seed=seed,
                       spawn_overrides={**CLOTH, **ov})


def test_cloth_scene_keeps_the_duck_first_and_pads_the_keyframes():
    model = mujoco.MjModel.from_xml_path(str(scene_trampoline_xml("cloth")))
    assert model.nflex == 1 and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "mat") == 0
    assert model.nq == 21 + CLOTH_FREE_DOF           # freejoint 7 + 14 servos, then the mat
    assert model.key_qpos.shape[1] == model.nq       # every keyframe padded to the mat's dofs
    assert model.joint("left_hip_yaw").qposadr[0] < 21
    assert model.geom("floor").type[0] == mujoco.mjtGeom.mjGEOM_PLANE   # the GROUND, not the mat


def test_cloth_env_runs_a_finer_physics_step_at_the_same_control_rate():
    env = _cloth_env()
    assert env.physics_dt == pytest.approx(CLOTH_DT)
    assert env.n_substeps * env.physics_dt == pytest.approx(C.CTRL_DT)
    assert env.model.opt.timestep == pytest.approx(CLOTH_DT)
    assert env.surface_flex == 0
    plate = BehaviorEnv("trampoline_backflip", obs_noise=False, domain_rand=False,
                        action_delay=False, random_yaw=False, seed=0)
    assert plate.n_substeps == C.DECIMATION and plate.surface_flex == -1


def test_cloth_is_tensioned_once_and_the_tension_survives_setConst():
    env = _cloth_env()
    m = env.model
    f = env.surface_flex
    corner = int(m.flex_vertadr[f])
    assert abs(m.flex_vert[corner, 0]) == pytest.approx(0.5 * (1 + TRAMP_TENSION))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    stretch = float(d.flexedge_length[0] / m.flexedge_length0[0])
    assert stretch == pytest.approx(1 + TRAMP_TENSION, abs=1e-6)
    assert prepare_cloth_model(m) == f                 # idempotent: no double stretch
    assert abs(m.flex_vert[corner, 0]) == pytest.approx(0.5 * (1 + TRAMP_TENSION))
    # The walk env's DR reset calls mj_setConst, which rewrites the rest lengths
    # from the stretched grid — the mat goes slack (rebound 10.8 -> 7.4 cm).
    rest = m.flexedge_length0.copy()
    mujoco.mj_setConst(m, d)
    assert not np.allclose(m.flexedge_length0, rest)
    assert reassert_pretension(m)
    assert np.array_equal(m.flexedge_length0, rest)
    assert not reassert_pretension(m)                  # nothing to do the second time
    # ...and the behavior's reset hook is where that happens for real.
    mujoco.mj_setConst(m, d)
    _tb_reset(env)
    assert np.array_equal(m.flexedge_length0, rest)


def test_cloth_contacts_reach_the_feet_and_the_head_readers():
    env = _cloth_env()
    env.reset(seed=0)
    # Upright at the STAND pose: the first steps land on both feet, and only feet.
    seen_feet = False
    for _ in range(3):
        env.step(np.zeros(14, np.float32))
        c = env.foot_contact_state
        if c["left"] and c["right"]:
            seen_feet = True
            assert _head_on_floor(env) is False
            assert _body_floor_contacts(env) == 0
            break
    assert seen_feet, "feet never registered on the cloth"
    # Flipped upside down above the mat: the head lands on it.
    env.reset(seed=1)
    rq = env._root_qpos
    env.data.qpos[rq + 3:rq + 7] = [0.0, 0.0, 1.0, 0.0]
    env.data.qpos[rq + 2] = 0.254 + 0.25
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    head = False
    for _ in range(75):
        env.step(np.zeros(14, np.float32))
        head = head or _head_on_floor(env)
    assert head, "an inverted duck never registered a head contact on the cloth"
    assert not any(w.number for w in env.data.warning)


def test_cloth_surface_height_follows_the_dent():
    env = _cloth_env()
    env.reset(seed=0)
    unloaded = _tb_surface_z(env)
    assert unloaded == pytest.approx(0.254, abs=2e-3)
    for _ in range(25):
        env.step(np.zeros(14, np.float32))
    loaded = _tb_surface_z(env)
    assert 0.20 < loaded < unloaded - 0.005            # the duck's weight dents the mat
    # Off the trampoline it reads the unloaded height, never the floor.
    assert cloth_surface_z(env.model, env.data, env.surface_flex, (5.0, 5.0)) == pytest.approx(0.254)


def test_cloth_stiffness_dr_only_softens(monkeypatch):
    env = _cloth_env(MICRODUCK_TRAMP_DR="1", seed=3)
    base = env.model.flex_stiffness.copy()
    scales = []
    for k in range(8):
        env.reset(seed=k)
        s = float(env.model.flex_stiffness[np.nonzero(base)][0] / base[np.nonzero(base)][0])
        scales.append(s)
    assert min(scales) >= 0.67 - 1e-9 and max(scales) <= 1.0 + 1e-9
    assert len(set(round(x, 6) for x in scales)) > 1           # it does draw


def test_drop_window_knobs_reach_the_bounce_spawn():
    env = _cloth_env(MICRODUCK_SPAWN_FAMILY_PROBS="0.0,0.0,1.0",
                     MICRODUCK_TB_DROP_LO="0.10", MICRODUCK_TB_DROP_HI="0.10", seed=0)
    env.reset(seed=0)
    assert env.last_spawn == "bounce"
    # The walk env's own reset jitters the root a few mm; the knob sets the rest.
    assert float(env.data.xpos[env.trunk_body_id][2]) - env.stand_z == pytest.approx(0.10, abs=0.02)
    env.spawn_overrides.update(MICRODUCK_TB_DROP_LO="0.20", MICRODUCK_TB_DROP_HI="0.20")
    env.reset(seed=0)
    assert float(env.data.xpos[env.trunk_body_id][2]) - env.stand_z == pytest.approx(0.20, abs=0.02)


def test_head_clear_pays_through_the_landing_phase_while_airborne():
    """A drop-in's beak brush comes at 291-337 deg; the gate used to close at
    286. Airborne past 5.0 rad the term must still read the head's height;
    once both feet are down it hands over to landed_hold."""
    from microduck_local.behaviors.trampoline import _tb_head_clear

    env = _cloth_env()
    env.reset(seed=0)
    env._bf_rot = 5.5                                  # 315 deg, head high up
    env.foot_contact_state = {"left": False, "right": False}
    assert _tb_head_clear(env) > 0.5
    env.foot_contact_state = {"left": True, "right": True}
    assert _tb_head_clear(env) == 0.0
    env._bf_rot = 3.0                                  # mid-flip, airborne
    env.foot_contact_state = {"left": False, "right": False}
    assert _tb_head_clear(env) > 0.5
    # The 74dd96 farm: a flip started and abandoned, standing tall with the
    # counter stuck at 1 rad. One foot down is enough to close it.
    env._bf_rot = 1.0
    env.foot_contact_state = {"left": True, "right": False}
    assert _tb_head_clear(env) == 0.0
    env._bf_rot = 0.1
    env.foot_contact_state = {"left": False, "right": False}
    assert _tb_head_clear(env) == 0.0


def test_landed_hold_pays_nothing_for_an_arch_on_beak_and_feet():
    """The cf8856 exploit: both feet down, no body contact, head on the mat,
    trunk horizontal. Feet + no-body passed; the head and the tilt must not."""
    from microduck_local.behaviors import trampoline as T

    env = _cloth_env()
    env.reset(seed=0)
    env._bf_rot = T._BF_FULL
    env.foot_contact_state = {"left": True, "right": True}
    # Upright, feet down, head clear: the honest case still pays.
    assert T._tb_landed_hold(env) > 0.0
    # Same contacts, trunk horizontal (gz ~ 0): nothing.
    rq = env._root_qpos
    env.data.qpos[rq + 3:rq + 7] = [np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0]   # 90 deg pitch
    mujoco.mj_forward(env.model, env.data)
    env._refresh_derived() if hasattr(env, "_refresh_derived") else None
    assert float(env._projected_gravity()[2]) > -0.7
    assert T._tb_landed_hold(env) == 0.0
    # Upright again but the head is on the mat: nothing.
    env.data.qpos[rq + 3:rq + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(env.model, env.data)
    env._refresh_derived() if hasattr(env, "_refresh_derived") else None
    env._step_cache.clear()
    env._step_cache["head_floor"] = True
    env._cache_active = True
    try:
        assert T._tb_landed_hold(env) == 0.0
    finally:
        env._cache_active = False
        env._step_cache.clear()


def test_stuck_landing_pays_once_at_an_upright_complete_touchdown():
    from microduck_local.behaviors import trampoline as T

    env = _cloth_env(MICRODUCK_SPAWN_FAMILY_PROBS="0.0,0.0,0.0")   # a plain standing start
    env.reset(seed=0)
    assert env._tb_td_paid is False
    env.foot_contact_state = {"left": True, "right": True}
    env._bf_rot = 2.0                                  # mid-flip: nothing, and not consumed
    assert T._tb_stuck_landing(env) == 0.0 and env._tb_td_paid is False
    env._bf_rot = T._BF_FULL                           # complete, upright, feet down: pays
    v = T._tb_stuck_landing(env)
    assert 0.8 < v <= 1.0 and env._tb_td_paid is True
    assert T._tb_stuck_landing(env) == 0.0             # once per episode
    env.reset(seed=1)                                  # the reset hook re-arms it
    assert env._tb_td_paid is False
    env.foot_contact_state = {"left": True, "right": True}
    env._bf_rot = 5.2                                  # short of 360: paid less
    short = T._tb_stuck_landing(env)
    assert 0.0 < short < 0.75
    env.reset(seed=2)                                  # head on the mat at touchdown: consumed, pays nothing
    env.foot_contact_state = {"left": True, "right": True}
    env._bf_rot = T._BF_FULL
    env._step_cache.clear(); env._step_cache["head_floor"] = True; env._cache_active = True
    try:
        assert T._tb_stuck_landing(env) == 0.0 and env._tb_td_paid is True
    finally:
        env._cache_active = False; env._step_cache.clear()


def test_a_landed_spawn_does_not_collect_the_touchdown_bonus():
    from microduck_local.behaviors import trampoline as T

    env = _cloth_env(MICRODUCK_SPAWN_FAMILY_PROBS="1.0,0.0,0.0")
    env.reset(seed=0)
    assert env.last_spawn == "landed" and env._tb_td_paid is True
    env.foot_contact_state = {"left": True, "right": True}
    assert T._tb_stuck_landing(env) == 0.0


def test_resting_on_the_beak_ends_the_episode_only_when_the_knob_is_set():
    from microduck_local.behaviors import trampoline as T

    env = _cloth_env(MICRODUCK_SPAWN_FAMILY_PROBS="0.0,0.0,0.0")
    env.reset(seed=0)
    env._step_cache.clear(); env._cache_active = True
    try:
        env._step_cache["head_floor"] = True
        assert not any(T._tb_head_rest_terminates(env) for _ in range(60))      # knob off: never
        env.spawn_overrides["MICRODUCK_TB_HEAD_REST_S"] = "0.5"
        env._tb_head_rest = 0
        fired = [T._tb_head_rest_terminates(env) for _ in range(30)]
        assert fired.index(True) == 24                                            # 25 steps = 0.5 s
        env._step_cache["head_floor"] = False
        assert T._tb_head_rest_terminates(env) is False and env._tb_head_rest == 0   # a brush resets it
    finally:
        env._cache_active = False; env._step_cache.clear()


def test_calm_landed_charges_only_with_both_feet_down():
    from microduck_local.behaviors import trampoline as T

    env = _cloth_env(MICRODUCK_SPAWN_FAMILY_PROBS="0.0,0.0,0.0")
    env.reset(seed=0)
    env._bf_rot = 5.6                                   # 320 deg, still turning
    env._gyro = np.array([0.0, -6.0, 0.0], dtype=np.float32)
    env.foot_contact_state = {"left": False, "right": False}
    assert T._tb_calm_landed_pen(env) == 0.0            # airborne: the flip's business
    env.foot_contact_state = {"left": True, "right": True}
    assert T._tb_calm_landed_pen(env) < -0.5            # landed and spinning: charged
    env._gyro = np.zeros(3, dtype=np.float32)
    assert T._tb_calm_landed_pen(env) == 0.0            # landed and still: nothing


def test_pre_flip_bounce_counter_is_mirror_invariant_and_gates_flip():
    from microduck_local.behaviors import trampoline as T

    assert OBS_PERM[55] == 55 and OBS_SIGN[55] == 1
    env = _cloth_env(MICRODUCK_SPAWN_FAMILY_PROBS="0.0,0.0,0.0")
    env.reset(seed=0)
    before = float(env.body_cmd[0])
    T._tb_obs(env)
    assert env.body_cmd[0] == pytest.approx(before)
    assert T._tb_flip_ready(env) is True

    env.spawn_overrides["MICRODUCK_TB_MIN_BOUNCES"] = "2"
    env.reset(seed=0)
    assert env._tb_bounces == 0 and T._tb_flip_ready(env) is False
    T._tb_obs(env)
    assert env.body_cmd[0] == pytest.approx(1.0)
    env._bf_rot = 0.8
    assert T._tb_flip_progress(env) == 0.0
    assert T._tb_early_flip_pen(env) < 0.0

    # Lying on the head or tilting sideways never counts as a bounce or pays.
    env._bf_rot = 0.0
    env._step_cache.clear(); env._cache_active = True
    try:
        env._step_cache["head_floor"] = True
        env._step_cache["body_floor"] = 0
        env.foot_contact_state = {"left": False, "right": False}
        T._tb_update(env)
        env._tb_air_peak = 0.08
        env._tb_trunk_peak = T._tb_stand_clearance(env) + 0.05
        env.foot_contact_state = {"left": True, "right": True}
        T._tb_update(env)
        assert env._tb_bounces == 0
        assert T._tb_bounce_count(env) == 0.0

        # Two clean upright airborne -> both-feet-down cycles count down obs[55] to 0.0.
        env._step_cache["head_floor"] = False
        for expected_b, expected_cmd in ((1, 0.5), (2, 0.0)):
            env.foot_contact_state = {"left": False, "right": False}
            env._tb_was_air = True
            env._tb_bounce_clean = True
            env._tb_air_peak = 0.08
            env._tb_trunk_peak = T._tb_stand_clearance(env) + 0.05
            env.foot_contact_state = {"left": True, "right": True}
            T._tb_update(env)
            assert env._tb_bounces == expected_b
            T._tb_obs(env)
            assert env.body_cmd[0] == pytest.approx(expected_cmd)
    finally:
        env._cache_active = False; env._step_cache.clear()
    assert T._tb_flip_ready(env) is True
    env._bf_rot = 1.0
    assert T._tb_flip_progress(env) > 0.0
    assert T._tb_early_flip_pen(env) == 0.0
