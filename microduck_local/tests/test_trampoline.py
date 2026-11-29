"""Tests for trampoline scene integration, trampoline_backflip recipe, and shipped ONNX."""

from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import pytest

from microduck_local.behaviors import BEHAVIORS, BehaviorEnv, match_behavior
from microduck_local.behaviors.trampoline import _tb_obs, _tb_update
from microduck_local.symmetry import OBS_PERM, OBS_SIGN
from microduck_local.trampoline_scene import PLATE_C, PLATE_K, scene_trampoline_xml


def test_trampoline_scene_compiles_with_spring_plate():
    xml_path = scene_trampoline_xml()
    assert xml_path.exists()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    spring_id = model.joint("spring").id
    assert model.jnt_stiffness[spring_id] == pytest.approx(PLATE_K)
    assert model.dof_damping[model.joint("spring").dofadr[0]] == pytest.approx(PLATE_C)
    # Duck freejoint + 14 servos must stay at qpos[0:21], before plate spring joint.
    assert model.joint("spring").qposadr[0] == 21
    assert model.geom("floor").bodyid[0] == model.body("plate").id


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
