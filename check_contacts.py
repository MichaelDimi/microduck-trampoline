"""Drop the duck in several poses and list which duck parts touch the trampoline.

  python check_contacts.py            # cloth mat
  python check_contacts.py --plate    # spring plate
Run it from the folder that holds trampoline.py and microduck_rl.
"""
import argparse

import mujoco
import numpy as np

import trampoline as t

ROBOT = "microduck_rl/src/mjlab_microduck/robot/microduck/robot_groundcontact.xml"
# rotation as (angle in degrees, axis)
POSES = {"upright": (0, (0, 1, 0)), "face down": (90, (0, 1, 0)),
         "on back": (-90, (0, 1, 0)), "on side": (90, (1, 0, 0)),
         "upside down": (180, (0, 1, 0))}


def run(plate, angle, axis):
    m = t.make(robot=ROBOT, plate=plate)
    d = mujoco.MjData(m)
    t.stand_duck(m, d)
    root = next(j for j in range(m.njnt) if m.jnt_type[j] == 0
                and m.joint(j).name.startswith("duck_"))
    a = m.jnt_qposadr[root]
    if angle:
        mujoco.mju_axisAngle2Quat(d.qpos[a+3:a+7], np.array(axis, float), np.radians(angle))
        d.qpos[a+2] = t.HEIGHT + 0.25      # start above the surface
    board = m.geom("board").id if plate else -1
    touched, lowest = set(), 9.0
    for _ in range(int(1.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        lowest = min(lowest, d.qpos[a+2])
        for c in d.contact:
            g = [int(x) for x in c.geom]
            on_surface = board in g if plate else -1 in g   # -1 = the cloth
            if not on_surface:
                continue
            for i in g:
                if i >= 0 and i != board:
                    body = m.body(m.geom_bodyid[i]).name
                    if body.startswith("duck_"):
                        touched.add(m.geom(i).name or body)
    bad = any(w.number for w in d.warning)
    return sorted(n.replace("duck_", "") for n in touched), lowest, bad


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plate", action="store_true")
    plate = p.parse_args().plate
    for name, (angle, axis) in POSES.items():
        touched, lowest, bad = run(plate, angle, axis)
        fell = lowest < t.HEIGHT - 0.15
        print(f"\n{name}: lowest trunk height {lowest:.3f} m"
              + ("  FELL THROUGH?" if fell else "") + ("  UNSTABLE" if bad else ""))
        print("  touched:", ", ".join(touched) or "NOTHING")
