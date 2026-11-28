"""MicroDuck-sized trampoline on four legs, with adjustable pretension.

Adapted from MuJoCo's model/flex/trampoline.xml (Apache-2.0, DeepMind).

  python trampoline.py                       # open viewer, ball drop
  python trampoline.py --tension 0.04        # tighter mat
  python trampoline.py --test                # headless numbers, no window
  python trampoline.py --plate               # spring plate instead of cloth mat
  python trampoline.py --robot PATH/TO/robot_groundcontact.xml
"""
import argparse
import time

import mujoco
import numpy as np

SIZE = 1.00      # mat side length (m)
N = 11            # vertices per side (7.5 cm spacing)
HEIGHT = 0.25    # mat height above floor (m)
MASS = 0.20      # mat mass (kg)
YOUNG = 6e6      # material stiffness (Pa)
THICK = 2e-3     # material thickness (m)
DAMPING = 0.1    # edge damping: lower = bouncier
TENSION = 0.04   # pretension strain: 0 = slack, 0.04 = stretched 4%
DUCK_MASS = 0.737

# spring plate, fitted to the 4% mat on MuJoCo 3.10.0 (--tension has no effect on it)
PLATE_MASS = 0.05   # kg
PLATE_K = 450.0       # spring stiffness (N/m)
PLATE_C = 1.0       # spring damping (N s/m)
PLATE_DT = 0.002    # s


def build_xml(young, damping, load, plate=False):
    h, half = HEIGHT, SIZE / 2
    step = SIZE / (N - 1)
    # pin the whole outer ring of vertices to the frame
    edge = [i * N + j for i in range(N) for j in range(N)
            if i in (0, N - 1) or j in (0, N - 1)]
    c = [(-half, -half), (half, -half), (half, half), (-half, half)]
    legs = "".join(
        f'<geom name="leg{k}" type="cylinder" size="0.015" '
        f'fromto="{x*1.08} {y*1.08} 0 {x} {y} {h}" rgba=".6 .6 .65 1"/>'
        for k, (x, y) in enumerate(c))
    rails = "".join(
        f'<geom name="rail{k}" type="capsule" size="0.012" '
        f'fromto="{c[k][0]} {c[k][1]} {h} {c[(k+1)%4][0]} {c[(k+1)%4][1]} {h}" '
        f'rgba=".1 .3 .8 1"/>'
        for k in range(4))
    ball = (f'<body name="load" pos="0 0 {h+0.20}"><freejoint/>'
            f'<geom type="sphere" size="0.05" mass="{DUCK_MASS}" '
            f'rgba=".9 .7 .1 1"/></body>') if load else ""
    xml = f"""
<mujoco model="duck_trampoline">
  <option timestep="0.00025" solver="Newton" tolerance="1e-8" integrator="Euler"/>
  <size memory="20M"/>
  <statistic center="0 0 0.25" extent="0.8"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <worldbody>
    <light directional="true" pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 .1" rgba=".25 .3 .35 1"/>
    {legs}
    {rails}
    <flexcomp name="mat" type="grid" dim="2" count="{N} {N} 1"
              spacing="{step} {step} {step}" pos="0 0 {h}" radius="0.004"
              mass="{MASS}" rgba=".12 .12 .14 1">
      <contact condim="3" solref="0.005 1" solimp=".95 .99 .0005" selfcollide="none"/>
      <edge equality="false" damping="{damping}"/>
      <elasticity young="{young}" poisson="0" thickness="{THICK}" elastic2d="stretch"/>
      <pin id="{' '.join(map(str, edge))}"/>
    </flexcomp>
    {ball}
  </worldbody>
</mujoco>"""
    if not plate:
        return xml
    # swap the cloth for a rigid plate on a vertical spring; same top height
    w = half * (1 + TENSION) - 0.015
    # springref pre-loads the spring so the empty plate rests level
    board = (f'<body name="plate" pos="0 0 {h}">'
             f'<joint name="spring" type="slide" axis="0 0 1" stiffness="{PLATE_K}" '
             f'damping="{PLATE_C}" springref="{PLATE_MASS * 9.81 / PLATE_K}"/>'
             f'<geom name="board" type="box" size="{w} {w} 0.004" mass="{PLATE_MASS}" '
             f'solref="0.005 1" rgba=".12 .12 .14 1"/></body>')
    start, end = xml.index("<flexcomp"), xml.index("</flexcomp>") + len("</flexcomp>")
    xml = xml[:start] + board + xml[end:]
    return xml.replace('timestep="0.00025"', f'timestep="{PLATE_DT}"')


def pretension(model, strain, mat=True):
    """Stretch the mat outward AFTER compiling.

    The elastic rest lengths were fixed at compile time, so moving every vertex
    out by (1 + strain) leaves each edge stretched, i.e. the mat is taut.
    """
    s = 1.0 + strain
    if mat:
        f = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "mat")
        start, num = model.flex_vertadr[f], model.flex_vertnum[f]
        for v in range(start, start + num):
            b = model.flex_vertbodyid[v]
            if b == 0:                       # pinned vertex, stored in world frame
                model.flex_vert[v, :2] *= s
            else:                            # free vertex, has its own body
                model.body_pos[b, :2] *= s
    # grow the frame with the mat so the edge stays on the rails
    for name in [f"{p}{k}" for p in ("leg", "rail") for k in range(4)]:
        g = model.geom(name).id
        model.geom_pos[g, :2] *= s
        if name.startswith("rail"):
            model.geom_size[g, 1] *= s
    # Do NOT call mj_setConst here: it would reset the rest lengths and undo tension.


def make(tension=TENSION, young=YOUNG, damping=DAMPING, load=True, robot=None, plate=False):
    xml = build_xml(young, damping, load and robot is None, plate)
    if robot is None:
        model = mujoco.MjModel.from_xml_string(xml)
    else:
        spec = mujoco.MjSpec.from_string(xml)
        duck = mujoco.MjSpec.from_file(robot)
        frame = spec.worldbody.add_frame(pos=[0, 0, HEIGHT + 0.01])
        spec.attach(duck, prefix="duck_", frame=frame)
        model = spec.compile()
    # the plate keeps the same frame size as the default mat
    pretension(model, TENSION if plate else tension, mat=not plate)
    return model


# standing pose from microduck_rl's HOME_FRAME (radians)
HOME = {"left_hip_roll": -0.0873, "right_hip_roll": 0.0873,
        "left_hip_pitch": -0.4579, "right_hip_pitch": 0.4579,
        "left_knee": -0.0049, "right_knee": 0.0049,
        "left_ankle": 0.4530, "right_ankle": -0.4530,
        "neck_pitch": 0.3491, "head_pitch": 0.3491}


def stand_duck(model, data):
    """Home pose, feet 2 mm above the mat, motors holding that pose."""
    for name, q in HOME.items():
        data.qpos[model.joint("duck_" + name).qposadr[0]] = q
    mujoco.mj_forward(model, data)
    lowest = 9.0
    for side in ("left", "right"):
        g = model.geom(f"duck_{side}_foot_collision").id
        mid = model.geom_dataid[g]
        a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        world = (data.geom_xmat[g].reshape(3, 3) @ model.mesh_vert[a:a+n].T).T
        lowest = min(lowest, (world[:, 2] + data.geom_xpos[g, 2]).min())
    root = next(j for j in range(model.njnt) if model.jnt_type[j] == 0
                and model.joint(j).name.startswith("duck_"))
    data.qpos[model.jnt_qposadr[root] + 2] += HEIGHT + 0.006 - lowest
    for a in range(model.nu):
        data.ctrl[a] = data.qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]]
    mujoco.mj_forward(model, data)


def drop_test(tension, drop=0.15, **kw):
    """Drop a duck-mass ball from `drop` m above the mat; report the first bounce."""
    m = make(tension=tension, **kw)
    d = mujoco.MjData(m)
    bid = m.body("load").id
    qadr = m.jnt_qposadr[m.body_jntadr[bid]]
    start = HEIGHT + 0.004 + 0.05 + drop       # ball just touches at HEIGHT+0.054
    d.qpos[qadr + 2] = start
    touch = start - drop
    low, apex, t_in, t_out = 9.0, 0.0, None, None
    for _ in range(int(1.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if any(w.number for w in d.warning):
            raise RuntimeError("simulation unstable")
        z = d.qpos[qadr + 2]
        if t_in is None and z <= touch:
            t_in = d.time
        if t_in is not None and t_out is None:
            low = min(low, z)
            if z > touch and d.time > t_in + 0.02:
                t_out = d.time
        elif t_out is not None:
            apex = max(apex, z - touch)
    return dict(dip_cm=(touch - low) * 100,
                contact_s=(t_out - t_in) if t_out else float("nan"),
                rebound_cm=apex * 100,
                returned_pct=apex / drop * 100)


def view(model):
    import mujoco.viewer
    data = mujoco.MjData(model)
    if model.nu:
        stand_duck(model, data)
    with mujoco.viewer.launch_passive(model, data) as v:
        while v.is_running():
            t0 = time.time()
            steps = max(1, round(0.016 / model.opt.timestep))
            for _ in range(steps):
                mujoco.mj_step(model, data)
            v.sync()
            time.sleep(max(0, steps * model.opt.timestep - (time.time() - t0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tension", type=float, default=TENSION)
    p.add_argument("--young", type=float, default=YOUNG)
    p.add_argument("--damping", type=float, default=DAMPING)
    p.add_argument("--plate", action="store_true", help="spring plate")
    p.add_argument("--robot", help="path to a MicroDuck MJCF file")
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.test:
        print("MuJoCo", mujoco.__version__)
        for t in ([TENSION] if a.plate else (0.0, 0.02, 0.04, 0.06)):
            r = drop_test(t, young=a.young, damping=a.damping, plate=a.plate)
            label = "spring plate" if a.plate else f"tension {t:.2f}"
            print(f"{label}: " + "  ".join(f"{k}={v:.3f}" for k, v in r.items()))
    else:
        view(make(a.tension, a.young, a.damping, robot=a.robot, plate=a.plate))
