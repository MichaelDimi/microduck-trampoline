"""Trampoline training & evaluation scene for MicroDuck.

Two mats, one scene layout. ``mat="plate"`` is the spring-plate model in
``trampoline.py`` (fitted to the 4% pretensioned cloth mat on MuJoCo 3.10.0),
the surface Saumya's ``trampoline_backflip`` chain trained on. ``mat="cloth"``
is Namitha's deformable ``<flexcomp>`` mat itself, the surface the project is
scored on. Both mount ``robot_groundcontact.xml`` via symlinks in
``microduck_local/.cache/scene`` without modifying the pinned upstream
``microduck_rl`` checkout.

The cloth costs three things the plate does not, all handled here or in
``behaviors/trampoline.py``:

  - A finer physics step. Measured 2026-11-29 (duck-mass ball, 15 cm drop):
    the mesh is unstable above 0.5 ms under Euler, implicit AND implicitfast,
    with or without pretension, at 7x7 / 9x9 / 11x11, and Rayleigh damping
    makes it worse. ``CLOTH_DT`` = 0.5 ms, 40 substeps per 20 ms control step.
  - Pretension is a POST-COMPILE edit (rest lengths are fixed when the model
    compiles), and ``mj_setConst`` — which the walk env's domain randomization
    calls every reset — recomputes them from the stretched positions and
    silently slackens the mat (rebound 10.8 -> 7.4 cm). ``prepare_cloth_model``
    applies the tension once; ``reassert_pretension`` puts the rest lengths
    back, and the behavior's reset hook calls it.
  - Contacts with a flex carry geom id -1 on the mat's side, so the env's
    ``geom == floor`` scans never see them. ``MicroduckWalkEnv.surface_flex``
    + ``_surface_partners`` is the scan that does.

Key invariants:
  - ``robot_groundcontact.xml`` is included BEFORE the trampoline ``plate`` body
    so the duck's freejoint stays at ``qpos[0:7]`` / ``qvel[0:6]`` and the 14
    servo joints stay at ``qpos[7:21]``.
  - The trampoline plate geom is named ``"floor"`` so ``MicroduckWalkEnv``'s
    ``foot_contacts``, ``_head_on_floor``, ``_body_floor_contacts``, and
    ``render_rollout`` automatically treat the trampoline surface as the
    contact plane. The flat plane underneath is named ``"ground"``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import mujoco
import numpy as np

from . import contract as C

# Exact spring-plate parameters from trampoline.py (fitted to 4% cloth mat).
TRAMP_SIZE = 1.00
TRAMP_HEIGHT = 0.25
TRAMP_TENSION = 0.04
PLATE_MASS = 0.05
PLATE_K = 450.0
PLATE_C = 1.0
PLATE_HALF_THICK = 0.004
# STAND trunk height on the trampoline: plate top (0.254 m) + duck stand clearance (~0.117 m).
TRAMP_STAND_Z_OFFSET = 0.2515

# The cloth mat (trampoline.py's defaults; the plate above was fitted to it).
CLOTH_N = 11               # vertices per side (10 cm spacing on a 1 m mat)
CLOTH_MASS = 0.20          # kg, whole mat
CLOTH_YOUNG = 6e6          # Pa — rebound 10.8 cm vs the plate's 10.7 at a 15 cm drop
CLOTH_THICK = 2e-3         # m
CLOTH_EDGE_DAMPING = 0.1   # measured inert: 0.02..0.4 moves the rebound 0.04 cm
# Contact thickness and margin. trampoline.py's mat has radius 4 mm and no
# margin, which a duck-mass BALL never notices and the duck's 7 mm foot sole
# goes straight through: dropped 18 cm, its feet ended 26 cm below the mat
# with the trunk resting on top, and the plate policy's landings did the
# same from a stand. Swept with the duck itself (2026-11-29, min foot z over
# 3 s / max flip): margin 1 cm alone stops the tunnelling but lands badly
# (0/6 holds); at margin 1 cm the plate policy's standing flips on the cloth
# hold 4/6 at radius 1.2 cm and 6/6 at 2 and 3 cm, and 2 cm has the least
# body contact while standing (0.20 s/episode vs 0.69 at 3 cm — a thicker
# slab touches the crouching shins). The grid is lowered by the radius so
# the TOP stays at 0.254 m; rebound is a property of the elasticity, not of
# the contact thickness.
CLOTH_RADIUS = 0.02        # the mat's contact half-thickness (flex radius)
CLOTH_MARGIN = 0.01        # flex contact margin (detect before touching)
CLOTH_TOP = TRAMP_HEIGHT + 0.004   # the mat's top surface, whatever the radius (0.254)
CLOTH_DT = 0.0005          # the largest stable physics step (see the module doc)
CLOTH_FREE_DOF = 3 * (CLOTH_N - 2) ** 2   # slide-joint dofs the mat adds (243)
MAT_KINDS = ("plate", "cloth")


def mat_kind(overrides: dict | None = None) -> str:
    """Which mat a trampoline env builds: a per-instance stage knob first
    (the lab hosts many preview envs in one process), then the process
    environment, then the plate — so every run Saumya's chain produced still
    rebuilds the surface it trained on."""
    v = ((overrides or {}).get("MICRODUCK_TRAMP_MAT")
         or os.environ.get("MICRODUCK_TRAMP_MAT") or "plate").strip().lower()
    if v not in MAT_KINDS:
        raise ValueError(f"MICRODUCK_TRAMP_MAT must be one of {MAT_KINDS}, got {v!r}")
    return v


def _coil_spring_xml(
    prefix: str,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    radius: float,
    wire_r: float,
    turns: float,
    rgba: str,
    n_seg: int = 48,
    indent: str = "        ",
    extra_attrs: str = "",
) -> str:
    """Visual-only helical coil spring built from capsule segments."""
    thetas = np.linspace(0.0, 2.0 * np.pi * turns, n_seg + 1)
    zs = np.linspace(z0, z1, n_seg + 1)
    xs = cx + radius * np.cos(thetas)
    ys = cy + radius * np.sin(thetas)
    attrs = f" {extra_attrs}" if extra_attrs else ""
    segs = [
        f'{indent}<geom name="{prefix}_{k}" type="capsule" size="{wire_r:.4f}" '
        f'fromto="{xs[k]:.5f} {ys[k]:.5f} {zs[k]:.5f} '
        f'{xs[k + 1]:.5f} {ys[k + 1]:.5f} {zs[k + 1]:.5f}"'
        f'{attrs} contype="0" conaffinity="0" rgba="{rgba}" />'
        for k in range(n_seg)
    ]
    return "\n".join(segs)


def _trampoline_worldbody_xml() -> str:
    """Rigid mechanical spring plate over a steel base, coil springs, and guide struts.

    Keeps the exact ``plate`` body, ``spring`` slide joint, and ``floor``
    contact box geometry/mass/inertia so physics and trained policies are
    bit-for-bit unchanged while visually reading as a spring plate rather than
    a fabric trampoline. The coils hang from ``plate`` (``mass="0"``) and
    telescope around lower static pedestals capped below maximum bounce travel
    so hardware never pokes through the top surface on heavy landings.
    """
    h = TRAMP_HEIGHT
    half = TRAMP_SIZE / 2.0
    s = 1.0 + TRAMP_TENSION
    w = half * s - 0.015
    springref = PLATE_MASS * 9.81 / PLATE_K

    base_z = 0.008
    base_top = 2.0 * base_z
    strut_top = 0.118          # clears >13 cm plate depression without poking through
    spring_xy = 0.38
    corners = [(-spring_xy, -spring_xy), (spring_xy, -spring_xy),
               (spring_xy, spring_xy), (-spring_xy, spring_xy)]

    feet = "\n".join(
        f'        <geom name="plate_foot{k}" type="box" size="0.045 0.045 0.004" '
        f'pos="{sx * (w - 0.045):.5f} {sy * (w - 0.045):.5f} 0.004" '
        f'contype="0" conaffinity="0" rgba=".10 .11 .13 1" />'
        for k, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    )
    base_seats = "\n".join(
        f'        <geom name="base_seat{k}" type="cylinder" size="0.054 0.005" '
        f'pos="{x:.5f} {y:.5f} {base_top + 0.003:.5f}" '
        f'contype="0" conaffinity="0" rgba=".34 .37 .42 1" />'
        for k, (x, y) in enumerate(corners)
    )
    guide_struts = "\n".join(
        f'        <geom name="guide_strut{k}" type="cylinder" size="0.026" '
        f'fromto="{x:.5f} {y:.5f} {base_top:.5f} {x:.5f} {y:.5f} {strut_top:.5f}" '
        f'contype="0" conaffinity="0" rgba=".32 .35 .40 1" />'
        for k, (x, y) in enumerate(corners)
    )
    center_seat = (
        f'        <geom name="center_seat" type="cylinder" size="0.100 0.005" '
        f'pos="0 0 {base_top + 0.003:.5f}" '
        f'contype="0" conaffinity="0" rgba=".34 .37 .42 1" />'
    )
    center_damper = (
        f'        <geom name="center_damper" type="cylinder" size="0.056" '
        f'fromto="0 0 {base_top:.5f} 0 0 {strut_top:.5f}" '
        f'contype="0" conaffinity="0" rgba=".26 .28 .33 1" />'
    )

    # Child visual geoms on `plate` carry mass="0" and contype/conaffinity="0"
    # so `plate`'s mass, CoM, inertia, and top contact surface stay identical.
    corner_coils = "\n".join(
        _coil_spring_xml(
            f"coil{k}", x, y, -0.132, -0.014,
            radius=0.042, wire_r=0.0065, turns=4.5, rgba=".72 .75 .80 1", n_seg=64,
            indent="            ", extra_attrs='mass="0"',
        )
        for k, (x, y) in enumerate(corners)
    )
    center_coil = _coil_spring_xml(
        "coil_center", 0.0, 0.0, -0.132, -0.014,
        radius=0.085, wire_r=0.0095, turns=4.5, rgba=".82 .50 .18 1", n_seg=72,
        indent="            ", extra_attrs='mass="0"',
    )
    spring_caps = "\n".join(
        f'            <geom name="spring_cap{k}" type="cylinder" size="0.054 0.007" '
        f'pos="{x:.5f} {y:.5f} -0.013" '
        f'mass="0" contype="0" conaffinity="0" rgba=".32 .35 .40 1" />'
        for k, (x, y) in enumerate(corners)
    )
    return (
        '    <worldbody>\n'
        '        <light pos="0 0 3.5" dir="0 0 -1" directional="true" />\n'
        '        <geom name="ground" size="0 0 0.05" pos="0 0 0" type="plane" '
        'material="groundplane" contype="1" conaffinity="1" />\n'
        f'        <geom name="base_plate" type="box" size="{w:.6f} {w:.6f} {base_z:.5f}" '
        f'pos="0 0 {base_z:.5f}" contype="0" conaffinity="0" rgba=".24 .27 .32 1" />\n'
        f'{feet}\n'
        f'{base_seats}\n'
        f'{center_seat}\n'
        f'{guide_struts}\n'
        f'{center_damper}\n'
        f'        <body name="plate" pos="0 0 {h:.6f}">\n'
        f'            <joint name="spring" type="slide" axis="0 0 1" '
        f'stiffness="{PLATE_K}" damping="{PLATE_C}" springref="{springref:.8f}" />\n'
        f'            <geom name="floor" type="box" size="{w:.6f} {w:.6f} {PLATE_HALF_THICK}" '
        f'mass="{PLATE_MASS}" solref="0.005 1" rgba=".66 .69 .74 1" />\n'
        f'            <geom name="plate_frame" type="box" size="{w - 0.008:.6f} {w - 0.008:.6f} 0.005" '
        f'pos="0 0 -0.009" mass="0" contype="0" conaffinity="0" rgba=".30 .33 .38 1" />\n'
        f'            <geom name="center_cap" type="cylinder" size="0.100 0.007" '
        f'pos="0 0 -0.013" mass="0" contype="0" conaffinity="0" rgba=".32 .35 .40 1" />\n'
        f'{corner_coils}\n'
        f'{center_coil}\n'
        f'{spring_caps}\n'
        '        </body>\n'
        '    </worldbody>'
    )


def _cloth_worldbody_xml() -> str:
    """Namitha's ``<flexcomp>`` mat on the plate scene's frame.

    The frame (legs, rails) is emitted at the PRETENSIONED size, like the
    plate's, so the mat edge lands on the rails once ``prepare_cloth_model``
    stretches it. The ground plane is the ``floor`` geom here — the duck's
    floor contacts then mean "it fell off the trampoline" — and the mat is
    found by name (``mat``) and reported through ``surface_flex``.
    """
    h = TRAMP_HEIGHT
    half = TRAMP_SIZE / 2.0
    s = 1.0 + TRAMP_TENSION
    n = CLOTH_N
    step = TRAMP_SIZE / (n - 1)
    c = [(-half * s, -half * s), (half * s, -half * s),
         (half * s, half * s), (-half * s, half * s)]
    legs = "\n".join(
        f'        <geom name="leg{k}" type="cylinder" size="0.015" '
        f'fromto="{x * 1.08:.6f} {y * 1.08:.6f} 0 {x:.6f} {y:.6f} {h:.6f}" '
        f'rgba=".6 .6 .65 1" />'
        for k, (x, y) in enumerate(c)
    )
    rails = "\n".join(
        f'        <geom name="rail{k}" type="capsule" size="0.012" '
        f'fromto="{c[k][0]:.6f} {c[k][1]:.6f} {h:.6f} '
        f'{c[(k + 1) % 4][0]:.6f} {c[(k + 1) % 4][1]:.6f} {h:.6f}" '
        f'rgba=".1 .3 .8 1" />'
        for k in range(4)
    )
    # Pin the whole outer ring of vertices to the frame.
    edge = [i * n + j for i in range(n) for j in range(n)
            if i in (0, n - 1) or j in (0, n - 1)]
    return (
        '    <worldbody>\n'
        '        <light pos="0 0 3.5" dir="0 0 -1" directional="true" />\n'
        '        <geom name="floor" size="0 0 0.05" pos="0 0 0" type="plane" '
        'material="groundplane" contype="1" conaffinity="1" />\n'
        f'{legs}\n'
        f'{rails}\n'
        f'        <flexcomp name="mat" type="grid" dim="2" count="{n} {n} 1" '
        f'spacing="{step:.6f} {step:.6f} {step:.6f}" pos="0 0 {CLOTH_TOP - CLOTH_RADIUS:.6f}" '
        f'radius="{CLOTH_RADIUS}" mass="{CLOTH_MASS}" rgba=".12 .12 .14 1">\n'
        f'            <contact condim="3" solref="0.005 1" solimp=".95 .99 .0005" '
        f'margin="{CLOTH_MARGIN}" selfcollide="none" />\n'
        f'            <edge equality="false" damping="{CLOTH_EDGE_DAMPING}" />\n'
        f'            <elasticity young="{CLOTH_YOUNG}" poisson="0" '
        f'thickness="{CLOTH_THICK}" elastic2d="stretch" />\n'
        f'            <pin id="{" ".join(map(str, edge))}" />\n'
        '        </flexcomp>\n'
        '    </worldbody>'
    )


def _patch_keyframes(xml: str, extra_dof: int) -> str:
    """Lift every keyframe onto the mat and pad its qpos for the mat's own
    joints: one slide joint for the plate, 3 per free vertex for the cloth
    (all at 0 = the rest grid, which pretension then stretches in place)."""
    pad = " ".join(["0.0"] * extra_dof)

    def _repl(match: re.Match[str]) -> str:
        vals = match.group(1).split()
        vals[2] = f"{float(vals[2]) + TRAMP_STAND_Z_OFFSET:.6f}"
        return f'qpos="{" ".join(vals)} {pad}"'

    return re.sub(r'qpos="([^"]+)"', _repl, xml)


def scene_trampoline_xml(mat: str | None = None) -> Path:
    """Return path to the cached ``scene_trampoline[_cloth].xml`` (created atomically)."""
    mat = mat or mat_kind()
    # Ensure symlinks to robot_groundcontact.xml and assets exist in .cache/scene.
    C.scene_walk_ball_xml()
    out = Path(__file__).resolve().parents[2] / ".cache" / "scene"
    src_xml = C.SCENE_ALL_XML.read_text()
    # Replace <worldbody>...</worldbody> with the trampoline worldbody and update keyframes.
    wb_start = src_xml.index("<worldbody>")
    wb_end = src_xml.index("</worldbody>") + len("</worldbody>")
    if mat == "cloth":
        body, extra = _cloth_worldbody_xml(), CLOTH_FREE_DOF
    else:
        body, extra = _trampoline_worldbody_xml(), 1
    xml = src_xml[:wb_start] + body + src_xml[wb_end:]
    xml = _patch_keyframes(xml, extra)

    p = out / ("scene_trampoline_cloth.xml" if mat == "cloth" else "scene_trampoline.xml")
    if not p.exists() or p.read_text() != xml:
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_text(xml)
        os.replace(tmp, p)
    return p


# ------------------------------------------------------------- cloth runtime
# id(model) -> (the model, its rest lengths once tensioned). The model ref keeps
# the id from being recycled; the cost is that a PRIVATE compile (tests) is kept
# alive — shared models are cached for the process anyway.
_CLOTH: dict[int, tuple[mujoco.MjModel, np.ndarray, np.ndarray]] = {}


def prepare_cloth_model(model: mujoco.MjModel) -> int:
    """Stretch the mat outward by ``TRAMP_TENSION`` AFTER compiling and return
    the mat's flex id, or -1 when this model has no cloth (the plate scene).

    The elastic rest lengths were fixed at compile time, so moving every
    vertex out by (1 + strain) leaves each edge stretched: the mat is taut.
    Idempotent per model — a shared model is prepared once however many envs
    adopt it. Ported from ``trampoline.py``'s ``pretension`` (the frame is
    already emitted at the stretched size here).
    """
    f = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "mat")
    if f < 0:
        return -1
    if id(model) in _CLOTH:
        return f
    s = 1.0 + TRAMP_TENSION
    start, num = int(model.flex_vertadr[f]), int(model.flex_vertnum[f])
    for v in range(start, start + num):
        b = int(model.flex_vertbodyid[v])
        if b == 0:                       # pinned vertex, stored in world frame
            model.flex_vert[v, :2] *= s
        else:                            # free vertex, has its own body
            model.body_pos[b, :2] *= s
    _CLOTH[id(model)] = (model, model.flexedge_length0.copy(), model.flex_stiffness.copy())
    return f


def reassert_pretension(model: mujoco.MjModel) -> bool:
    """Put the tensioned rest lengths back after anything ran ``mj_setConst``
    (the walk env's DR reset, the BAM actuator), which recomputes them from
    the stretched positions and slackens the mat. Returns True if it had to."""
    entry = _CLOTH.get(id(model))
    if entry is None:
        return False
    _, rest, _ = entry
    if np.array_equal(model.flexedge_length0, rest):
        return False
    model.flexedge_length0[:] = rest
    return True


def cloth_surface_z(model: mujoco.MjModel, data: mujoco.MjData, flex: int,
                    xy, radius: float = 0.12) -> float:
    """Top of the mat under a point: the LOWEST vertex within ``radius`` of
    ``xy`` (the bottom of the dent the duck is standing in), plus the vertex
    radius. Falls back to the unloaded mat height when no vertex is in range
    (the duck has left the trampoline)."""
    start, num = int(model.flex_vertadr[flex]), int(model.flex_vertnum[flex])
    xyz = data.flexvert_xpos[start:start + num]
    d2 = (xyz[:, 0] - float(xy[0])) ** 2 + (xyz[:, 1] - float(xy[1])) ** 2
    near = xyz[d2 <= radius * radius, 2]
    if near.size == 0:
        return CLOTH_TOP
    return float(near.min()) + CLOTH_RADIUS


def cloth_pristine_stiffness(model: mujoco.MjModel) -> np.ndarray | None:
    """The compile-time stretch stiffness, for per-episode DR to scale FROM —
    read off the live array it would compound (a shared model carries the
    last env's draw). None when the model is not a prepared cloth."""
    entry = _CLOTH.get(id(model))
    return None if entry is None else entry[2]
