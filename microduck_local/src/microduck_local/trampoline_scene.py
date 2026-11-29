"""Trampoline training & evaluation scene for MicroDuck.

Matches the spring-plate model in ``trampoline.py`` (fitted to the 4%
pretensioned cloth mat on MuJoCo 3.10.0) and mounts ``robot_groundcontact.xml``
via symlinks in ``microduck_local/.cache/scene`` without modifying the pinned
upstream ``microduck_rl`` checkout.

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


def _trampoline_worldbody_xml() -> str:
    h = TRAMP_HEIGHT
    half = TRAMP_SIZE / 2.0
    s = 1.0 + TRAMP_TENSION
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
    w = half * s - 0.015
    springref = PLATE_MASS * 9.81 / PLATE_K
    return (
        '    <worldbody>\n'
        '        <light pos="0 0 3.5" dir="0 0 -1" directional="true" />\n'
        '        <geom name="ground" size="0 0 0.05" pos="0 0 0" type="plane" '
        'material="groundplane" contype="1" conaffinity="1" />\n'
        f'{legs}\n'
        f'{rails}\n'
        f'        <body name="plate" pos="0 0 {h:.6f}">\n'
        f'            <joint name="spring" type="slide" axis="0 0 1" '
        f'stiffness="{PLATE_K}" damping="{PLATE_C}" springref="{springref:.8f}" />\n'
        f'            <geom name="floor" type="box" size="{w:.6f} {w:.6f} {PLATE_HALF_THICK}" '
        f'mass="{PLATE_MASS}" solref="0.005 1" rgba=".12 .12 .14 1" />\n'
        '        </body>\n'
        '    </worldbody>'
    )


def _patch_keyframes(xml: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        vals = match.group(1).split()
        vals[2] = f"{float(vals[2]) + TRAMP_STAND_Z_OFFSET:.6f}"
        vals.append("0.0")  # trampoline plate spring joint
        return f'qpos="{" ".join(vals)}"'

    return re.sub(r'qpos="([^"]+)"', _repl, xml)


def scene_trampoline_xml() -> Path:
    """Return path to cached ``scene_trampoline.xml`` (created atomically)."""
    # Ensure symlinks to robot_groundcontact.xml and assets exist in .cache/scene.
    C.scene_walk_ball_xml()
    out = Path(__file__).resolve().parents[2] / ".cache" / "scene"
    src_xml = C.SCENE_ALL_XML.read_text()
    # Replace <worldbody>...</worldbody> with the trampoline worldbody and update keyframes.
    wb_start = src_xml.index("<worldbody>")
    wb_end = src_xml.index("</worldbody>") + len("</worldbody>")
    xml = src_xml[:wb_start] + _trampoline_worldbody_xml() + src_xml[wb_end:]
    xml = _patch_keyframes(xml)

    p = out / "scene_trampoline.xml"
    if not p.exists() or p.read_text() != xml:
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        tmp.write_text(xml)
        os.replace(tmp, p)
    return p
