"""Motor de articulación humana de cuerpo completo (IK 2 huesos, manos, pies, caderas y tela) para rigs Bip001 en Blender."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]
Quat = tuple[float, float, float, float]  # (w, x, y, z)


def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len(a: Vec3) -> float:
    return math.sqrt(v_dot(a, a))


def v_norm(a: Vec3) -> Vec3:
    length = v_len(a)
    if length < 1e-9:
        return (0.0, 1.0, 0.0)
    return (a[0] / length, a[1] / length, a[2] / length)


def mat_identity() -> Mat3:
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def mat_mul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3)) for r in range(3)
    )  # type: ignore[return-value]


def mat_vec(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat_transpose(m: Mat3) -> Mat3:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def rot_axis_angle(axis: Vec3, rad: float) -> Mat3:
    """Construye matriz de rotación 3x3 alrededor de un eje unitario (fórmula de Rodrigues)."""
    if abs(rad) < 1e-9:
        return mat_identity()
    ux, uy, uz = v_norm(axis)
    c = math.cos(rad)
    s = math.sin(rad)
    t = 1.0 - c
    return (
        (t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy),
        (t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux),
        (t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c),
    )


def rot_between(src: Vec3, dst: Vec3) -> Mat3:
    """Matriz de rotación mínima que alinea el vector `src` con `dst`."""
    u = v_norm(src)
    v = v_norm(dst)
    dot = max(-1.0, min(1.0, v_dot(u, v)))
    if dot > 0.999999:
        return mat_identity()
    if dot < -0.999999:
        ortho = v_cross(u, (1.0, 0.0, 0.0))
        if v_len(ortho) < 1e-4:
            ortho = v_cross(u, (0.0, 1.0, 0.0))
        return rot_axis_angle(ortho, math.pi)
    axis = v_cross(u, v)
    angle = math.acos(dot)
    return rot_axis_angle(axis, angle)


def mat_to_quat(m: Mat3) -> Quat:
    """Convierte matriz ortonormal 3x3 en cuaternión unitario (w, x, y, z)."""
    m00, m01, m02 = m[0]
    m10, m11, m12 = m[1]
    m20, m21, m22 = m[2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    return (w / norm, x / norm, y / norm, z / norm)


def solve_two_bone_ik(
    root_pos: Vec3,
    mid_pos: Vec3,
    end_pos: Vec3,
    target_pos: Vec3,
    pole_dir: Vec3,
) -> tuple[Vec3, Vec3]:
    """
    Resuelve IK analítico de 2 huesos (cadera-rodilla-tobillo o hombro-codo-muñeca).
    Devuelve `(new_mid_pos, clamped_end_pos)` en el mismo espacio de coordenadas.
    """
    l1 = max(1e-4, v_len(v_sub(mid_pos, root_pos)))
    l2 = max(1e-4, v_len(v_sub(end_pos, mid_pos)))

    to_target = v_sub(target_pos, root_pos)
    dist_raw = v_len(to_target)
    min_reach = abs(l1 - l2) + 0.015
    max_reach = (l1 + l2) * 0.995
    dist = max(min_reach, min(max_reach, dist_raw))
    dir_t = v_norm(to_target)
    clamped_end = v_add(root_pos, v_scale(dir_t, dist))

    # Ley de cosenos para el ángulo en la raíz
    cos_a = max(-1.0, min(1.0, (l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    # Proyectar pole_dir ortogonal a dir_t para definir el plano anatómico de flexión
    proj = v_sub(pole_dir, v_scale(dir_t, v_dot(pole_dir, dir_t)))
    if v_len(proj) < 1e-5:
        fallback = (0.0, 0.0, 1.0) if abs(dir_t[2]) < 0.9 else (1.0, 0.0, 0.0)
        proj = v_sub(fallback, v_scale(dir_t, v_dot(fallback, dir_t)))
    bend_perp = v_norm(proj)

    new_mid = v_add(
        root_pos,
        v_add(v_scale(dir_t, l1 * cos_a), v_scale(bend_perp, l1 * sin_a)),
    )
    return new_mid, clamped_end


def world_delta_to_basis_quat(
    rest_mat: Mat3,
    parent_world_delta: Mat3,
    bone_world_delta: Mat3,
) -> Quat:
    """
    Convierte una rotación deseada en espacio de armature (`bone_world_delta`)
    a `pose_bone.rotation_quaternion` compensando el giro heredado del padre.
    """
    rel_arm = mat_mul(mat_transpose(parent_world_delta), bone_world_delta)
    basis_mat = mat_mul(mat_transpose(rest_mat), mat_mul(rel_arm, rest_mat))
    return mat_to_quat(basis_mat)


@dataclass
class HumanPoseSpec:
    """
    Especificación anatómica completa en espacio del personaje (+X izq, +Y arriba, +Z frente).
    Todos los ángulos están en grados; los targets de extremidades son relativos a `Pelvis` o en metros.
    """

    # Caderas / Centro de gravedad
    pelvis_drop: float = 0.0  # Bajada vertical en metros al flexionar rodillas
    pelvis_pitch_deg: float = 0.0  # Inclinación adelante (+) / atrás (-)
    pelvis_yaw_deg: float = 0.0  # Giro de cadera izq (+) / der (-)
    pelvis_roll_deg: float = 0.0

    # Columna, pecho, cuello y cabeza
    spine_pitch_deg: float = 0.0
    spine_yaw_deg: float = 0.0
    chest_pitch_deg: float = 0.0
    chest_yaw_deg: float = 0.0
    head_pitch_deg: float = 0.0
    head_yaw_deg: float = 0.0
    head_roll_deg: float = 0.0

    # Hombros (clavículas): elevar (+Y) o proyectar adelante (+Z)
    l_shoulder_lift_deg: float = 0.0
    l_shoulder_fwd_deg: float = 0.0
    r_shoulder_lift_deg: float = 0.0
    r_shoulder_fwd_deg: float = 0.0

    # Targets de manos en espacio armature (+X izq, +Y arriba, +Z frente) o None para reposo
    l_hand_target: Vec3 | None = None
    r_hand_target: Vec3 | None = None
    l_elbow_pole: Vec3 = (0.35, -0.35, -0.85)
    r_elbow_pole: Vec3 = (-0.35, -0.35, -0.85)

    # Muñecas (yaw/pitch/roll en espacio personaje) y agarre de dedos (0=abierta, 1=puño/arma)
    l_hand_pitch_deg: float = 0.0
    l_hand_roll_deg: float = 0.0
    r_hand_pitch_deg: float = 0.0
    r_hand_roll_deg: float = 0.0
    l_grip: float = 0.25
    r_grip: float = 0.85

    # Targets de tobillos en espacio armature (+X izq, +Y arriba, +Z frente)
    l_foot_target: Vec3 | None = None
    r_foot_target: Vec3 | None = None
    l_knee_pole: Vec3 = (0.22, 0.05, 1.0)
    r_knee_pole: Vec3 = (-0.22, 0.05, 1.0)

    # Tobillos y dedos del pie
    l_foot_pitch_deg: float = 0.0
    l_foot_yaw_deg: float = 0.0
    r_foot_pitch_deg: float = 0.0
    r_foot_yaw_deg: float = 0.0
    l_toe_curl_deg: float = 0.0
    r_toe_curl_deg: float = 0.0

    # Inercia secundaria para pelo, capa y faldas (+Hair*, +Skirt*, +Amice*, +Trouser*)
    secondary_trail: Vec3 = (0.0, 0.0, -0.15)
    extra_bones: dict[str, Vec3] = field(default_factory=dict)


def _euler_armature(pitch_deg: float, yaw_deg: float, roll_deg: float) -> Mat3:
    """Rotación en espacio armature: pitch (+X=izq, gira hacia +Z frente), yaw (+Y=arriba), roll (+Z=frente)."""
    r_yaw = rot_axis_angle((0.0, 1.0, 0.0), math.radians(yaw_deg))
    r_pitch = rot_axis_angle((1.0, 0.0, 0.0), math.radians(pitch_deg))
    r_roll = rot_axis_angle((0.0, 0.0, 1.0), math.radians(roll_deg))
    return mat_mul(r_yaw, mat_mul(r_pitch, r_roll))


def _bone_rest_mat(bone: Any) -> Mat3:
    m = bone.matrix_local.to_3x3()
    return (
        (float(m[0][0]), float(m[0][1]), float(m[0][2])),
        (float(m[1][0]), float(m[1][1]), float(m[1][2])),
        (float(m[2][0]), float(m[2][1]), float(m[2][2])),
    )


def _bone_head(bone: Any) -> Vec3:
    h = bone.head_local
    return (float(h[0]), float(h[1]), float(h[2]))


def _set_pose_quat(arm: Any, bone_name: str, q: Quat, frame: int | None) -> None:
    pb = arm.pose.bones.get(bone_name)
    if pb is None:
        return
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = q
    if frame is not None:
        pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)


def _apply_finger_grip(arm: Any, side: str, grip: float, frame: int | None) -> None:
    """Flexiona los 5 dedos (`Finger0..Finger4` y sus falanges `01`, `02`) alrededor de la palma."""
    g = max(0.0, min(1.0, grip))
    # En Bip001, flexionar dedos hacia la palma corresponde a rotar alrededor del eje de flexión local
    curl_base = math.radians(22.0 + 52.0 * g)
    curl_mid = math.radians(25.0 + 60.0 * g)
    curl_tip = math.radians(15.0 + 45.0 * g)

    for f_idx in range(5):
        spread = (f_idx - 2) * (0.04 if g > 0.5 else 0.08)
        for seg, ang in (("", curl_base), ("01", curl_mid), ("02", curl_tip)):
            bname = f"Bip001 {side} Finger{f_idx}{seg}"
            pb = arm.pose.bones.get(bname)
            if pb is None:
                continue
            rest_b = arm.data.bones.get(bname)
            if rest_b is None:
                continue
            # El pulgar (Finger0) se opone hacia adentro; dedos 1..4 cierran hacia la palma (-Z/-X)
            axis = (0.0, 1.0, 0.4) if f_idx == 0 else (0.0, 0.0, 1.0 if side == "L" else -1.0)
            r_arm = rot_axis_angle(axis, ang * (0.7 if f_idx == 0 else 1.0))
            if seg == "" and abs(spread) > 1e-4:
                r_arm = mat_mul(rot_axis_angle((0.0, 1.0, 0.0), spread), r_arm)
            m_rest = _bone_rest_mat(rest_b)
            q = mat_to_quat(mat_mul(mat_transpose(m_rest), mat_mul(r_arm, m_rest)))
            _set_pose_quat(arm, bname, q, frame)


def apply_human_pose(arm: Any, spec: HumanPoseSpec, *, frame: int | None = None) -> None:
    """
    Aplica una pose humana articulada completa a un rig `Bip001` en Blender e inserta
    keyframes si se indica `frame`. Incluye piernas, pies, dedos, caderas, columna,
    hombros, brazos con IK de 2 huesos, manos, cabeza e inercia de tela/cabello.
    """
    bones = arm.data.bones
    # 1. Caderas (Pelvis)
    r_pelvis = _euler_armature(spec.pelvis_pitch_deg, spec.pelvis_yaw_deg, spec.pelvis_roll_deg)
    if "Bip001 Pelvis" in bones:
        _set_pose_quat(
            arm,
            "Bip001 Pelvis",
            world_delta_to_basis_quat(
                _bone_rest_mat(bones["Bip001 Pelvis"]), mat_identity(), r_pelvis
            ),
            frame,
        )

    # Bajada vertical de Bip001 (en espacio local del hueso Bip001: +Y es arriba)
    pb_root = arm.pose.bones.get("Bip001")
    if pb_root is not None and "Bip001" in bones:
        m_root = _bone_rest_mat(bones["Bip001"])
        drop_local = mat_vec(mat_transpose(m_root), (0.0, -spec.pelvis_drop, 0.0))
        pb_root.location = drop_local
        if frame is not None:
            pb_root.keyframe_insert(data_path="location", frame=frame)

    # 2. Columna -> Pecho -> Cuello -> Cabeza
    r_spine = mat_mul(
        r_pelvis, _euler_armature(spec.spine_pitch_deg * 0.55, spec.spine_yaw_deg * 0.5, 0.0)
    )
    r_spine1 = mat_mul(
        r_spine, _euler_armature(spec.spine_pitch_deg * 0.45, spec.spine_yaw_deg * 0.5, 0.0)
    )
    r_chest = mat_mul(r_spine1, _euler_armature(spec.chest_pitch_deg, spec.chest_yaw_deg, 0.0))
    r_neck = mat_mul(
        r_chest,
        _euler_armature(
            spec.head_pitch_deg * 0.35, spec.head_yaw_deg * 0.35, spec.head_roll_deg * 0.3
        ),
    )
    r_head = mat_mul(
        r_neck,
        _euler_armature(
            spec.head_pitch_deg * 0.65, spec.head_yaw_deg * 0.65, spec.head_roll_deg * 0.7
        ),
    )

    spine_chain = [
        ("Bip001 Spine", r_pelvis, r_spine),
        ("Bip001 Spine1", r_spine, r_spine1),
        ("Bip001 Spine2", r_spine1, r_chest),
        ("Bip001 Neck", r_chest, r_neck),
        ("Bip001 Head", r_neck, r_head),
    ]
    for bname, r_parent, r_self in spine_chain:
        if bname in bones:
            q = world_delta_to_basis_quat(_bone_rest_mat(bones[bname]), r_parent, r_self)
            _set_pose_quat(arm, bname, q, frame)

    # 3. Hombros y brazos (Clavicle + UpperArm/Forearm IK + Hand + Fingers)
    for side in ("L", "R"):
        sign = 1.0 if side == "L" else -1.0
        clav_name = f"Bip001 {side} Clavicle"
        up_name = f"Bip001 {side} UpperArm"
        fore_name = f"Bip001 {side} Forearm"
        hand_name = f"Bip001 {side} Hand"

        lift = spec.l_shoulder_lift_deg if side == "L" else spec.r_shoulder_lift_deg
        fwd = spec.l_shoulder_fwd_deg if side == "L" else spec.r_shoulder_fwd_deg
        r_clav = mat_mul(r_chest, _euler_armature(0.0, -sign * fwd, sign * lift))
        if clav_name in bones:
            _set_pose_quat(
                arm,
                clav_name,
                world_delta_to_basis_quat(_bone_rest_mat(bones[clav_name]), r_chest, r_clav),
                frame,
            )

        target = spec.l_hand_target if side == "L" else spec.r_hand_target
        pole = spec.l_elbow_pole if side == "L" else spec.r_elbow_pole
        if target is not None and up_name in bones and fore_name in bones and hand_name in bones:
            p_up = _bone_head(bones[up_name])
            p_fore = _bone_head(bones[fore_name])
            p_hand = _bone_head(bones[hand_name])

            # Transformar origen del brazo según torso/clavícula respecto al centro del pecho
            p_pivot = _bone_head(bones.get("Bip001 Spine2", bones[up_name]))
            p_up_posed = v_add(p_pivot, mat_vec(r_clav, v_sub(p_up, p_pivot)))

            mid_new, end_new = solve_two_bone_ik(p_up_posed, p_fore, p_hand, target, pole)
            r_upper = rot_between(v_sub(p_fore, p_up), v_sub(mid_new, p_up_posed))
            r_fore = rot_between(v_sub(p_hand, p_fore), v_sub(end_new, mid_new))

            _set_pose_quat(
                arm,
                up_name,
                world_delta_to_basis_quat(_bone_rest_mat(bones[up_name]), r_clav, r_upper),
                frame,
            )
            _set_pose_quat(
                arm,
                fore_name,
                world_delta_to_basis_quat(_bone_rest_mat(bones[fore_name]), r_upper, r_fore),
                frame,
            )
            h_pitch = spec.l_hand_pitch_deg if side == "L" else spec.r_hand_pitch_deg
            h_roll = spec.l_hand_roll_deg if side == "L" else spec.r_hand_roll_deg
            r_hand = mat_mul(r_fore, _euler_armature(h_pitch, 0.0, h_roll))
            _set_pose_quat(
                arm,
                hand_name,
                world_delta_to_basis_quat(_bone_rest_mat(bones[hand_name]), r_fore, r_hand),
                frame,
            )

        grip = spec.l_grip if side == "L" else spec.r_grip
        _apply_finger_grip(arm, side, grip, frame)

    # 4. Piernas, rodillas, tobillos y dedos de los pies (Thigh -> Calf -> Foot -> Toe0)
    for side in ("L", "R"):
        thigh_name = f"Bip001 {side} Thigh"
        calf_name = f"Bip001 {side} Calf"
        foot_name = f"Bip001 {side} Foot"
        toe_name = f"Bip001 {side} Toe0"

        f_target = spec.l_foot_target if side == "L" else spec.r_foot_target
        k_pole = spec.l_knee_pole if side == "L" else spec.r_knee_pole
        f_pitch = spec.l_foot_pitch_deg if side == "L" else spec.r_foot_pitch_deg
        f_yaw = spec.l_foot_yaw_deg if side == "L" else spec.r_foot_yaw_deg
        t_curl = spec.l_toe_curl_deg if side == "L" else spec.r_toe_curl_deg

        if (
            f_target is not None
            and thigh_name in bones
            and calf_name in bones
            and foot_name in bones
        ):
            p_hip = _bone_head(bones[thigh_name])
            p_knee = _bone_head(bones[calf_name])
            p_ankle = _bone_head(bones[foot_name])

            p_pelvis = _bone_head(bones["Bip001 Pelvis"]) if "Bip001 Pelvis" in bones else p_hip
            p_hip_posed = v_add(
                p_pelvis,
                v_add(mat_vec(r_pelvis, v_sub(p_hip, p_pelvis)), (0.0, -spec.pelvis_drop, 0.0)),
            )

            knee_new, ankle_new = solve_two_bone_ik(p_hip_posed, p_knee, p_ankle, f_target, k_pole)
            r_thigh = rot_between(v_sub(p_knee, p_hip), v_sub(knee_new, p_hip_posed))
            r_calf = rot_between(v_sub(p_ankle, p_knee), v_sub(ankle_new, knee_new))

            _set_pose_quat(
                arm,
                thigh_name,
                world_delta_to_basis_quat(_bone_rest_mat(bones[thigh_name]), r_pelvis, r_thigh),
                frame,
            )
            _set_pose_quat(
                arm,
                calf_name,
                world_delta_to_basis_quat(_bone_rest_mat(bones[calf_name]), r_thigh, r_calf),
                frame,
            )

            # Mantener el pie nivelado al suelo + pitch/yaw intencional del paso
            r_foot = _euler_armature(f_pitch, f_yaw, 0.0)
            _set_pose_quat(
                arm,
                foot_name,
                world_delta_to_basis_quat(_bone_rest_mat(bones[foot_name]), r_calf, r_foot),
                frame,
            )
            if toe_name in bones:
                r_toe = _euler_armature(t_curl, f_yaw, 0.0)
                _set_pose_quat(
                    arm,
                    toe_name,
                    world_delta_to_basis_quat(_bone_rest_mat(bones[toe_name]), r_foot, r_toe),
                    frame,
                )

    # 5. Inercia secundaria en cabello, faldas y capa (+Hair*, +Skirt*, +Amice*, +Trouser*)
    trail = spec.secondary_trail
    trail_len = v_len(trail)
    if trail_len > 1e-4:
        pitch_sec = -trail[2] * 36.0
        roll_sec = trail[0] * 28.0
        r_sec = _euler_armature(pitch_sec, 0.0, roll_sec)
        for b in bones:
            if (
                b.name.startswith(("+", "Hair", "Skirt"))
                and "Eye" not in b.name
                and "Tooth" not in b.name
            ):
                m_rest = _bone_rest_mat(b)
                q = mat_to_quat(mat_mul(mat_transpose(m_rest), mat_mul(r_sec, m_rest)))
                _set_pose_quat(arm, b.name, q, frame)
