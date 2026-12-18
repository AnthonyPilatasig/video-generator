"""Pruebas unitarias del solver de articulación humana (`integrations.blender.human_rig`)."""

from __future__ import annotations

import math

from video_pipeline.integrations.blender.human_rig import (
    HumanPoseSpec,
    mat_identity,
    mat_mul,
    mat_transpose,
    mat_vec,
    rot_axis_angle,
    rot_between,
    solve_two_bone_ik,
    v_len,
    v_sub,
    world_delta_to_basis_quat,
)


def test_rot_between_aligns_arbitrary_vectors() -> None:
    src = (0.57, -0.82, -0.15)
    dst = (0.1, 0.4, 0.91)
    r = rot_between(src, dst)
    aligned = mat_vec(r, src)
    src_len = v_len(src)
    dst_len = v_len(dst)
    for a, b in zip(aligned, dst, strict=True):
        assert math.isclose(a / src_len, b / dst_len, abs_tol=1e-5)


def test_two_bone_ik_preserves_segment_lengths_and_pole_direction() -> None:
    root = (0.0, 0.9, 0.0)
    mid = (0.0, 0.5, 0.0)
    end = (0.0, 0.1, 0.0)
    target = (0.0, 0.25, 0.35)
    pole = (0.0, 0.0, 1.0)  # Rodilla hacia adelante (+Z)

    new_mid, new_end = solve_two_bone_ik(root, mid, end, target, pole)
    assert math.isclose(v_len(v_sub(new_mid, root)), 0.4, abs_tol=1e-4)
    assert math.isclose(v_len(v_sub(new_end, new_mid)), 0.4, abs_tol=1e-4)
    assert v_len(v_sub(new_end, target)) < 1e-4
    assert new_mid[2] > 0.15  # Rodilla flexionada hacia +Z


def test_world_delta_to_basis_quat_identity_when_parent_matches() -> None:
    rest = rot_axis_angle((0.3, 0.7, 0.2), 0.9)
    delta = rot_axis_angle((0.0, 1.0, 0.0), 0.6)
    q = world_delta_to_basis_quat(rest, delta, delta)
    assert math.isclose(q[0], 1.0, abs_tol=1e-5)
    assert all(math.isclose(c, 0.0, abs_tol=1e-5) for c in q[1:])


def test_mat_transpose_is_inverse_for_orthonormal_rotations() -> None:
    r = rot_axis_angle((1.0, 2.0, 3.0), 1.1)
    prod = mat_mul(r, mat_transpose(r))
    ident = mat_identity()
    for row_a, row_b in zip(prod, ident, strict=True):
        for va, vb in zip(row_a, row_b, strict=True):
            assert math.isclose(va, vb, abs_tol=1e-6)


def test_human_pose_spec_defaults() -> None:
    pose = HumanPoseSpec()
    assert pose.r_grip > pose.l_grip
    assert pose.l_knee_pole[2] > 0
