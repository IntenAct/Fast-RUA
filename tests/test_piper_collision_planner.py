"""The same planner and geometry used in the CLI. Only the start vector is synthetic."""

from dataclasses import replace

import numpy as np
import pytest

from rua_harness.benches.pose import rotation_of
from rua_harness.geometry import homogeneous
from rua_harness.real.piper.config import load_config
from rua_harness.real.piper.motion.collision import CollisionChecker, CollisionError
from rua_harness.real.piper.motion.planner import IKFailure, Planner, deviations

ZERO = ((0.0,) * 6 + (1.0,)) * 2


@pytest.fixture
def planner():
    return Planner(load_config(mock=True))


def test_long_subdivision_yields_without_skipping_checks(planner, monkeypatch):
    from types import SimpleNamespace

    from rua_harness.real.piper.motion import collision

    checker = planner.checker
    checked, sleeps = [], []
    curve = SimpleNamespace(duration=0.25, at_time=lambda t: ((t, *ZERO[1:]),))
    monkeypatch.setattr(checker, "check", lambda q: checked.append(q[0]))
    clock = SimpleNamespace(monotonic=lambda: 0.0, sleep=sleeps.append)
    monkeypatch.setattr(collision, "time", clock)
    checker.check_trajectory(curve, [3.0] * 14)
    expected = checked.copy()
    assert not sleeps and len(expected) > 10
    checked.clear()
    clock.monotonic = lambda: len(checked) * 0.001
    checker.check_trajectory(curve, [3.0] * 14)
    assert sleeps and checked == expected


def near_table(planner, z):
    target = homogeneous(rotation_of(90, 0, 0), [0.34, 0.309, z])
    result = planner.kin.solve_ik("left", np.zeros(6), target)
    assert result.ok
    return (*result.q, *ZERO[6:]), planner.kin.frames.world_to_station_point(target[:3, 3])


def test_wrist_hint_does_not_recommend_an_unsafe_path(planner, monkeypatch):
    target = homogeneous(rotation_of(90, 0, 0), [0.32, 0.1, 0.14])
    checked = []

    def blocked(path):
        checked.append(path)
        raise ValueError("blocked path")

    monkeypatch.setattr(planner, "_check", blocked)
    with pytest.raises(IKFailure, match="J5 upper limit") as exc:
        planner.plan_goto("left", ZERO, target, path="swing")
    assert checked and not exc.value.alternatives


def test_plain_ik_failure_returns_three_checked_poses_at_box(planner):
    # Right arm after lifting in the paper ball episode, with a closed gripper.
    start = (*ZERO[:7], 0.865369, 1.727283, -1.641133, -0.424534, 1.001487, 0.695374, 0.0)
    xyz = (0.55, 0.035, 0.24)
    target = homogeneous(rotation_of(50, 17, 0), xyz)
    with pytest.raises(IKFailure) as exc:
        planner.plan_goto("right", start, target)
    assert exc.value.reason == "right IK: No continuous solution"
    assert len(exc.value.alternatives) == 3
    for pitch, hint in zip((35, 30, 25), exc.value.alternatives):
        assert f"same position xyz={xyz}, pitch={pitch}, yaw=17, roll=0" in hint
        plan = planner.plan_goto("right", start, homogeneous(rotation_of(pitch, 17, 0), xyz))
        assert plan.kind == "line"

    outside = homogeneous(rotation_of(50, 17, 0), (0.8, 0.035, 0.24))
    with pytest.raises(IKFailure) as exc:
        planner.plan_goto("right", start, outside)
    assert exc.value.alternatives and all("waypoint only xyz=" in h for h in exc.value.alternatives)
    with pytest.raises(IKFailure) as exc:
        planner.plan_goto("right", start, outside, contact=True)
    assert not exc.value.alternatives


def test_arc_ik_failure_checks_shorter_arcs(planner):
    center = np.array([0.0, 0.309, 0.0])
    turn = np.r_[0.0, 0.0, np.pi]
    with pytest.raises(IKFailure) as exc:
        planner.plan_arc("left", ZERO, center, turn)
    assert len(exc.value.alternatives) == 3
    for fraction, hint in zip((0.75, 0.5, 0.25), exc.value.alternatives):
        plan = planner.plan_arc("left", ZERO, center, turn * fraction)
        xyz = tuple(planner.pose("left", plan.goal)[:3, 3].round(6).tolist())
        assert f"arc waypoint only, angle * {fraction:g}, xyz={xyz}" in hint


def test_contact_only_allows_selected_nearby_finger_padding(planner):
    checker = planner.checker
    q, goal = near_table(planner, -0.009)
    with pytest.raises(CollisionError, match="left.fingers and site.table"):
        checker.check(q)
    for side, point in [("right", goal), ("left", goal + [0.07, 0.0, 0.0])]:
        with checker.contact_context(side, point), pytest.raises(CollisionError):
            checker.check(q)
    with checker.contact_context("left", goal):
        checker.check(q)
        below, _ = near_table(planner, -0.011)
        with pytest.raises(CollisionError):
            checker.check(below)
    with pytest.raises(CollisionError):
        checker.check(q)


@pytest.mark.parametrize(
    "message,q",
    [
        ("left.base and left.gripper", [1.2643, 1.979, -0.2154, -0.9358, 0.7309, 0.0761, 0.2316, *ZERO[7:]]),
        (
            "left.wrist and right.gripper",
            [
                -0.0575,
                2.5941,
                -1.3635,
                -0.4985,
                0.7476,
                -1.3137,
                0.8893,
                0.908,
                2.9951,
                -2.3444,
                -0.9329,
                -0.1061,
                -1.4713,
                0.0397,
            ],
        ),
        ("site.table", [*ZERO[:7], -1.1699, 2.5753, -0.3267, 0.0453, -0.6232, 1.3582, 0.2138]),
    ],
)
def test_model_collisions(planner, message, q):
    with pytest.raises(CollisionError, match=message):
        planner.checker.check(q)


def test_camera_mount_and_station_obstacles(planner):
    frame = planner.kin.fk_link6_station("left", ZERO[:6])
    camera = np.array([-0.12, 0, 0.03])
    center = frame[:3, 3] + frame[:3, :3] @ camera
    g = replace(planner.config.geometry, obstacles=[[*center.tolist(), 0.02, 0.02, 0.02]])
    CollisionChecker(g).check(ZERO)
    g = replace(g, wrist_boxes={"left": [*camera.tolist(), 0.03, 0.03, 0.03]})
    with pytest.raises(CollisionError, match="camera and site.obstacle"):
        CollisionChecker(g).check(ZERO)


@pytest.mark.parametrize("kind", ["line", "auto", "swing"])
def test_execute_same_checked_trajectory_with_synchronized_grip(planner, kind, monkeypatch):
    checker = planner.checker
    calls = []
    original = checker.check_trajectory

    def count(curve, acceleration):
        calls.append(curve)
        original(curve, acceleration)

    monkeypatch.setattr(checker, "check_trajectory", count)
    before = planner.pose("left", ZERO)
    target = before.copy()
    target[2, 3] += 0.03
    plan = planner.plan_goto("left", ZERO, target, path=kind, grip=0.5)
    assert calls == [plan.paths[0]]
    assert plan.kind == ("swing" if kind == "swing" else "line")
    assert plan.estimated_steps == np.ceil(plan.duration_s / 0.2)
    samples = np.array([plan.at_time(t) for t in np.arange(0, plan.duration_s + 0.02, 0.02)])
    assert samples[1, 0, 6] < 1
    np.testing.assert_allclose(samples[-1, 0], plan.goal)
    np.testing.assert_allclose(samples[:, 0, 7:], np.tile(ZERO[7:], (len(samples), 1)))
    np.testing.assert_allclose(planner.pose("left", plan.goal), target, atol=1e-5)
    assert np.all(np.abs(samples[:, 1]) <= np.asarray(planner.limits.velocity) + 1e-6)
    assert np.all(np.abs(samples[:, 2]) <= np.asarray(planner.limits.acceleration) + 1e-6)
    assert np.all(np.abs(np.diff(samples[:, 2], axis=0)) / 0.02 <= np.asarray(planner.limits.jerk) + 1e-5)
    if plan.kind == "line":
        xyz = np.array([planner.pose("left", q)[:3, 3] for q in samples[:, 0]])
        assert np.max(np.abs(xyz[:, :2] - before[:2, 3])) < 0.001
        assert np.linalg.norm(np.diff(xyz, axis=0), axis=1).max() <= 0.15 * 0.02


def test_auto_fallback_and_dip(planner, monkeypatch):
    t = planner.pose("left", ZERO)
    t[2, 3] += 0.02

    def fail(*args):
        raise ValueError("IK branch changed")

    monkeypatch.setattr(planner, "_line", fail)
    accepted = planner.plan_goto("left", ZERO, t)
    assert accepted.kind == "swing" and "deviates" in accepted.notes[0]
    t[1, 3] -= 0.015
    with pytest.raises(ValueError, match="dips"):
        planner.plan_goto("left", ZERO, t)
    assert planner.plan_goto("left", ZERO, t, path="swing").kind == "swing"
    assert deviations(np.array([[0.5, 0.04, 0]]), np.zeros(3), np.array([1.0, 0, 0])) == (0.04, 0.0)


def test_home_lifts_low_arm_and_keeps_both_jaws(planner):
    q, _ = near_table(planner, 0.035)
    start = (*q[:6], 0.4, *q[7:13], 0.7)
    plan = planner.plan_home("left", start, ZERO)
    assert len(plan.paths) == 2 and "Raised" in plan.notes[0]
    assert plan.goal == (*ZERO[:6], 0.4, *ZERO[7:13], 0.7)
    np.testing.assert_allclose(plan.paths[0].at_time(plan.paths[0].duration)[0], plan.paths[1].at_time(0)[0])


def test_workspace_rejects_mid_path_excursion_with_world_offset():
    from types import SimpleNamespace

    cfg = load_config(mock=True)
    cfg.geometry = replace(
        cfg.geometry,
        origin_offset_m=[0.1, 0.0, 0.0],
        workspace_bounds_m=[[0.28, 0.35], [-0.4, 0.33], [0.1, 0.35]],
    )
    checker = CollisionChecker(cfg.geometry)
    checker.check(ZERO)

    def sample(t):
        return ([0.2 * np.sin(np.pi * t), *ZERO[1:]],)

    curve = SimpleNamespace(duration=1.0, at_time=sample)
    with pytest.raises(CollisionError, match="left TCP exceeds workspace Y"):
        checker.check_trajectory(curve, [3.0] * 14)


def test_arc_preserves_radius_and_rotates_tool_with_world_axis(planner):
    from rua_harness.geometry import rot_z

    start = planner.pose("left", ZERO)
    center = np.array([0.0, 0.309, 0.0])
    turn = np.r_[0.0, 0.0, np.radians(10)]
    plan = planner.plan_arc("left", ZERO, center, turn, speed=0.03, grip=0.5)
    assert plan.goal[6] == 0.5
    assert plan.kind == "arc"
    times = np.linspace(0, plan.duration_s, 151)
    poses = np.array([planner.pose("left", plan.at_time(t)[0]) for t in times])
    xyz = poses[:, :3, 3]
    np.testing.assert_allclose(np.linalg.norm(xyz[:, :2] - center[:2], axis=1), start[0, 3], atol=0.0005)
    np.testing.assert_allclose(poses[-1, :3, :3], rot_z(turn[2]) @ start[:3, :3], atol=1e-4)
    assert np.linalg.norm(np.diff(xyz, axis=0), axis=1).max() / times[1] < 0.0302


@pytest.mark.parametrize("pitch,mm", [(87, 1), (80, 4), (75, None)])
def test_raise_only_to_first_clear_mm_within_limit(planner, pitch, mm):
    target = homogeneous(rotation_of(pitch, 0, 0), [0.34, 0.309, 0.04])
    start = (*planner.kin.solve_ik("left", ZERO[:6], target).q, *ZERO[6:])
    target[2, 3] = planner.config.geometry.table_z + 0.003
    if mm is None:
        with pytest.raises(CollisionError, match="left.fingers and site.table"):
            planner.plan_goto("left", start, target)
    else:
        plan = planner.plan_goto("left", start, target)
        assert plan.raise_m == mm / 1000 and f"{mm} mm higher" in plan.notes[0]
        assert planner.pose("left", plan.goal)[2, 3] == pytest.approx(target[2, 3] + plan.raise_m, abs=0.0005)
        planner.checker.check_trajectory(plan.paths[0], planner.limits.acceleration)
    target[2, 3] = planner.config.geometry.table_z + 0.0009
    with pytest.raises(ValueError, match="1 mm"):
        planner.plan_goto("left", start, target, contact=True)


def test_near_miss_checks_line_and_keeps_strict_ik_for_home(planner, monkeypatch):
    target = planner.pose("left", ZERO)
    target[2, 3] -= 0.01
    with pytest.raises(IKFailure):
        planner.plan_goto("left", ZERO, target, adjust=False, suggest=False)
    plan = planner.plan_goto("left", ZERO, target, path="line")
    assert plan.kind == "line" and "closest reachable pose" in plan.notes[0]
    assert 0.0005 < np.linalg.norm(planner.pose("left", plan.goal)[:3, 3] - target[:3, 3]) <= 0.02

    def blocked(path):
        raise CollisionError("blocked path")

    monkeypatch.setattr(planner, "_check", blocked)
    with pytest.raises(ValueError, match="blocked path"):
        planner.plan_goto("left", ZERO, target, contact=True, suggest=False)
    target[2, 3] -= 0.04
    with pytest.raises(IKFailure):
        planner.plan_goto("left", ZERO, target, suggest=False)


@pytest.mark.parametrize("contact", [False, True])
def test_one_mm_paired_grasp_and_lift(planner, contact):
    points = {"left": (0.367, 0.082), "right": (0.336, -0.162)}

    def pose(side, height):
        return homogeneous(rotation_of(90, 0, 0), [*points[side], planner.config.geometry.table_z + height])

    q = tuple(v for side in points for v in (*planner.kin.solve_ik(side, ZERO[:6], pose(side, 0.045)).q, 1.0))
    for height in (0.001, 0.021):
        for side in points:
            target = pose(side, height)
            plan = planner.plan_goto(side, q, target, path="line", gentle=True, contact=contact and height == 0.001)
            assert plan.raise_m == 0
            q = plan.goal
            np.testing.assert_allclose(planner.pose(side, q)[:3, 3], target[:3, 3], atol=1e-6)
        if height == 0.001:
            for side in points:
                q = planner.plan_gripper(side, q, 0.0).goal
            # The grasp exception must not leak into startup or other strict checks.
            with pytest.raises(CollisionError):
                planner.checker.check(q)


def test_one_mm_grasp_retains_table_and_workspace_limits(planner):
    z = planner.config.geometry.table_z
    start, _ = near_table(planner, z + 0.04)
    target = homogeneous(rotation_of(90, 0, 0), [0.34, 0.309, z + 0.001])
    low, _ = near_table(planner, z + 0.00085)
    with planner.goto_context("left", start, target, False), pytest.raises(CollisionError, match="fingers"):
        planner.checker.check(low)
    tilted = homogeneous(rotation_of(75, 0, 0), target[:3, 3])
    with pytest.raises(CollisionError, match="fingers"):
        planner.plan_goto("left", start, tilted, path="line")
    planner.checker.bounds[2, 0] = z + 0.005
    with pytest.raises(CollisionError, match="workspace Z"):
        planner.plan_goto("left", start, target, contact=True)
