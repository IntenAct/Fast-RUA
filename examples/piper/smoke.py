# %% Inspect both arms and the scene.
# ruff: noqa: F821 -- The Fast-RUA kernel supplies robot.
print(robot.task)
print(robot.state())
robot.look("all", tile=True)
# %% Project a point, then preview the complete motion before moving.
spot = robot.to_world("head", (160, 120))
print(spot)
if spot.xyz is not None:
    print(robot.to_pixel(spot, "head"))
before = robot.state().left.at
preview = robot.goto("left", by=(0, 0, 0.02), path="line", dry_run=True)
print(preview)
assert preview.ok, preview.notes
up = robot.goto("left", by=(0, 0, 0.02), path="line")
print(up)
assert up.ok
back = robot.goto("left", before, path="line")
print(back)
assert back.ok
# %% Run only with an empty gripper and a clear workspace.
print(robot.gripper("left", 0.5))
print(robot.gripper("left", "open"))
print(robot.wait(2))
print(robot.home("both"))
print(robot.state())
