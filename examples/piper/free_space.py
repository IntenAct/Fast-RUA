# %% Only with empty jaws and clear space above the table.
# ruff: noqa: F821 -- The Fast-RUA kernel supplies robot.
initial = robot.state().left
print(initial)
robot.look("all", tile=True)
up = robot.goto("left", by=(0, 0, 0.03), path="line", gentle=True, dry_run=True)
assert up.ok, up
# %% Lift first, then check the empty gripper at the higher position.
move = robot.goto("left", by=(0, 0, 0.03), path="line", gentle=True)
print(move)
assert move.ok, move
print(robot.gripper("left", "open"))
close = robot.gripper("left", "close")
print(close)
assert close.holding is False, close
print(robot.gripper("left", "open"))
# %% Return to the initial TCP point with the jaws open.
preview = robot.goto("left", initial.at, path="line", gentle=True, dry_run=True)
assert preview.ok, preview
back = robot.goto("left", initial.at, path="line", gentle=True)
print(back)
assert back.ok, back
