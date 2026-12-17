# 5. Acting

Plan in clear stages. Approach above the object with open jaws, align the closing axis, descend gently, close, check the grip, lift, transfer, lower to support, release and retreat. Use `dry_run=True` before difficult moves. `line` requests a straight tool path. `auto` tries `line` and permits a joint swing within 3 cm deviation and 1 cm dip. An explicit `swing` may arc widely. Check space around both arms including any payload and unmodeled objects.

A `contact=True` request can reduce only the selected fingers' table clearance near the goal. The table itself stays solid. The planner checks configured geometry and cannot see every object in the scene.

For high hover or approach poses (more than ~12 cm above the table), use `pitch 45–60` rather than `pitch 90`, then steepen `pitch` as you lower if needed. From folded zero, lift before reaching forward or pitching down. At a J5 limit try a smaller `pitch`, neutral `roll`, or a small retreat along `-X`. After an open-gripper near-vertical flip, read the updated `yaw` in `Move.angles`. Inspect each refusal before choosing a different waypoint.
