# 5. Acting

Plan in clear stages. Approach above the object with open jaws, align the closing axis, descend gently, close, check the grip, lift, transfer, lower to support, release and retreat. Use `dry_run=True` before difficult moves. `line` requests a straight tool path. `auto` tries `line` and permits a joint swing within 3 cm deviation and 1 cm dip. An explicit `swing` may arc widely. Check space around both arms including any payload and unmodeled objects.

After an empty grasp compare the closing Z with the object top. Changing pitch alone leaves the grasp point at the same height.

Use `contact=True` only for deliberate contact. It reduces the selected fingers’ table clearance near the goal and suppresses Blocked and Dropped interruptions for that move. Check the returned Move. The table itself stays solid. The planner checks configured geometry and cannot see every object in the scene.

Keep the grasp point at least 1 mm above the table. For a 1 mm pinch, approach vertically at pitch 90 with a gentle straight descent. Check the actual height and both wrist views before closing. Read the preview notes and check `.at` and `.angles`. For fingertip clearance the planner may raise the target by up to 5 mm. If the exact pose is out of reach, it may accept a clear pose within 2 cm and 8°. Check alignment again before closing.

Branch on the preview's `.ok` before executing the same motion. If IK fails, inspect `.alternatives` for up to three path-checked options. Check grasp alignment and preview a suitable option with the same path and grip settings. A waypoint only covers the first segment. After reaching it, preview the rest from the new pose.

Avoid repeating a failed preview or batch. Change the pose or route, or finish with `stuck` if no safe option remains. A refusal leaves the robot in place. Inspect it before trying a different approach.

For high hover or approach poses (more than ~12 cm above the table), use `pitch 45–60` rather than `pitch 90`, then steepen `pitch` as you lower if needed. From folded zero, lift before reaching forward or pitching down. At a J5 limit try a smaller `pitch`, neutral `roll`, or a small retreat along `-X`. After an open-gripper near-vertical flip, read the updated `yaw` in `Move.angles`. Inspect each refusal before choosing a different waypoint.
