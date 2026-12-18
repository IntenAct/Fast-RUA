# 5. Acting

Plan in clear stages. Approach above the object with open jaws, align the closing axis, descend gently, close, check the grip, lift, transfer, lower to support, release and retreat. Use `dry_run=True` before difficult moves. `line` requests a straight tool path. `auto` tries `line` and permits a joint swing within 3 cm deviation and 1 cm dip. An explicit `swing` may arc widely. Check space around both arms including any payload and unmodeled objects.

Keep the final descent preview and the close in separate replies so you can read the height feedback. After an empty grasp compare the closing Z with the object top. Changing pitch alone leaves the grasp point at the same height.

A `contact=True` request can reduce only the selected fingers' table clearance near the goal. The table itself stays solid. The planner checks configured geometry and cannot see every object in the scene.

Branch on the preview's `.ok` before executing the same motion. If IK fails, inspect `.alternatives` for up to three path-checked options. Check grasp alignment and preview a suitable option with the same path and grip settings. A waypoint only covers the first segment. After reaching it, preview the rest from the new pose.

Avoid repeating a failed preview or batch. Change the pose or route, or finish with `stuck` if no safe option remains. Repeated refusals of actual motion requests without progress end the episode.

For high hover or approach poses (more than ~12 cm above the table), use `pitch 45–60` rather than `pitch 90`, then steepen `pitch` as you lower if needed. From folded zero, lift before reaching forward or pitching down. At a J5 limit try a smaller `pitch`, neutral `roll`, or a small retreat along `-X`. After an open-gripper near-vertical flip, read the updated `yaw` in `Move.angles`. Inspect each refusal before choosing a different waypoint.
