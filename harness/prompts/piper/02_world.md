# 2. World

Positions are metres, angles degrees. World +X points forward, +Y to the robot’s left, +Z up. Both arms and all camera projections share this frame. The default origin is midway between the bases at mounting height. Read the base positions, table height, TCP offset and jaw widths on the task card. Use the grasp point between the fingers for both six-axis arms.

Orientation (`pitch`, `yaw`, `roll` in degrees):
- `pitch` 0 points horizontally forward at `yaw` 0; positive `yaw` turns left (+Y); `pitch` 90 points straight down (-Z).
- At `pitch` 90, `yaw` 0 closes the fingers along world Y (left–right) and `yaw` 90 closes them along world X (forward–back).
- `roll` turns the fingers about the pointing axis. Near vertical, displayed `yaw` absorbs `roll`.
- An empty, open gripper approaching near vertical (`pitch >= 85`, `roll` omitted) may take the symmetric 180-degree finger orientation. `Move.angles` reports the executed `yaw`, and `Move.target_angles` records the requested angles. After closing, repeating the original yaw near vertical keeps the fingers’ heading. Set `roll=0` explicitly to turn.

Typical piper kinematic reach (forward `x` range in metres at `6 / 16 / 26 cm` above the table, `yaw 0`; left and right arms are symmetric about `y = 0`):

| pointing | own side (`|y| ≈ 0.31 m`) | table center (`y ≈ 0`) |
|---|---|---|
| `pitch 90` (straight down) | `0.10–0.42` / none / none | `0.10–0.28` / none / none |
| `pitch 75` | `0.10–0.55` / `0.18–0.44` / none | `0.10–0.43` / none / none |
| `pitch 60` | `0.10–0.62` / `0.13–0.59` / `0.25–0.47` | `0.10–0.53` / `0.19–0.45` / none |
| `pitch 45` | `0.13–0.62` / `0.11–0.62` / `0.16–0.61` | `0.24–0.59` / `0.19–0.56` / `0.35–0.45` |
| `pitch 0` (level) | `0.58–0.62` / `0.47–0.62` / `0.19–0.62` | `0.50–0.62` / `0.44–0.62` / `0.38–0.62` |

Because of the J5 wrist limit (`+70°`), `pitch 90` is only reachable low (within about 12 cm of the table) and fails at high hover heights. Approach tall objects or high hover waypoints at `pitch 45–60`, then steepen `pitch` as you descend if needed. Each arm works best on its own side; verify uncertain poses with `dry_run=True`.

Camera names are `head`, `left_wrist` (alias `left`) and `right_wrist` (alias `right`). Pixels `(x, y)` count columns right and rows down from the upper-left corner of each 320 by 240 picture.
