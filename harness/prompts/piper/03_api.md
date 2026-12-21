# 3. Python API

Arms are `'left'` and `'right'`. Cameras are `'head'`, `'left_wrist'` (`'left'`) and `'right_wrist'` (`'right'`). Optional parameters after `*` are keyword-only.

- `robot.task`, `robot.state()`. Access `.left` and `.right` on the state, then `.at`, `.angles`, `.joints`, `.gripper`, `.holding`, `.width_m`.
- `robot.goto(arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, path='auto', dry_run=False, contact=False, gentle=False)` returns a `Move`. Omitted `xyz` uses the current point; `by` adds a displacement. Omitted angles keep the last executed aim. `grip` starts with the move.
- `robot.arc(arm, center, angle, *, axis=(0, 0, 1), grip=None, speed=None, dry_run=False)` rotates the grasp point and hand around a world axis through `center` (up to ±180°). Positive Z turns forward (+X) toward left (+Y). `speed` is in m/s and capped by the site.
- `robot.gripper(arm, opening)` accepts `'open'`, `'close'` or `0..1` (0 closed, 1 open). Returns a `Grip`.
- `robot.home(arm='both')` returns selected arms to episode start joints and keeps gripper commands. `robot.wait(n)` holds for 1 to 200 action steps.
- `robot.look(cams='head', *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None)` attaches pictures (`cams`: name, list, or `'all'`). `robot.image(cam='head')` returns RGB `(240, 320, 3)` uint8. `robot.depth(cam='head')` returns aligned float32 optical depth in metres (`NaN` for holes).
- `robot.camera(cam='head')`, `robot.to_pixel(xyz, cam='head')`, `robot.to_world(cam, xy, *, z=None, pair=None)`. Read `Spot.xyz` and any warning.
- `robot.find(cam='head', text=None, *, at=None, points=None, labels=None, box=None)` segments with SAM3 and returns a list of `Mask`. `robot.measure(target, *, cams='auto')` accepts text, a `Mask`, a list of `Mask`, `(cam, xy)`, or a previous `Thing`, and returns a `Thing` (`.center`, `.top`, `.size`, `.grip_yaw`, `.on_z`, `.views`, `.masks`). `robot.things` lists previous measurements.

Result formats and fields:
```
Move right: at (0.393, -0.129, 0.236) pitch 60 yaw 0 roll 0  ±1 mm 0°  6 steps (line)  [194 steps left]
Grip right: closed on something ~4.2 cm wide (holding)  6 steps  [188 steps left]
Thing#1 'red carton'  center (0.399, -0.134, 0.077)  top 0.127  size 0.055×0.045×0.100  grip_yaw -74°  on z 0.027  2 views (head, right_wrist)
Mask#1 head 'red carton' score 0.91  centroid (220, 160)  box (203, 137)-(236, 185)  840 px
Spot (0.399, -0.134, 0.077) from head (220, 160) on the depth picture  (~2.5 mm per pixel)
```
`Move.ok` requires the target to be reached without a block or a drop. Inspect `.at`, `.angles`, `.blocked`, `.lag_mm`, `.dropped`, `.notes` and `.steps_left`. A dry run reports reachability without moving.

An uncaught exception skips the rest of the cell. `NotExecuted` means the request was refused before moving. `Blocked` means the arm stalled or fell too far behind its command, an opening left the fingers caught on what they held, or a close was refused after the open fingertips were held up. `Dropped` signals a suspected slip during a carry. These are subclasses of `RobotError`. Bad arguments raise `ValueError`. Using a missing measurement's position raises `NotFound`.
