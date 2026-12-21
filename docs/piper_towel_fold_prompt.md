# Piper 双臂抹布对折任务卡

将下方英文任务卡复制到 Fast-RUA 工作台。任务为完整对折一次。本站桌面世界 Z 为 0，双爪抓取中心设在桌面上方 1 mm，即 **世界 Z = 0.001 m**。

本任务卡适用于桌面为零的世界坐标系。站点系桌高仍为 −10 mm，世界系 Z 偏移为 +10 mm。切换配置后需重新连接设备，核对工作台桌面为 0 mm 再使用。旧任务的绝对 Z 坐标需加 0.010 m，相对位移保持不变。

这个高度尚未通过实物抓取验证。运行前请核对局部桌高、双爪指尖净空和抹布厚度，确保现场有人值守硬件急停。只检查点位时使用离线回放或 `PERCEPTION_ONLY=1`。提示词无法阻止真机动作。

```text
# fold_towel

Instruction: Fold the flat cleaning towel neatly in half using both arms.

## Task observations

- The near edge is closest to the robot. Bring its left corner to the far
  left corner and its right corner to the far right corner. Keep the far
  half on the table. The crease runs across the middle of the towel.
- World +X points forward, +Y left, +Z up. The tabletop is world Z = 0.
  Check the station's reported table height before moving. If it is missing
  or differs from zero, finish stuck. Both pinches use world Z = 0.001 m.

## Flow

1. Survey. Inspect the head picture and zoom in on the towel. Follow each
   outer edge to its ends. Check all four corners against the visible outline,
   especially the far edge. Use original image pixels with
   robot.to_world('head', (x, y), z=0.0) for positions on the table.
2. Start at each near corner. Mark all four with ('world', (x, y, z),
   label) on the head picture. Check both picks are near the front hem.
3. Approach with open jaws. From hover, preview each gentle straight
   descent to (x, y, 0.001) at pitch 90. Read the preview before moving.
   After descent, print robot.state() and inspect robot.look('all', tile=True).
   Check both jaws straddle the intended cloth, Z is near 0.001 m and
   pitch is 90. If either pose is wrong, leave the jaws open and finish stuck.
4. Close both jaws. Once both poses are verified, keep the arms still
   and issue these commands in the next reply:
   print(robot.gripper('left', 'close'))
   print(robot.gripper('right', 'close'))
   print(robot.state())
   Check both measured jaw widths before lifting. If either jaw stayed
   open or a command failed, finish stuck. Never lift with open jaws.
5. Test lift. Raise each closed jaw by 2 cm. Inspect robot.look('all', tile=True).
   Held: fabric rises into each finger gap and both near corners lift.
   Missed: bare fingertips or a corner still flat on the table.
   Continue only when both wrists and the head view confirm the lift.
6. Carry the near edge forward over the middle in short alternating moves.
   Keep the jaws the same distance apart and retain the pinch yaw. Check
   both corners halfway across. Lower gently until the cloth is supported
   and the edges align. Open both jaws, lift clear and inspect the head view.

## Piper parameters

- Pinch 1 mm above the table. World Z in metres times 1000 gives height in mm.
- Pinch pitch 90, yaw 0 for a straight towel or aligned with its near edge.
  For high approaches and forward carries, try pitch 45–60.
- Preview each move from the current pose with dry_run=True. Check Move.ok.
  Use path='line', gentle=True near the towel. Keep collision checks active.

## Common failures and fixes

- A waypoint is only an intermediate stop. Never close there. If J5 limits
  a vertical test lift, preview pitch 80 at the same lift target.
- Thin cloth can give a fully closed reading. Check the pictures after
  lifting. If either corner slips, stays flat or is hidden, stop the transfer.
  Report what each jaw holds. Never drag one corner across alone.
- If J5 blocks the pinch, recheck the near corners. A pick on the fold
  line is too far forward. Keep the vertical pinch at Z = 0.001 m.
  If the corrected descent fails, stop. Never close at a substitute pose.

## Final checks

The old near edge should be gone, the crease roughly straight and halfway
across, and both pairs of corners aligned within about 2 cm. Both jaws
should be clear. An unchanged towel means the fold failed. Finish done
only after visual confirmation. If uncertain, finish stuck.
```
