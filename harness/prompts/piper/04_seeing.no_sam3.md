# 4. Seeing

Use `robot.look('all', tile=True)` for context, then inspect individual views. Segmentation is disabled. Pick interior pixels on visible surfaces and back-project depth with to_world. Use z for a known plane or pair=(other_cam, xy) for the same point in two views. Depth holes, shiny surfaces, edges and the robot's own pixels can be unreliable. Check a second view. Reobserve after wrist motion. Use only RGB for uncalibrated views.
