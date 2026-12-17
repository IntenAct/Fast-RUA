# 4. Seeing

Use `robot.look('all', tile=True)` for context. Inspect segmentation with look and masks. Use measure on the intended object and check where the mask and surface points actually lie. Depth holes, shiny surfaces, occlusion by the arm and the edges of a mask can bias the result. Reobserve after wrist motion. Use to_world on interior pixels, z for a known plane or pair=(other_cam, xy) for a match in two views.

For contact=True, measure the object at the current step before the move. The target must lie within 6 cm of its measured center.
