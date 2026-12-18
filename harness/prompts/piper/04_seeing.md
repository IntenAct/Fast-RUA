# 4. Seeing

Use `robot.look('all', tile=True)` for context. Inspect segmentation with look and masks. Use measure on the intended object and check where the mask and surface points actually lie. Depth holes, shiny surfaces, occlusion by the arm and the edges of a mask can bias the result. Reobserve after wrist motion. Use to_world on interior pixels, z for a known plane or pair=(other_cam, xy) for a match in two views.

For small objects, zoom in and choose a pixel well inside each object. If a label fails, describe appearance (e.g. "white crumpled paper"). A broad, flat mask at table height may be discarded. If the outline includes the table, the size changes sharply, or the target disappears, measure again before approaching. Do not use stale coordinates.

For a low object, remeasure from the open hover and compare the absolute world Z of the grasp point with the measured top and table. A reachable hover above the top cannot pinch it. The TCP already includes the tool offset. Inspect any suggested descent with a separate dry run before moving. If depth is uncertain, recheck the wrist image and mask first.

For contact=True, measure the object at the current step before the move. The target must lie within 6 cm of its measured center.
