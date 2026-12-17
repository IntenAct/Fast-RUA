# %% Project both grasp points onto the same frozen RGB-D observation.
# ruff: noqa: F821 -- The Fast-RUA kernel supplies robot.
state = robot.state()
marks = [("world", state.left.at, "L"), ("world", state.right.at, "R")]
for cam in ("head", "left_wrist", "right_wrist"):
    print(cam, "TCP pixels", robot.to_pixel(state.left.at, cam), robot.to_pixel(state.right.at, cam))
robot.look("all", marks=marks, tile=True)
print("head center", robot.to_world("head", (160, 120)))
# %% Use the task as a SAM3 text prompt. The reserved task 'projection' skips segmentation.
target = robot.task.instruction
if target != "projection":
    masks = robot.find("head", target)
    print(masks)
    assert masks, "No matching head mask"
    item = robot.measure(masks[0], cams=["head"])
    print(item)
    print("world center (m)", item.center)
    print("depth at mask centroid", robot.to_world("head", masks[0].centroid))
    robot.look("head", masks=masks, marks=[("world", item.center, "center")])
