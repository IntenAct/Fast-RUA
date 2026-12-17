# piper geometry

The joint transforms and limits come from AgileX [agx_arm_urdf](https://github.com/agilexrobotics/agx_arm_urdf/tree/f6642ce0d7872c686f29c99e9e10cd23d1d49313/piper/urdf)
at f6642ce0d7872c686f29c99e9e10cd23d1d49313, under the included MIT license.
The two arms instantiate this same six-axis model. The URDF omits meshes, inertias
and actuated fingers. The standard grasp center is 4.5 + 138 mm along link6 Z.
Geometry settings replace the nominal tip distance and rotate a nonstandard
mount about the flange normal. Verify both against the physical pads.
The separate collision model includes the full finger travel and any configured camera mounts.

When two boxes on the same arm overlap, the checker refines selected pairs
with convex outer hulls in `clearance.json` (millimetres). Pairs without both
hulls retain the box result, as do the table, site obstacles, cameras and all
inter-arm pairs. Folded recovery checks collision clearance at the commanded
target and measured handoff only. A still-folded peer may have a smaller
shoulder-to-pitch gap. The software does not check the starting pose,
intermediate positions or differences in progress between arms during
recovery. Passing the endpoint checks cannot establish clearance along
the motion. The two CAN buses can deliver their commands at different times.
