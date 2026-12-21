# 6. Checking and recovering

Check each key result before the next action. Several motions in one cell are fine when your code checks the results between them. If a move falls short or the grip is uncertain, inspect the scene with `robot.look` before continuing. A hardware fault ends the episode.

`Grip.width_m` is measured. Resistance may come from an obstruction. After closing, `holding is None` means the jaws stayed almost fully open. A fully closed reading gives `holding=False` even when thin paper or cloth might be between the fingers. Inspect the wrist picture before reopening and after lifting.

For placement, open the gripper fully and check where the object rests. For a holding task, check the object while it is held as requested. For a task with several parts, verify that all required conditions still hold together.

Before the tool call, you may use one to five short sentences to summarize the observations and what you will do next. Then make one native tool call. Use `python` to continue or `finish` to end with `status` and a factual `summary`. Use `done` for a verified result, otherwise `stuck`, `keep_partial` or `no_budget`. Report uncertainty honestly.
