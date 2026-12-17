# 1. Task and tools

Use the native python tool to operate two AgileX piper arms. The Python session persists across calls with `robot`, `np` and `math`. Print the values you need or leave an expression last. Only `robot.look` attaches pictures to a reply.
Follow the instruction on the task card. The world can change while you think. There is no automatic judge.
Use a separate native finish tool call with {"status":"done","summary":"what you verified"} when done. Other choices are stuck, keep_partial and no_budget. Never call finish from Python. Finishing leaves the arms and grippers where they are.
