# Adapting Fast-RUA to a New Physical Robot

This guide explains how to bring up **Fast-RUA** on a **new physical robot arm or dual-arm platform** (e.g., UR, xArm, Kinova, Flexiv, ARX, YAM, SO-101, or a custom ROS 2 / RPC manipulator) by writing a clean, isolated adapter under `harness/src/rua_harness/real/<your_robot>/` while keeping the core 3D perception & runtime harness intact.

> **TL;DR workflow**
> 1. **Start small**: use **`Fast-RUA-4B-SFT`** or **`Fast-RUA-9B-SFT`** (`SPEC_METHOD=none`, single GPU) for initial bring-up and simple pick-and-place (PnP) — faster iteration, lower latency, fewer GPUs. Scale up to **`Fast-RUA-27B-Real`** once calibration and PnP are solid.
> 2. **Calibrate cameras first**: verify intrinsics `K`, extrinsics (`T_base_camera`, `T_flange_camera`), TCP offset, and `table_z_m` in **read-only mode** before enabling any robot motion.
> 3. **Keep the core harness untouched**: reuse `runtime/`, `kernel/`, `vision/`, and `benches/armhost.py` as-is; add a new self-contained adapter package `real/<your_robot>/` (using `real/franka/` as your reference template for single-arm robots, or `robot/proxy.py` + `benches/robotwin/` for the dual-arm API contract) that preserves the exact `robot.*` API the model was trained on.
> 4. **Use an AI coding agent with staged safety gates**: generate the new adapter incrementally (read-only check → tiny free-space motion → 3D perception dry-run → closed-loop PnP).

---

## 1. Model Selection: Start with `4B` / `9B` for Simple Pick-and-Place

You do **not** need a multi-GPU cluster or a 27B checkpoint to verify a new robot rig or run simple tabletop pick-and-place. Start with the lightweight checkpoints first:

| Model | Backbone | Typical Single-Host GPU Budget *(vLLM + SAM3)* | Optional DFlash Draft Model | Recommended Use |
| :--- | :--- | :--- | :--- | :--- |
| **[Fast-RUA-4B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT)** | Qwen3.5-4B | **1× 16–24 GB GPU** (e.g., RTX 4090 / L4) | [`z-lab/Qwen3.5-4B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash) *(DFlash v1, `block_size=16`)* or `SPEC_METHOD=none` | First bring-up, fast debugging, simple single-object PnP & basic sorting |
| **[Fast-RUA-9B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT)** | Qwen3.5-9B | **1× 24–48 GB GPU** (e.g., RTX 4090 / A6000 / L40S) | [`z-lab/Qwen3.5-9B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash) *(DFlash v1, `block_size=16`)* or `SPEC_METHOD=none` | General tabletop PnP, multi-object manipulation, stronger 3D precision on 1 GPU |
| **[Fast-RUA-Qwen4-35B-A3B-SFT](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT)** | Qwen4-35B-A3B *(MoE, 3B active)* | **1× 80 GB GPU** (or 2× 48 GB) | `SPEC_METHOD=none` | Fast MoE decoding with stronger reasoning than 9B |
| **[Fast-RUA-27B-Real](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real)** / **[27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL)** | Qwen3.8-27B | **1× 80–141 GB** (H100/B200) or **2× 48 GB** (`TP=2`) in BF16 *(or **1× RTX 4090/5090** with NVFP4 / 4-bit quantization)* | [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) *(DFlash2, `block_size=8`)* or `SPEC_METHOD=none` | Complex long-horizon tasks, upright reorientation, articulated drawers, visual reasoning |

> **Serving note for `4B` / `9B`**:
> - For the quickest initial bring-up (no extra draft download), run standard vLLM with **`SPEC_METHOD=none VLLM_GPUS=0`** — 4B/9B already decode fast on a single GPU.
> - For extra speculative decoding speedup on `4B` / `9B`, Z-Lab provides official **DFlash (v1)** draft models ([`z-lab/Qwen3.5-4B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash) and [`z-lab/Qwen3.5-9B-DFlash`](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash), `DFlashDraftModel`, `block_size=16`; do **not** mix them with `Qwen3.8-27B-DFlash2`). They can be served with a DFlash-enabled vLLM (`SPEC_METHOD=dflash DRAFT_MODEL=./checkpoints/Qwen3.5-4B-DFlash NUM_SPECULATIVE_TOKENS=7` or `15`) or SGLang (`--speculative-algorithm DFLASH`).
> - If your robot workstation has no GPU, run vLLM + SAM3 on a separate GPU host via `examples/eval/start_eval_server.sh` and tunnel with `examples/eval/connect_remote_server.sh` (see [Mode B in `real_robot.md`](real_robot.md#mode-b--split-clientserver-allow_motion1-omit-model_path)).

```bash
# Example: serve Fast-RUA-4B-SFT (or Fast-RUA-9B-SFT) on a single GPU with SAM3
huggingface-cli download Haodong082399/Fast-RUA-4B-SFT --local-dir ./checkpoints/Fast-RUA-4B-SFT

# Option 1: standard vLLM (simplest for initial bring-up)
MODEL_PATH=./checkpoints/Fast-RUA-4B-SFT \
SPEC_METHOD=none \
VLLM_GPUS=0 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
TEMPERATURE=0.35 TOP_P=0.9 \
  bash examples/eval/start_eval_server.sh

# Option 2: with official DFlash v1 acceleration (requires DFlash-enabled vLLM or SGLang)
huggingface-cli download z-lab/Qwen3.5-4B-DFlash --local-dir ./checkpoints/Qwen3.5-4B-DFlash
MODEL_PATH=./checkpoints/Fast-RUA-4B-SFT \
DRAFT_MODEL=./checkpoints/Qwen3.5-4B-DFlash \
NUM_SPECULATIVE_TOKENS=7 \
VLLM_GPUS=0 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
TEMPERATURE=0.35 TOP_P=0.9 \
  bash examples/eval/start_eval_server.sh
```

---

## 2. Step Zero: Camera Calibration & Coordinate Alignment

Fast-RUA's 3D harness (`robot.find`, `robot.measure`, `robot.to_world`, `robot.to_pixel`) turns 2D camera masks and depth maps into **3D metric coordinates in the robot base frame**. Any calibration error translates 1-to-1 into grasp offset, regardless of model scale. **Complete and verify calibration before enabling any robot motion.**

### Required Geometric Conventions

Match these exact conventions (used across all Fast-RUA checkpoints and [`harness/src/rua_harness/benches/pose.py`](../harness/src/rua_harness/benches/pose.py)):

1. **Robot base / world frame (meters, right-handed)**:
   - `+X` forward (from robot base toward the workspace)
   - `+Y` left
   - `+Z` up
   - **Dual-arm rigs**: define **one shared world frame** for both arms with calibrated base transforms (`T_world_base_left`, `T_world_base_right`, e.g., centered between the two bases or anchored at the left base) so `robot.goto("left", ...)`, `robot.goto("right", ...)`, and 3D perception (`robot.find` / `robot.measure`) all live in the exact same coordinate frame.
2. **Tool orientation (`pitch`, `yaw`, `roll` in degrees)**:
   - Tool rotation columns are `[approach, finger_line, approach × finger_line] = Rz(yaw) @ Ry(pitch) @ Rx(roll)`.
   - `pitch = 0°` points horizontally forward (`+X`); `pitch = 90°` points straight down (`-Z`, default top-down grasp).
   - When pointing straight down (`pitch = 90°`), `yaw = 0°` closes fingers along `Y` (left–right) and `yaw = 90°` closes fingers along `X`.
   - Map your robot's native flange/EE rotation convention cleanly to and from `benches/pose.py`'s `rotation_of()` / `angles_of()` inside your adapter — never ask the VLM to guess your vendor's Euler convention.
3. **TCP offset (`flange → grasp point`)**:
   - Measure the exact transform from the robot flange to the **center between the open finger pads** (e.g., `0.15 m` along flange `+Z` on FR3 + Robotiq 2F-85).
   - If your parallel-jaw linkage advances or retracts along the approach axis when closing (like the Robotiq 2F-85's `13.6 mm` pad advance), compensate inside the controller on `open → close` so the pads close in place without pressing into the table.
4. **Camera intrinsics (`K`) and extrinsics (`4×4` homogeneous transforms, meters)**:
   - Use **OpenCV optical frame** (`+X` right, `+Y` down, `+Z` forward along optical axis) for every camera.
   - **External / head camera(s)**: calibrate eye-to-hand **`T_base_camera`** (or **`T_world_camera`** on dual-arm rigs, covering both arms' workspaces; camera optical frame → base/world frame).
   - **Wrist camera(s) (recommended)**:
     - **Single-arm**: calibrate eye-in-hand **`T_flange_camera`** (camera optical frame → flange frame). On every frame capture, read live FK `T_base_flange` and compute `T_base_camera = T_base_flange @ T_flange_camera`.
     - **Dual-arm**: calibrate **both wrist cameras independently** — **`T_left_flange_camera`** (`left_wrist`) and **`T_right_flange_camera`** (`right_wrist`) — and compose each with its own arm's live FK in the shared world frame (`T_world_left_flange @ T_left_flange_camera` and `T_world_right_flange @ T_right_flange_camera`). Do **not** assume the two wrist mounts are exact mirrors without calibrating both.
   - **Resolution consistency**: if you resize raw frames (e.g., `1280×720 → 640×360`), scale `K` (`fx, cx` by `W_out/W_in`; `fy, cy` by `H_out/H_in`) and resize RGB + depth identically. If a wrist camera is physically mounted upside-down and rotated `180°`, rotate both RGB and depth together and update `K` / `T_flange_camera` consistently.
   - **Depth & supported camera hardware**: aligned metric depth in meters along the optical axis. Our reference physical FR3 setup uses **two Stereolabs ZED RGB-D cameras** (`over_shoulder` + `wrist`, via `pyzed` in `NEURAL` depth mode; see [`real/franka/zed_worker.py`](../harness/src/rua_harness/real/franka/zed_worker.py)), while new-robot adapters can use **any calibrated RGB-D camera** (Stereolabs ZED, Intel RealSense D435i/D405, Orbbec, etc.). If you only have RGB cameras, mount at least **two calibrated views** so `robot.to_world(..., pair=...)` can triangulate.
5. **Table height & safety bounds**:
   - Measure the physical tabletop height **`table_z_m`** in robot-base meters (by gently jogging the open TCP to touch a known block/table or reading calibrated marker height).
   - Enforce a hard **`table_guard`** floor and workspace `[x_min..x_max, y_min..y_max, z_min..z_max]` box inside your controller before sending any command to hardware.

### Read-Only Calibration Verification Checklist (Zero Motion)

Before running a single move command, pass these three checks:

- [ ] **Forward projection (`to_pixel`)**: project the current TCP pose (both left and right TCPs on dual-arm rigs, plus 2–3 known base points / ArUco corners) into the external/head camera and every wrist camera image; overlay markers and confirm visual alignment within **`< 5–10 px`**.
- [ ] **Back-projection (`to_world`)**: click a known tabletop point and a known block top in the external/head view; confirm `z` matches `table_z_m` (within `±1 cm`) and `x, y` match a physical ruler measurement from the robot base/world origin.
- [ ] **Wrist FK pairing (each arm)**: move each arm manually (or in freedrive / teach mode) to two different poses and re-verify that `to_pixel` on that arm's wrist image (`wrist`, or both `left_wrist` and `right_wrist` on dual-arm rigs) still lands on the same tabletop landmark, and that `to_world` from `head`, `left_wrist`, and `right_wrist` agree within `±1–2 cm`.

---

## 3. Architecture: Keep the Core Harness Untouched, Add a New Adapter

`rua_harness` is designed so that **all VLM orchestration, sandboxed Python execution, and 3D perception are robot-agnostic**. When adding a new robot, **do not modify existing core modules or the existing Franka adapter** (`real/franka/`).

### What to Reuse Untouched vs. What to Create

| Layer | Path | Action | Responsibility |
| :--- | :--- | :--- | :--- |
| **Episode runtime & LLM loop** | `harness/src/rua_harness/runtime/` | **Keep untouched** | Conversation loop, image windowing, `Session` base class, logging & records |
| **Sandboxed Python kernel** | `harness/src/rua_harness/kernel/` | **Keep untouched** | Persistent `python(code)` worker sandbox & IPC wire protocol |
| **3D perception & overlays** | `harness/src/rua_harness/vision/` | **Keep untouched** | SAM3 HTTP client, `DepthView` back-projection, stereo rays, mask/grid overlays |
| **Shared arm host & pose math** | `harness/src/rua_harness/benches/armhost.py`, `pose.py` | **Keep untouched** | `find`/`measure`/`to_world`/`to_pixel`/`look`, `pitch`/`yaw`/`roll` rotation math |
| **Existing Franka real adapter** | `harness/src/rua_harness/real/franka/` | **Keep untouched** | Verified physical single-arm RGB-D reference template |
| **Serving & eval common helper** | `serving/`, `examples/eval/_common.sh` | **Keep untouched** | Mode A (one-click SAM3 + vLLM + gateway) & Mode B (remote server) |
| **Your new robot adapter** | `harness/src/rua_harness/real/<your_robot>/` | **Create new** | Hardware driver, camera reader, `Host`, `Proxy`, `Session`, CLI entry |
| **Your robot prompt** | `harness/prompts/<your_robot>/` | **Create new** | Copy `harness/prompts/franka/01-world.robolab.md` (or `harness/prompts/robolab/`) and update hardware facts only |
| **Your config template** | `harness/config/<your_robot>.example.json` | **Create new** | Calibrated `K`, `T_base_camera`, `T_flange_camera`, `table_z_m`, speed cap, robot IP/port |
| **Your launch script** | `examples/eval/eval_<your_robot>.sh` | **Create new** | Copy `eval_franka_real.sh`, defaulting to read-only `--check` unless `ALLOW_MOTION=1` |

### Choosing a Reference Template

- **Single-arm RGB-D manipulator** *(most common: UR5e/UR10e, xArm, Kinova Gen3, KUKA, Flexiv, ARX, YAM, SO-101)*:
  Mirror **`harness/src/rua_harness/real/franka/`** (`robolab_proxy.py`, `robolab.py`, `cameras.py`, `controller.py`, `table_guard.py`, `session.py`, `__main__.py`). Subclass `ArmHost` so you inherit `find`, `measure`, `to_world`, `to_pixel`, `look`, `image`, `depth`, and `camera` for free.
- **Dual-arm manipulator** *(e.g., dual-arm ALOHA / ARX / Piper / YAM bimanual tabletop rigs)*:
  Yes — Fast-RUA checkpoints are trained on both single-arm (LIBERO / RoboCasa / RoboLab) and **dual-arm** (RoboDojo / RoboTwin) traces. Use **`harness/src/rua_harness/real/franka/`** for physical safety rails (`allow_motion` gate, `table_guard.py`, `operator_stop.py`, `cameras.py`), paired with the dual-arm `robot.*` API contract (`arm="left"|"right"`) from **`harness/src/rua_harness/robot/proxy.py`** and **`harness/src/rua_harness/benches/robotwin/`** (`proxy.py`, `host.py`), and copy your prompt starting from `harness/prompts/robotwin/` or `harness/prompts/robodojo/`. Make sure to calibrate **both arm bases** in one shared world frame plus **both wrist cameras** (`left_wrist` and `right_wrist`).

### Minimal File Set in `harness/src/rua_harness/real/<your_robot>/`

1. **`controller.py`**: Thin driver around your robot SDK / ROS 2 / RPC:
   - `get_state()` → current TCP pose `T_base_tcp` (`4×4`), joint angles, gripper width / opening (`0..1`).
   - `move_tcp(T_base_tcp, speed_m_s)` → interpolates / executes Cartesian move with speed cap, workspace & `table_guard` check, and returns actual reached pose + whether motion was blocked/stopped.
   - `set_gripper(opening)` → opens/closes gripper and returns measured width / holding flag.
   - `home()` / `stop()` → safe return & immediate halt.
   - **Mandatory safety rails**: default `allow_motion=False` (read-only mode), process file lock (`fcntl.flock`), `calibration_review.status` gate, `table_z_m` floor, low default speed (`0.05–0.15 m/s` during bring-up), and `Ctrl+C` / `q` operator E-stop.
2. **`cameras.py`**: Captures synchronized RGB + metric depth (RealSense `pyrealsense2`, ZED `pyzed`, Orbbec, or ROS 2 topics) and wraps each view as a `rua_harness.vision.cameras.Camera` + `DepthView` paired with live `T_base_flange @ T_flange_camera` for wrist views.
3. **`host.py`**: Subclasses `ArmHost` (single-arm) or implements `dispatch(name, args, kwargs)` (dual-arm). Connects `goto`, `arc`, `gripper`, `home`, `wait`, `state` to `controller.py` and refreshes `cameras.py` on observation calls.
4. **`proxy.py`**: Exposes the **exact `Robot` method signatures** expected by Fast-RUA checkpoints (copy `real/franka/robolab_proxy.py` verbatim for single-arm, or `robot/proxy.py` for dual-arm):
   - Motion: `robot.goto(xyz=..., by=..., pitch=..., yaw=..., roll=..., grip=...)`, `robot.arc(...)`, `robot.gripper('open'|'close')`, `robot.home()`, `robot.wait(n)`
   - Perception & state: `robot.state()`, `robot.look(...)`, `robot.find(...)`, `robot.measure(...)`, `robot.to_world(...)`, `robot.to_pixel(...)`, `robot.image(cam)`, `robot.depth(cam)`, `robot.camera(cam)`, `robot.task`, `robot.things`
   - **Do not rename methods, change units (meters / degrees), or alter `pitch`/`yaw`/`roll` semantics** — keeping the API contract identical is what makes zero-shot transfer work without retraining.
5. **`session.py` + `__main__.py`**: Subclasses `rua_harness.runtime.session.Session` (`bench = "<your_robot>"`, `proxy = "rua_harness.real.<your_robot>.proxy"`, `open()`, `conclude()`, `close()`, `dispatch()`, `card()`, `start_pictures()`, `frames()`) and exposes a CLI with `--check` (read-only) and `--allow-motion` flags.

---

## 4. Using an AI Coding Agent to Write the New Harness

Because `rua_harness` has strict boundaries and a verified physical Franka adapter (`real/franka/`), an AI coding agent (Antigravity, Claude Code, Codex, Cursor, etc.) can scaffold and verify a new robot adapter very reliably — **provided you enforce isolation, freeze the API contract, and bring it up in stages**.

### Four Rules to Give Your AI Coding Agent

1. **Strict isolation**: forbid edits to `rua_harness/runtime/`, `rua_harness/kernel/`, `rua_harness/vision/`, `rua_harness/benches/`, and `rua_harness/real/franka/`. All new code must live under `real/<your_robot>/`, `prompts/<your_robot>/`, `config/<your_robot>.example.json`, and `examples/eval/eval_<your_robot>.sh`.
2. **Freeze the model-facing API**: require `proxy.py` to match `real/franka/robolab_proxy.py` (single-arm) or `robot/proxy.py` (dual-arm) and require all orientation conversions to go through `rua_harness/benches/pose.py`.
3. **Staged verification — never jump straight to closed-loop motion**:
   - **Stage A (Mock + Read-Only)**: build config loader, camera capture, FK state reader, `--check` CLI, and unit tests with mocked controller/cameras. Run `--check` on hardware and inspect the projected TCP overlay image before writing motion execution.
   - **Stage B (Safe Motion Smoke Test)**: add `table_guard`, workspace bounding box, speed cap (`0.05–0.10 m/s`), and `Ctrl+C`/`q` E-stop. Verify a tiny `±3 cm` relative `goto(by=...)` and `gripper('open'/'close')` in free space well above the table.
   - **Stage C (3D Perception Dry-Run)**: start SAM3 (`harness/scripts/sam3_service.sh`), run `robot.find` + `robot.measure` on one tabletop object in read-only mode, and compare the printed 3D `(x, y, z)` against physical measurement.
   - **Stage D (Closed-Loop Simple PnP with `4B` / `9B`)**: serve `Fast-RUA-4B-SFT` or `Fast-RUA-9B-SFT` (`SPEC_METHOD=none`, single GPU) and run a simple single-object pick-and-place instruction (e.g., *"Pick up the red cube and place it in the bowl."*). Inspect episode logs & images under `runs/`, tune any TCP/table offset, and only then move to `Fast-RUA-27B-Real` for harder tasks.
4. **Always inspect physical behavior visually**: keep one hand near the hardware E-stop during Stage B and Stage D; never let an agent disable `allow_motion` checks or `table_guard`.

### Copy-Paste Prompt Template for an AI Coding Agent

Replace the bracketed `[...]` fields and paste this into your AI coding agent inside the `Fast-RUA` repository:

```markdown
I want to adapt Fast-RUA to a new physical robot: [<ROBOT_NAME>, e.g. xarm7 / ur5e / piper / yam].

## Hardware Details
- Topology: [<single-arm | dual-arm (if dual-arm, provide T_world_base_left & T_world_base_right in one shared world frame)>]
- Arm(s) & SDK/ROS interface: [<e.g. UFactory xArm7 via xArm-Python-SDK at 192.168.1.200, or dual-arm ALOHA/YAM via ROS 2>]
- Gripper(s): [<e.g. parallel gripper, max opening 0.085 m, binary or continuous, TCP offset 0.17 m along flange +Z>]
- Cameras:
  - External / Head: [<e.g. Stereolabs ZED or Intel RealSense D435i / Orbbec, serial XXX, RGB-D 640x360 or 640x480, calibrated T_base_camera / T_world_camera in <path>]
  - Wrist (single-arm) OR Left & Right Wrists (dual-arm — calibrate BOTH independently):
    - [<single-arm: e.g. ZED Mini / RealSense D405 / D435i, serial YYY, calibrated T_flange_camera in <path>, mounted normal/rotated 180 deg>]
    - [<dual-arm: left_wrist serial YYY (T_left_flange_camera) + right_wrist serial ZZZ (T_right_flange_camera)>]
- Workspace & safety: table_z_m=[<e.g. 0.02>], safe XYZ box=[<x: 0.25..0.65, y: -0.35..0.35, z: 0.03..0.55>], max bring-up speed=0.08 m/s.

## Hard Constraints
1. DO NOT modify any existing files in `harness/src/rua_harness/runtime/`, `kernel/`, `vision/`, `benches/`, or `real/franka/`. Keep the existing harness completely intact.
2. Create a new self-contained adapter package under:
   - `harness/src/rua_harness/real/<robot_name>/` (`controller.py`, `cameras.py`, `host.py`, `proxy.py`, `session.py`, `__main__.py`)
   - `harness/prompts/<robot_name>/` (copied from `harness/prompts/franka/01-world.robolab.md` and `02-seeing.robolab.md`, updating only hardware-specific facts)
   - `harness/config/<robot_name>.example.json`
   - `examples/eval/eval_<robot_name>.sh` (sourcing `examples/eval/_common.sh`, defaulting to read-only `--check` unless `ALLOW_MOTION=1`)
3. Use `harness/src/rua_harness/real/franka/` (`robolab.py`, `robolab_proxy.py`, `session.py`, `table_guard.py`) as the reference template (for dual-arm robots, pair its safety rails with the dual-arm `robot.*` API in `robot/proxy.py` and `benches/robotwin/`).
4. Keep the exact model-facing `robot.*` API contract (`goto`, `arc`, `gripper`, `home`, `wait`, `state`, `look`, `find`, `measure`, `to_world`, `to_pixel`, `image`, `depth`, `camera`, `task`, `things`) and use `rua_harness.benches.pose` (`rotation_of`, `angles_of`) so Fast-RUA checkpoints transfer zero-shot.
5. Enforce safety in `controller.py`: `allow_motion=False` default, `calibration_review` check, `table_guard` z-floor, workspace bounds, low speed cap, `fcntl.flock` single-process lock, and `Ctrl+C` stop.

## Staged Execution Plan (Stop and ask me to verify hardware between stages)
- Stage A: Implement config, cameras, read-only state/FK reader, `--check` CLI, and mock unit tests. Save an image with current TCP projected via `to_pixel` so I can verify calibration before any motion.
- Stage B: Implement guarded motion primitives (`goto`, `gripper`, `home`) and provide a minimal free-space ±3 cm smoke test script.
- Stage C: Verify SAM3 `robot.find` + `robot.measure` in read-only mode on a tabletop object and print its 3D coordinates in base frame.
- Stage D: Wire `examples/eval/eval_<robot_name>.sh` and give me the exact command to test a simple pick-and-place task using `Fast-RUA-4B-SFT` / `Fast-RUA-9B-SFT` (`SPEC_METHOD=none`, single GPU).
```

---

## 5. Common Pitfalls When Bringing Up a New Robot

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Grasp consistently misses by 1–3 cm in `X/Y/Z` | Calibration drift, unscaled `K` after resizing, or wrong TCP axial offset | Re-run the Stage A `to_pixel` / `to_world` read-only check; confirm `K` matches resized resolution and flange-to-pad-center offset is exact |
| Gripper approaches sideways / upside-down or spins `180°` | Vendor flange frame ≠ `benches/pose.py` (`[approach, finger_line, cross]`), or wrist home `yaw` wraps around `0°/360°` | Map flange axes explicitly to `rotation_of(pitch, yaw, roll)` in `controller.py`; document your arm's safe home `yaw` window in `prompts/<your_robot>/` |
| Wrist view looks inverted or depth doesn't align with RGB | Camera mounted upside-down (only RGB rotated, not depth/K) or unaligned depth stream | Enable hardware RGB-depth alignment; if rotating `180°`, rotate RGB and depth together and update `K` (`cx' = W - 1 - cx`, `cy' = H - 1 - cy`) and `T_flange_camera` |
| Fingers press into table when closing | `table_z_m` too low or parallel-jaw linkage advances forward on close | Re-measure `table_z_m`, tighten `table_guard`, and add axial pad-advance retraction on `open → close` if your gripper extends when closing |
| High latency or GPU OOM on workstation | Running **BF16** `27B` + SAM3 on a `<48 GB` GPU | Start with **`Fast-RUA-4B-SFT`** or **`Fast-RUA-9B-SFT`** (BF16 on 1× 24 GB GPU), run **`27B` with NVFP4 / 4-bit quantization** (fits on a single RTX 4090 24 GB or RTX 5090 32 GB), or offload serving via Mode B (`start_eval_server.sh` + `connect_remote_server.sh`) |
