# Fast-RUA 双臂 AgileX piper

控制、规划和 CAN 连接都由运行 `rua_harness.real.piper` 的进程持有。两个机械臂共享一个 50 Hz 控制线程。Python 工具仍在 Fast-RUA 的隔离内核里执行，每台 RealSense 用一个采集子进程。模型网关和可选的 SAM3 可以独立部署。启动 piper 不需要 PEAR 服务或源码。

**退出不会发送失能帧。** 正常结束、`q`、`Ctrl+C`、`SIGTERM` 和模型的 `finish` 均不会自动开爪、回零或断电。现场应按电机仍带电处理。软件停止需要控制线程、CAN 和驱动器仍能响应，不能取代现场急停。进程崩溃、`SIGKILL` 或断连时无法保证刹停。停机与支撑双臂按现场规程执行。

## 局域网真机工作台

[前端源码](../harness/piper-ui/src)和编译产物随仓库分发。工作站需要 OpenSSL 和下文的 piper 环境。已装过旧版环境的机器只需补装 aiohttp。日常使用无需 Node.js 或相邻的 pear 仓库。

**默认启动即会操作真机，无需打开网页。** 先完成下文的设备配置、标定、只读检查和现场验收。升级前在旧工作台停止任务、核对现场并释放控制，再在原终端按 Ctrl+C 退出。每次启动前确认双爪空载、双臂运动范围内无人且无障碍、现场有人值守且物理急停可用。需要先检查现场或只管理推理服务时，使用 `./start-piper --manual`，启动时不连接设备。

```bash
# 已有旧环境时执行一次
uv pip install --python .venv-piper/bin/python aiohttp==3.14.4
# 确认现场安全后，在仓库根目录启动。双臂将使能、开爪并回零
./start-piper
```

**工作台免登录，能访问端口的设备都可查看画面和记录、修改设置并取得空闲控制权。** 浏览器打开终端列出的 `https://<工作站 IPv4 地址>:18801`。本机可以使用 `https://127.0.0.1:18801`。控制台监听所有 IPv4 接口，仅在受信任的局域网开放工作台端口，避免映射到公网。默认生成自签名证书，首次访问时在工作站运行下方命令，核对浏览器证书的 SHA-256 指纹。也可以在启动前指定 `RUA_TLS_CERT` 和 `RUA_TLS_KEY` 使用自己的证书和私钥。

```bash
openssl x509 -in harness/config/.piper-web/cert.pem -noout -fingerprint -sha256
```

一次只允许一个控制页面，其他页面仍能请求停止。刷新、重连网页或重启推理服务都不会重复使能或回零。重启工作台进程会再次执行默认启动动作。

### 配置和启动推理

1. 在工作台「推理服务」下拉框选择本地 Fast-RUA 4B、9B 或已配置的远端模型。工作台按 `~/models/Fast-RUA-4B-SFT` 和 `~/models/Fast-RUA-9B-SFT` 下的 `config.json` 识别模型。新下载后刷新页面。首次使用默认 4B，之后沿用已保存的配置。
2. 本地模式选择 vLLM 的 GPU 编号，可多选。需要 SAM3 时填写权重和 GPU。单卡共用时建议将显存利用率降到 0.65。网关的上游地址留空即可转发到本机 vLLM。如需覆盖，填写完整的 `/v1/chat/completions` 地址，上游须提供对应的 `/v1/models` 接口。
3. 远端模式填写带 `/v1` 的 API Base 和实际模型名。SAM3 地址单独配置，留空使用本地服务。保存后点击「检查连接」。务必确认接收方有权接收指令、图像及工具输出。密钥按远端地址单独保存，地址切换后不会沿用其他地址的密钥。
4. 「保存配置」写入 `harness/config/piper.web.local.json`，证书、私钥和远端 API Key 位于 `harness/config/.piper-web/`，均不纳入 Git。已启动进程保留当前参数。需要切换时使用「保存并重启推理服务」。修改网页端口后在工作站手动重启工作台。
5. 「服务管理」可启动、停止或重启各项本地服务，并查看 GPU、日志和健康状态。工作台和「服务管理」共用一个启停按钮。点击「启动推理服务」按配置启动本地进程。启动中或仍有托管进程运行时，按钮切换为「停止推理服务」，可取消启动并关闭工作台托管的 vLLM、网关和 SAM3。网关和模型分别检查。远端和其他终端启动的进程只能复用或检查。运行任务时锁定服务及配置操作。服务日志在 `runs/piper-web/logs/`，请求记录可能包含图像和模型输入。

工作台切换本地模型会立即保存模型名、目录、GPU 和显存利用率，并清空网关上游地址以使用本机 vLLM。4B 使用 GPU 0，显存利用率为 0.85，与本机 SAM3 共用 GPU 0 时为 0.65。9B 使用 GPU 0、1 双卡张量并行，显存利用率为 0.74。已有托管服务时点击「重启推理服务并应用配置」使切换生效。需要自定义参数时，在「系统设置」选择模型并调整后再保存。只选用可信模型和权重。

### 上下文长度

每个任务单独建立会话。模型的上下文窗口由系统提示、任务、图片、历史回复、工具结果和本轮预留的生成 token 共同占用。长任务反复尝试逆运动学时，即使图片数量没有触及上限，也可能因文字累积而超限。

本地 4B 默认上下文长度为 65,536，最大生成量为 8,192。图片窗口默认最多 20 张，超限后缩减至最多 14 张。已保存的设置优先。旧工作台可在「系统设置」将「上下文长度」改为 `65536`，任务结束后点「保存并重启推理服务」。这不会重启工作台或触发回零。外部服务需在其启动端调整。若显存不足，根据 vLLM 日志的 `GPU KV cache size` 和模型支持的上限调低该值。命令行可用 `MAX_MODEL_LEN` 覆盖默认值。

如果 vLLM 拒绝请求并报告上下文超限，任务会以 `gateway_error` 结束。工作台不会自动压缩历史工具结果或重试。可在「历史记录」查看原始记录。

### 操作与停止

工作台启动时检查三路相机、标定、固件和双臂反馈。根据 J2、J3 的实测位置判断是否需要折叠恢复，在首次驱动动作前预检恢复目标、双爪打开和完整回零路径。仅在已有恢复范围内处理下垂，必要时对单臂或双臂执行恢复。随后使能或接管双臂，按实际保持姿态重新规划，依次打开双爪并将两臂各六个关节回到零位。完成后检查电机、夹爪反馈和保持状态，保留预览与控制权。折叠恢复只检查端点与交接，已经发给驱动器的目标在取消后可能继续执行。

1. 查看网页和终端提示，核对双臂、夹爪、相机和三维姿态与实物一致。启动失败不会自动重试。请现场核对设备状态、释放控制并排查具体报错。需要在其他工具中检查时，应先释放工作台持有的设备。
2. 使用 `--manual` 或释放后，点击「连接设备」进入只读预览，再单独确认「使能双臂」。手动使能不执行折叠恢复或回零。确认双爪空载、全程无障碍后，点击「直接回零」。后台从当前保持姿态规划并检查完整路径，通过后立即开爪并回零。
3. 填写自然语言任务，点击「执行任务」立即运行，不再弹窗。三路相机画面位于工作台上方，双臂状态显示在三维工作空间右侧，窄屏时移到下方。任务区展示模型对话、工具调用及观测图。蓝线表示采样到的 TCP 运动，橙线表示规划路径，半透明绿色表示目标姿态。三维图只用于观察。任务结束后保留连接和预览，下一次任务以当时的姿态作为会话起点。
4. 点击「执行任务」旁的「停止模型推理」会结束当前任务、请求停止运动并保存记录，推理服务保持运行。piper 本地网关会在任务断开后取消对应的上游请求。远端是否立即停止计算取决于服务端。顶部「停止运动」也会取消当前任务并请求制动。自动启动期间由工作台后台发送心跳，网页操作期间由控制页面发送心跳。心跳中断超过 3 秒、相机采集故障或控制器故障也会触发停止请求。网络中断时网页命令可能无法送达，已发出的夹爪指令可能继续。停止未确认、画面卡住或运动异常时，立即按现场规程处置，必要时使用物理急停。重新连接不会自动重跑任务。
5. 停止后核对机械臂和持物状态，再确认「释放控制」。关闭浏览器不会立即释放设备。终端按 Ctrl+C 退出后台，关闭托管的进程。**释放控制或退出后电机可能仍带电。**

「历史记录」读取当前结果目录下的 `piper-*` 任务，默认目录为 `runs/eval_piper_real`。旧任务可以查看对话和图片。工作台新增的 `trajectory.jsonl` 保存采样姿态与规划信息，用于三维回放。回放不控制硬件。若要离线查看轨迹、相机快照和工具返回值，或对比多次测试，请参阅[复盘工具说明](../harness/scripts/piper_review/README.md)。

### 前端开发与测试

前端使用 Node.js 22.12+ 和 npm。三维模型按仓库文件大小限制拆分为四段，由浏览器按顺序加载。开发后提交更新过的 `dist`。浏览器测试使用 Chrome、独立的回环端口和临时记录，设备由测试替身提供。

```bash
cd harness/piper-ui
npm ci
npm run build
npx playwright test
```

## 从离线环境开始

在仓库根目录运行。安装脚本需要 Git、uv、Python 3.12 和可构建 Ruckig 的 C++ 工具链。piper 的 Pinocchio 依赖使用 NumPy 2.2，单独装在 `.venv-piper`。模型服务保留原来的 Python 环境。

```bash
bash scripts/install/piper/install.sh
export PYTHONPATH="$PWD/harness/src"
export OPENBLAS_NUM_THREADS=1
.venv-piper/bin/python scripts/install/piper/verify_virtual.py
.venv-piper/bin/python -m pytest -q tests/test_piper_*.py
.venv-piper/bin/python -m rua_harness.real.piper --workspace-check \
  --robot-config harness/config/piper.simulated.yaml
MOCK=1 NO_SAM3=1 SCRIPT=examples/piper/smoke.py TASK="Exercise both arms" \
  bash examples/eval/eval_piper_real.sh
```

安装时会检出 pyAgxArm 的固定提交 `d90e234ba8e408cfa964b38aa9120b3131fc9f85`，应用固件查询和帧快照补丁，并自动跑一次虚拟 CAN 校验。已有该提交的 Git 镜像可通过 `piper_sdk_remote=/absolute/path/to/pyAgxArm` 指定。离线安装还需要本地已有相应的 Python 包。用 `piper_venv` 覆盖虚拟环境目录。安装脚本将源码目录注册到该环境。在已加载 ROS 的终端中，测试前仍请按上面的命令覆盖 `PYTHONPATH`，避免 pytest 加载其他 Python 版本的插件。

`--mock` 只接受 `backend: simulated`，不打开 CAN 或 USB。合成相机随腕部运动更新，渲染桌面、方块和双臂。虚拟硬件按目标跟踪，可在测试中设置夹持阻挡。场景没有物体动力学，不能用它评估真实抓取成功率或停车距离。

`--workspace-check` 只运行正逆运动学和轨迹检查，可换用填好的真机配置。它逐项报告机械零位开始的典型动作。折叠零位直接下探可能触及 J2、J3 限位，侧移可能因腕部跳变或下探过多被拒绝。查看每项的 `path` 或 `refused`，不能用进程退出码代替逐项结果。

## 站点配置与只读检查

1. 先运行 `bash examples/eval/eval_piper_real.sh`。若尚无本地配置，只列 SDK 和主机设备。默认没有任何运动权限。
2. 将 [真机模板](../harness/config/piper.example.yaml) 复制到 `harness/config/piper.local.yaml`。左右臂分别填 CAN 通道和 USB 适配器序列号或完整的 `adapter_bus_info`。序列号用引号。两种身份同时填写时均须一致。相机角色固定为 `head`、`left_wrist` 和 `right_wrist`。相机配置使用 `inventory.realsense` 中的 `serial`。其中 `usb_serial` 是 ASIC 编号，用来匹配 Linux 设备节点。暂时不接相机可设置 `cameras: []` 做总线诊断，真机运动需要三路相机的标定。
3. 填写站点系下的底座间距 `base_spacing_m` 和桌面高度 `workspace_z_min_m`。模拟示例的 0.618 m 与 −0.010 m 仅作参考。核对夹爪宽度、TCP 和法兰安装方向。真实设备序列号、标定和服务设置只保存在被 Git 忽略的本地文件中。
4. 确认其他前端已释放两条总线，再运行默认检查。程序在打开 SDK 前取得与 PEAR 和 piper-aio 共享的两组锁，检查已有 SocketCAN 接收者、适配器身份、接口状态和 1 Mbps 位速率。锁无法阻止不遵守约定的第三方发包。运行期间不要启动第二个控制前端。

```bash
ROBOT_CONFIG=harness/config/piper.local.yaml bash examples/eval/eval_piper_real.sh
.venv-piper/bin/python -m rua_harness.real.piper --check --query-firmware
```

默认 `--check` 只接收 CAN 反馈，不主动查固件，版本显示为 `unknown`。第二条命令允许固件查询帧，仍不使能或运动。进入运动模式时会核对两侧均为 `S-V1.8-8`。检查输出中的 `motion_blockers`、`calibration_blockers`、折叠状态、包龄、三路帧率和有效深度比例。诊断命令正常结束也要检查这两项列表。真机运动、回零及折叠恢复均检查标定审核状态及工作空间。

### 真机运动前的配置

- 在 `geometry.workspace_bounds_m` 填写双臂抓取点在世界系中的实测允许范围 `[[xmin, xmax], [ymin, ymax], [zmin, zmax]]`，单位米。范围需覆盖预定起点、回零点及必要的恢复姿态。规划器沿轨迹检查两侧抓取点并预留半个碰撞余量。桌面硬限位和其他连杆的防撞约束继续生效。模拟配置的范围仅用于离线测试。
- 按下文只读验收流程核对两臂 TCP 及已知标志点投影（误差小于 5–10 像素），用尺测基准对照桌面和已知物体的 XY 与高度，换两个姿态核对双腕与头顶相机的同一地标。现场复核通过后在站点配置中设置 `calibration_review.status: verified`（嵌套于 `calibration_review`）。缺省状态为 `pending_revalidation`。移动支架、更换相机或修改标定后先恢复待复核状态。只读感知与实测帧回放不需要运动授权或完成审核。
- 初次联调默认 `control.default_speed_m_s: 0.08`，`gentle_speed_m_s: 0.06`，速度以米每秒计。保持操作员在场，现场硬件急停随时可用。

### 坐标和碰撞模型

**旧脚本迁移**　原先右、前、上坐标中的位移改为 `(旧 y, -旧 x, 旧 z)`。原点偏移为零时绝对点也按此转换。前移 3 cm 写作 `by=(0.03, 0, 0)`。请复核历史脚本和保存的世界坐标。站点及法兰局部外参、关节记录和原始 RGB-D 无需旋转。

- 站点系原点在底座安装面连线中点，前、左、上分别为正 x、y、z。世界系与站点系同向，世界点为 `(x_S, y_S, z_S) + origin_offset_m`。默认左右基座分别为 `(0, +d/2, 0)` 和 `(0, −d/2, 0)`，d 为基座间距。桌面高度包含 z 偏移。
- `link6` 到抓取点沿法兰正 z 平移 0.1425 m，旋转为 `Rz(flange_roll_offset_rad) @ Ry(-90°)`。位置以米为单位，工具姿态用角度，关节值用弧度。默认 URDF 在全零时的俯仰角约为 −5°。按 [官方真机约定](real_robot_adaptation.md#required-geometric-conventions) 使用 `Rz(yaw) @ Ry(pitch) @ Rx(roll)`。俯仰 90° 时指尖向下，roll 为零时，yaw 0° 沿 Y 开合，yaw 90° 沿 X 开合。
- 沿用 PEAR 的 OBB、凸包、整段二分检查和全开合指尖包络。检查覆盖双臂、自碰、桌面与配置中的障碍物。腕部附加盒 `wrist_boxes` 和站点障碍盒 `obstacles` 为可选项。未配置的支架、相机、立柱、物体和载荷不会自动进入规划。RGB-D 和 SAM3 不构成动态防撞系统。
- 每个盒子为 `[中心x, 中心y, 中心z, 全长x, 全长y, 全长z]`，单位米。腕部盒在安装旋转后的法兰系，站点障碍盒在站点系。可选工具 `calibration measure-envelope` 接收 `--left`、`--right` 和可重复的 `--obstacle`，每项六个毫米值。它运行离线工作空间检查并写回 YAML，建议用 `--output` 指定新文件以保留原注释。
- 规划时检查完整轨迹，控制线程按同一个时间函数采样。每拍读取一次双臂反馈，检查限位、跟踪、包龄和发送故障。控制环不运行三维碰撞检查，也不定时执行 `ip link`。折叠恢复沿用 PEAR 的端点和交接检查，中间过程未做连续碰撞验证。
- 运行中取消时，控制器按当前指令的速度和加速度生成 Ruckig 刹车轨迹，检查关节范围并等待停止反馈。刹车轨迹不再做三维碰撞检查。实际制动距离、负载和跟踪误差需要现场评估。折叠恢复直接发送固件目标，取消只能阻止后续指令，已发送的目标可能继续执行。

## 三路 RGB-D 与标定

**可以先在现场进入拖拽示教模式，再启动标定。** `collect-wrist`、`collect-head` 和 `verify` 只读双臂反馈，允许一侧示教、另一侧待机。程序不切换控制模式、不使能或失能，也不会自动走点。采集期间不要同时运行其他占用 CAN 的控制端。

1. 固定标定板后，按现场规程手动调整姿态。保持双臂静止再按回车，直到终端显示保存路径后再换姿态。若采集前后姿态变化过大，程序会重采一次。仍不稳定时不保存该帧，提示重拍同一序号。
2. 输入 `q` 并回车结束。重新运行时 `--count` 指本次新增样本数。只在标定板和相机安装均未改变时续采同一组腕部样本。
3. `--check` 可以显示示教中的双臂反馈，同时在 `motion_blockers` 标出示教侧。`STOP_RECORDING` 可能与 `TEACHING_MODE` 同时出现。准备执行运动、回零或恢复前，先按现场规程退出示教。轨迹回放、控制器或驱动器故障、反馈过期仍会阻止采集。

默认使用 7×5 格 ChArUco 板，字典 `DICT_4X4_100`，格边长 25 mm，标记边长 18 mm。按打印实测值设置 `--cols --rows --square-m --marker-m`。也可用 `--board chessboard`，此时列数和行数指内角点。采集、解算和验证都需要相同的板参数。

```bash
cal=(.venv-piper/bin/python -m rua_harness.real.piper.calibration)
"${cal[@]}" collect-wrist --side left --count 20
"${cal[@]}" solve-wrist --side left
"${cal[@]}" collect-wrist --side right --count 20
"${cal[@]}" solve-wrist --side right
"${cal[@]}" collect-head --side left --count 20
"${cal[@]}" solve-head --side left
"${cal[@]}" verify --board-height-m 0
```

- 腕部采集时标定板固定在桌面。建议每侧 15–25 个姿态，覆盖不同距离和至少两个旋转轴。解算使用站点到 link6 的正运动学、角点 PnP 和手眼标定，比较 Tsai、Park、Daniilidis，再联合精修重投影。重投影 RMS 须小于 1.5 px。
- 站点配置旁存在 `wrist-optical-estimates.json` 或指定了 `--wrist-estimates` 时，腕部解算还会报告相对 PEAR 粗估的光心偏移和旋转差。此项仅供诊断，不参与求解。
- 上面的头顶采集默认板与左臂刚性连接，整个采集期间相对法兰固定。也可在 `collect-head` 和 `solve-head` 都加 `--reference-wrist left`，由已标定左腕与头顶同看一块固定板。第三种方式是用 `--station-board pose.json` 给出已知的站点系板位姿，文件内容为从板系到站点系的 4×4 矩阵。不要把三种方法的样本放在同一目录。
- 默认将彩色图、米制深度、内参、帧号、关节和相机身份保存到 `runs/piper-calibration/<role>/*.npz`。新一轮标定可指定不同的 `--data` 目录。解算支持离线重跑，默认合并到站点配置旁的 `piper.calibration.local.json`。相机光学系遵循 OpenCV 约定，右、下、前分别为正 x、y、z。标定使用原生像素，显示旋转和裁剪在加载后应用。
- 验收时将板平放在桌面，三台相机同时看见角点，每对相机至少四个共同角点。`--board-height-m` 填板面相对桌面的实测高度。查看 `runs/piper-calibration/verify/verify.json` 及每路叠加图。跨相机三维角点差、实测深度与 PnP 深度差、板面相对桌面高度差和头顶相机测得的桌面高度差均按中位绝对误差小于 5 mm 验收。在板外留出 2.5–8 cm 的裸露桌面供采样。叠加图中的蓝色区域为机械臂自遮挡估计。建议在多个工作区域复核。运行时相机按 640×480、30 FPS 采集，对齐深度至彩色，使用前后关节反馈检查静止。三路独立曝光，没有硬件同步触发。
- 未标定相机可用于 `image` 和 `look`。对应的投影接口需要有效内外参。启用 SAM3 需要三路都已标定。像素中心、深度空洞和自遮挡掩码在缩放到 320×240 时同步处理。

### 左右腕标定的早期检查

如果一排角点恰好有六个，仍无法从这一排恢复标定板姿态。采集时尽量拍全图案，让角点分布在多行多列。采集工具会提示重拍共线、没有有效正深度解或单帧重投影 RMS 达到 1.5 px 的画面。解算旧数据时会跳过并记录这些样本，保留原始文件。解算结果位于本次数据目录的 `<role>/solve.json`，其中 `pnp_rms_px` 衡量单帧角点与板的吻合程度，`joint_fit_rms_px` 衡量该帧与整组相机外参和关节姿态的吻合程度。

建议先在新目录采集 6 个绕不同轴转动的姿态，使用单独的输出文件试算，避免用试算结果覆盖站点外参。

```bash
DATA="runs/piper-calibration/$(date +%Y%m%d-%H%M%S)"
cal=(.venv-piper/bin/python -m rua_harness.real.piper.calibration --data "$DATA")
"${cal[@]}" collect-wrist --side left --count 6
"${cal[@]}" solve-wrist --side left --output "$DATA/left-trial.json"
```

如果单帧误差小但联合误差大，先核对标定板是否固定、支架和线缆是否改变相机相对法兰的姿态、采集时是否已经静止。夹爪开度不变时，可对比不同姿态下指尖在腕部原图中的位置。若调整了相机安装或移动了板，重新生成 `DATA` 和 `cal`，避免混用两组样本。试算通过且安装和板均未变化时，可在同一目录再采 14 个姿态，然后运行 `"${cal[@]}" solve-wrist --side left` 完成正式解算。最终仍需三路 `verify` 验收。

### 用腕部相机标定头顶相机

使用 `--reference-wrist left` 时，保持头顶相机和标定板固定，只改变参考腕的姿态。解算先对腕部推算的板位姿取均值，再用所有头顶角点精修外参，避免将腕部定位波动解释成头顶相机倾斜。`fixed_board_rms_px` 表示头顶图像与同一块静止标定板的吻合程度，要求小于 1.5 px。`rms_px` 仍使用每帧原始腕部参考位姿计算，用于判断联合解算是否通过。头顶图像稳定时也可能存在深度偏差，需单独核对 `verify` 中的 `head_depth_mm` 和跨相机三维误差。

### 复查三路相机的坐标偏差

`verify` 会在检测角点前保存带时间戳的 `.npz`，包含同次采集的三路 RGB-D、内参、相机身份、关节读数和板参数。终端显示快照路径。报告中 `pairs` 的 `median_world_xyz_mm` 为前一个相机减后一个相机的共同角点坐标差，沿世界系前、左、上三个方向分别取中位数。`pnp_only_mm` 只用彩色角点、板尺寸和相机位姿重建相同角点，便于分辨偏差是否在使用深度之前就存在。这些诊断项不改变 5 mm 验收标准。

用 `"${cal[@]}" verify --trial --replay "$SNAPSHOT"` 离线复核试算外参，其中 `SNAPSHOT` 为上次打印的快照路径。回放采用快照中的板参数和当前外参，不打开相机或 CAN，报告写入 `verify-trial/replay/<快照名>/`。去掉 `--trial` 则改用站点外参。

### 放宽联合重投影阈值做试算

在同一批数据的 `cal` 命令上加 `--trial-rms-px 6`，可以用小于 6 px 的联合 RMS 导出候选外参。单帧 PnP 仍要求小于 1.5 px。阈值只影响是否导出，拟合过程和实际误差不变。

```bash
"${cal[@]}" solve-wrist --side left --trial-rms-px 6
# 三路外参齐备且标定板平放后，按实际板面高度验证
"${cal[@]}" verify --trial --board-height-m 0.003
```

试算写入 `$DATA/trial.json` 和 `$DATA/<role>/solve-trial.json`，保留正式外参及原始解算报告。`meets_default_rms` 表示是否满足默认的 1.5 px 联合误差要求。右腕及头顶解算也支持该参数。用左腕试算结果作为头顶参考时，在 `solve-head` 同时指定 `--reference-wrist left --trial-rms-px 6`。试算和 `verify --trial` 优先读取同一数据目录下的候选外参，缺失的相机沿用站点配置。试验验收结果保存在 `$DATA/verify-trial/`，仍要求各项误差小于 5 mm。真机运行不会自动加载试算结果。

### 使用已采集的 RGB-D 数据联合标定

`rua_harness.real.piper.joint_calibration` 离线处理绿色桌面和默认的 7×5 ChArUco 板。数据目录需包含原始 `trial.json`、左右腕各自固定板的采集目录、用左腕作参考的 `head/` 和三路同时采集的验收快照。四批数据允许使用不同板位，在每一批内保持板不动。头顶与三路快照中的板都应平放。将同一位置的至少三张快照传给 `--snapshots`，其他位置或不同安装状态的数据单独交给 `--holdout`。板面高度按实测填写。

```bash
export PYTHONPATH="$PWD/harness/src"
export OPENBLAS_NUM_THREADS=1
# DATA 指向原始采集目录，PRIORS 指向含 head-estimate.json 和 wrist-optical-estimates.json 的目录
.venv-piper/bin/python -m rua_harness.real.piper.joint_calibration \
  --data "$DATA" --priors "$PRIORS" --board-height-m 0.0005 \
  --snapshots "$DATA"/verify-trial/*.npz --holdout "$DATA"/review-triplet/snapshot.npz

# 使用新参数现场只读验收。原始数据目录下的 trial.json 保持不变
.venv-piper/bin/python -m rua_harness.real.piper.calibration \
  --data "$DATA/joint" verify --trial --board-height-m 0.0005
```

联合求解使用安装粗估作为软约束，分别估算四批数据的板位姿，按每帧有效角点数归一化。三路共同观测的权重最高。绿色桌面点云提供高度与法向约束。解算保留设备原始内参 `K` 用于识别成像参数变化，另外估计焦距比例和一阶径向修正。腕部的 `wrist_tilt` 仅对相机光学系施加随 J5、J6 角度变化的微小旋转，在样本角度范围外使用边界值。该模型是经验拟合，无法据此确定机械偏差的来源。用 `--rigid` 可以关闭姿态修正，结果另存到 `joint-rigid/`。

新版候选保存在 `joint/trial.json`，不会自动启用。使用时需保留完整 JSON，单独复制 4×4 矩阵会丢失成像和姿态修正。`joint/report.json` 分别列出参与拟合的回放、每次剔除一组快照再拟合的验证、额外留出样本。每组均使用原来的 5 mm 标准。留一验证仅覆盖已采集的板位和姿态，不能证明整个工作区的绝对定位精度。建议在其他工作位置另外验证。

### D435 断连和预热超时

出现 `left_wrist: startup: No device connected` 时，先核对该角色的序列号与 USB 枚举。用 `journalctl -k --since "10 minutes ago"` 检查对应端口是否断开。若相机已从 USB 消失，SDK 无法重启它。检查该相机的线缆和接口，恢复枚举后用下面的 `check-camera` 确认 RGB-D 出帧。若支架位置发生变化，需要重新标定该相机及依赖它的头顶外参。

如果在 `Pose 1/20` 前看到 `Frame didn't arrive within 3000` 或 `no fresh RGB-D pair`，程序尚未开始检测标定板。先退出占用这台相机的应用，再用相同的站点配置单独测试故障相机。以下以左腕为例，其他角色可换成 `right_wrist` 或 `head`。

```bash
"${cal[@]}" check-camera --camera left_wrist
"${cal[@]}" check-camera --camera left_wrist --rgb-only
```

`check-camera` 只读取指定相机，不打开 CAN 或保存图像。默认要求彩色帧和深度帧的帧号都递增，输出两次采集的彩色帧号和最后一帧的有效深度比例。若 RGB 正常而 RGB-D 持续超时，可在确认相机空闲后显式重启该 D435 并复测。

```bash
"${cal[@]}" check-camera --camera left_wrist --restart
```

`--restart` 仅在 `check-camera` 下可用。它按配置的序列号选定相机，在 Linux 下通过 `fuser` 检查对应的视频节点。检测到占用或无法确认节点时拒绝重启。SDK 重启会让这台相机短暂从 USB 断开，不会重置 Hub 或其他设备。复测成功后重新执行原来的采集命令。先前保存的样本仍在，`--count` 是本次要新增的数量。继续腕部采集时保持标定板原位。

如果深度暂时无法恢复，`collect-wrist` 和 `collect-head` 支持显式添加 `--rgb-only`。例如 `"${cal[@]}" collect-wrist --side left --count 20 --rgb-only`。该模式只开启彩色流，保存彩色图、内参、关节等数据，省略深度和深度比例字段。解算命令不变。最终的 `verify` 和真机三维感知仍需要真实深度流。

## 只读感知验收

用 `PERCEPTION_ONLY=1` 和 `SCRIPT` 采集一次静止的三路 RGB-D 与关节反馈。此模式不查询固件、不使能电机、不启动控制线程。采集后先关闭 CAN 和相机，再在同一组画面上运行脚本。脚本可以读状态、投影、分割和测量，调用 `goto`、`arc`（包括预演）、`gripper`、`home`、`wait` 会返回 `NotExecuted`。每次改变姿态或场景后需重新采集。

先用 `projection` 查看两侧抓取点在画面中的投影，不需要模型或 SAM3。投影为 `None` 表示该点在画面外或镜头后方，无法从该视角确认对齐。

```bash
PERCEPTION_ONLY=1 NO_SAM3=1 TASK=projection SCRIPT=examples/piper/perception.py \
  bash examples/eval/eval_piper_real.sh
```

已有 SAM3 环境和权重时可直接配置下面的变量。新机器先在 [Meta SAM3 模型页](https://huggingface.co/facebook/sam3) 申请访问，获批后用 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) 下载。按 [SAM3 安装说明](https://github.com/facebookresearch/sam3#installation) 准备带 CUDA 的独立 Python 环境。

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir "$HOME/models/sam3"
export SAM3_CHECKPOINT_PATH="$HOME/models/sam3/sam3.pt"
export SAM3_PYTHON=/path/to/sam3-env/bin/python
export SAM3_GPU=1 SAM3_PORT=18300
```

可将上面的 `export` 行写入 Git 忽略的 `harness/config/piper.sam3.local.sh`。已启动服务时也可以直接设置 `SAM3_URL`。以下示例在头顶画面识别棋盘图案，换目标时把 `TASK` 改成该物体的英文描述。

```bash
source harness/config/piper.sam3.local.sh
PERCEPTION_ONLY=1 NO_SAM3=0 TASK=checkerboard SCRIPT=examples/piper/perception.py \
  bash examples/eval/eval_piper_real.sh
```

在命令末尾追加 `--replay <verify保存的三路快照.npz>` 可离线复用实测帧，完全跳过设备连接。结果目录的 `pictures/` 有双臂投影和分割图，`cells.jsonl` 有测量值。用实物尺寸和已知位置核对结果。掩码覆盖的深度可能包含离群点，若薄纸出现数厘米厚度、物体中心落到桌面下或不同视角不一致，暂停使用该测量值进行抓取。脚本运行结束只表示接口调用成功。

## 运行模型

以下两种部署都先用 `MOCK=1`。给出 `SCRIPT` 时直接走脚本内核，无需策略模型。使用 `OUT_DIR`、`STEP_LIMIT`、`SETTINGS_CONFIG` 分别覆盖输出位置、动作步数和 [会话设置](../harness/config/piper.settings.example.json)。

### 本机 4B

准备可运行 vLLM 的 `.venv-serving` 或通过 `PYTHON_BIN` 指定服务解释器。脚本复用仓库的 `serve_vllm.sh`，通过 `serving/piper_gateway.py` 启动本地网关， 在客户端断连时取消请求。默认使用 GPU 0、64K 上下文、一次一个会话、最多 20 张图片、8192 个新 token、`TEMPERATURE=0.35`、`TOP_P=0.9`，关闭推测解码。设置 `PIPER_ENFORCE_EAGER=0` 可关闭强制 eager 模式。日志在 `$OUT_DIR/server_logs`。

```bash
MOCK=1 NO_SAM3=1 MODEL_PATH="$HOME/models/Fast-RUA-4B-SFT" \
  VLLM_PORT=18080 GW_PORT=48710 RUA_HARNESS_MAX_TURNS=6 \
  TASK="Do not look for objects. First print robot.state(). Preview a left-arm move 2 cm upward with robot.goto('left', by=(0,0,0.02), dry_run=True). If reachable, execute that move once, print the measured state, then end with a separate native finish tool call with status done and a summary. Do not call finish inside Python. Keep the gripper opening." \
  bash examples/eval/eval_piper_real.sh
```

要启用本地 SAM3，去掉 `NO_SAM3=1`，指定 `SAM3_CHECKPOINT_PATH=/path/to/sam3.pt` 和装有 SAM3 的 `SAM3_PYTHON`。多卡环境默认自动将 `SAM3_GPU` 分配到空闲卡（如 GPU 1），单卡环境自动回退到 GPU 0 并降低 `GPU_MEM_UTIL=0.65`；默认 `SAM3_PORT=18300`。若已有服务，直接传 `SAM3_URL`。脚本退出时清理自己启动的服务，保留复用的服务。

多次运行需复用本地模型时，可在两个终端分别运行 `bash serving/serve_piper_vllm.sh "$HOME/models/Fast-RUA-4B-SFT"` 和 `bash serving/serve_piper_gateway.sh`，按下面的客户端方式指定 `API_BASE` 和 `MODEL=fast-rua-4b-sft`。

### 远端 27B 或 35B

远端可用 [服务启动脚本](../examples/eval/start_eval_server.sh) 提供网关，按模型配置推理参数。客户端不设置 `MODEL_PATH`，`MODEL` 填网关实际对外提供的名字。可直接指定可达地址，或开一个单独终端建立隧道。

```bash
REMOTE_HOST=user@gpu-server bash examples/eval/connect_remote_server.sh
```

```bash
MOCK=1 API_BASE=http://127.0.0.1:48710/v1 MODEL=fast-rua-27b-sft \
  SAM3_URL=http://127.0.0.1:18300 TASK="Inspect the work surface and report what is visible." \
  bash examples/eval/eval_piper_real.sh
```

不使用 SAM3 时将上面的 `SAM3_URL` 换成 `NO_SAM3=1`。需要密钥的网关可在本地设置文件中填写 `api_key_file`。远端模型会收到任务、图片和工具输出，确认数据可发送给目标服务。

## 真机分级验收

实机步骤由现场人员值守，确保可以随时使用硬件急停。先检查站点及当前双臂姿态，清空运动区域。诊断、标定与运动程序须先后运行，不能并发占用相机和 CAN。

1. 完成上述只读检查、离线工作空间检查，完成三路标定、工作空间配置和标定审核。确保左右臂、两个腕部画面和机身标识对应。
2. 只有需要处理断电下垂的折叠状态时，才单独运行 `python -m rua_harness.real.piper --recover-rest both --yes`。也可只选 `left` 或 `right`。维护命令 `--home --yes` 会先打开两个夹爪再回机械全零，须确认双爪空载。两者都需要在 piper 环境中运行，会直接操作真机。
3. 按官方 Stage B，在确认双爪空载、指间及上方空间无障碍且完成只读复核后，用 [free_space.py](../examples/piper/free_space.py) 进行左臂 3 cm 竖直往返和空爪开合。结束时左爪保持打开。下方命令展示另一个较短的动作脚本。先查看 [脚本内容](../examples/piper/smoke.py)。其中包含左臂 2 cm 竖直往返、半开和全开、等待两步和双臂回会话起点。分别验证按 `q` 和 `Ctrl+C` 能取消任务。确认停止记录、夹爪和双臂实测状态。
4. 按 Stage C 使用上文只读感知脚本比对 SAM3 测量与实物位置。通过后进入 Stage D，用 4B 或 9B 模型试运行。改用 `ALLOW_MOTION=1` 并取消 `MOCK`。先下达无接触、可单独核对的小任务，再评估抓放。模型可能重复已完成的动作，步数和回合数可以限制任务范围，仍需现场监督。

```bash
ALLOW_MOTION=1 NO_SAM3=1 ROBOT_CONFIG=harness/config/piper.local.yaml \
  SCRIPT=examples/piper/smoke.py TASK="Check a short vertical move and empty grippers" \
  bash examples/eval/eval_piper_real.sh
```

## 工具语义和故障记录

- `robot.task` 是任务卡，`robot.state()` 给出双臂实测抓取点、角度、关节、夹爪开度与持物推断。`robot.goto` 接受左右臂、绝对点或 `by` 增量。省略角度时保留上一次请求。近垂直、未指明 roll 且空爪张开时可以选择对称翻转。`Move.target_angles` 记录目标角度，`Move.angles` 是实测角度。翻转后闭爪搬运时，近垂直方向重复请求原偏航角会保持夹持方向。若确需旋转，请显式指定 `roll=0` 并先预检。
- `robot.arc(arm, center, angle, axis="z")` 绕世界系中经过 center 的轴转动抓取点及手腕，角度范围为 ±180°。支持 `grip`、`speed` 和 `dry_run`。
- `line` 用位置插值和四元数 SLERP 逐点求解，再按关节速度、加速度、加加速度和末端速度约束定时。`swing` 用 Ruckig 关节轨迹。`auto` 优先直线，回退到 swing 时允许最多 3 cm 偏离、1 cm 下探。`gentle=True` 降速。`dry_run=True` 只预检，不占步数，拒绝时读 `Move.notes`。实际执行前被拒会抛出 `NotExecuted` 并中断当前单元。
- `goto` 的目标抓取点最低可设为桌面上方 1 mm（`table_z + 0.001`）。竖直抓取建议用 `pitch=90, path="line", gentle=True`，无需启用 `contact=True`。在抓取点附近下探、保持和提起时，按竖直指尖实际轮廓检查间隙，仍保留轨迹细分所需的安全余量。工作空间、其他连杆和双臂碰撞检查仍生效。若仅终点指尖与桌面间隙不足，按 1 mm 递增尝试抬高，最多 5 mm。精确逆解失败时，可接受位置差不超过 2 cm、角度差不超过 8° 的近似解。两种调整都需通过全路径检查，并在 `Move.notes` 说明。抬高后更新目标高度，近似解仍以请求姿态计算误差。预检的 `ok` 表示可以执行，实际到位仍按 1 cm 和 5° 判断。
- 目标或路径逆解失败时，预检结果的 `Move.alternatives` 和执行拒绝信息会给出最多 3 个通过路径检查的候选。`goto` 依次尝试改变俯仰角、偏航角、高度和中间点，`contact=True` 时保留原位置。`arc` 尝试缩短原圆弧。中间点仅验证到该点的路径，剩余路程需重新预检。候选不会自动执行，仍需核对夹爪朝向和现场障碍物。路径穿过已测物体时可能在 `Move.notes` 中给出提示，提示不参与安全放行。
- 每次请求都按当前状态重新规划。预检和实际请求被拒不会按次数结束任务。可以捕获 `NotExecuted` 后调整动作，或在下一单元重新观察和规划。步数、回合和时间预算仍生效。
- `contact=True` 仅在距目标 6 cm 内放宽选定指尖的桌面余量，保留桌面实体和其他碰撞对。接触目标使用请求坐标，无需同一步的 SAM3 测量。
- **近桌面运动需留出跟踪误差余量。** 路径检查针对指令轨迹，控制器按关节位置、速度和反馈时效判断到位。离线模拟中，左臂竖直朝下、目标位于桌面上方 3 mm 时，J2 增加 0.015 rad 仍满足关节到位容差，按反馈计算的抓取点已低于桌面约 2.1 mm。该例不代表误差上限。真机贴近桌面前须复核标定和实际跟踪误差，不能仅凭 `HOLD` 或 `Move.ok` 判断指尖与桌面的间隙。
- `robot.gripper` 接受 `'open'`、`'close'` 或 0 到 1 的开度，`goto(..., grip=...)` 同时启动两条轨迹。`width_m` 根据反馈计算。闭合时持续遇阻可能表示持物，接近全开时卡住则为 `holding=None`。请用腕部画面复核。`robot.home('both')` 回会话初始关节位，保持夹爪目标。`robot.wait(n)` 等待 1 到 200 步，默认每步 0.2 s。
- 空闭和夹住薄纸或布料都可能返回 `holding=False`，需要结合腕部画面复核。松开持物时，如果实际开度比目标少 0.15 以上且间距比持物宽度增加不到 2 cm，通常触发 `Blocked`。同步开爪也执行此检查。
- `robot.look` 给模型附图，`image` 取 RGB 数组，`depth` 取对齐的米制光轴深度，`camera` 读取相机几何，`to_world` 和 `to_pixel` 做坐标转换。`find`、`measure` 和 `robot.things` 用于启用 SAM3 后的分割和测量。禁用后提示词移除这些接口，仍可使用已标定的深度。
- 像素测量与复测沿用 Fast-RUA 的 RGB-D 逻辑。大张薄片也能成为候选，桌面或遮挡物可能混入测量。请用 `look(masks=...)` 核对掩码，结合腕部深度、桌面高度和物体顶部检查抓取点。
- `Move.lag_mm` 是指令与实测抓取点的距离，超过 5 mm 标记 `blocked`。常规移动中检测到停滞、最终偏差四舍五入后超过 25 mm 时触发 `Blocked`。空爪下探被托高至少 8 mm 时，下次闭爪抓到东西会提示检查夹持。超过 10 mm 且未触发中断时，下一次原地闭爪会被拒一次。搬运时失去夹持会标记 `dropped`，完全闭合时可触发 `Dropped`，下探末端 2 cm 除外。异常未捕获时跳过当前单元余下代码。手臂单独移动和同步控制夹爪时均按动作步检测失速，`steps` 和 `skipped` 使用相同单位。`contact=True` 不触发这两种移动中断，仍需检查 `Move.ok`。硬件故障和操作员停止始终优先。
- 到位有偏差时，控制器要求连续两个动作步内的新鲜反馈显示关节静止（变化小于 0.001 rad）且速度足够低，接触动作还要等待 8 个动作步。确认后按实测位置保持，保留原指令计算偏差。无法确认静止、保持失败或超过硬跟踪限值会停止控制。
- `result.json` 的 `motion_diagnostics` 分别记录实际请求被拒次数、不可达预检次数和未确认抓取次数。
- 模型通过原生 `python` 和 `finish` 交互。单元返回打印内容、末尾表达式的值、异常和预算信息。需要查看预检结果时请显式输出。初始图像之后用 `robot.look()` 获取新画面，松爪后可继续执行并主动观察。
- 原生 `finish` 接受 `status` 和 `summary`，不要在 Python 内调用。与原版一致，合法 JSON 对象会直接记录并结束，缺失字段记为空字符串。无法解析的参数返回工具错误。默认结果位于 `runs/eval_piper_real/piper-*/result.json`。`success` 始终为 `null`，`finish.status=done` 仅代表模型的自述。查看 `cells.jsonl`、`events.jsonl` 和 `operator_stop.json` 核对执行和中断。脚本发生异常会停止后续单元。
- CAN 被占用时先关闭其他前端或监听者。总线故障、包龄超时、跟踪超限或写失败会结束本次控制，检查实测姿态、总线和供电后再决定如何处理。不会由模型自动重试。若停止未确认、夹爪命令仍在进行或使能中断，立即现场核实。再次运行时会接管处于健康 CAN/J 状态的已使能机械臂。
