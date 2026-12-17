import {createRoot} from 'react-dom/client';
import {useEffect, useState, useRef} from 'react';
import {
  LayoutDashboard,
  Server,
  History,
  Settings2,
  Square,
  Video,
  VideoOff,
  Maximize2,
  Power,
  Plug,
  Home,
  RotateCcw,
  Send,
  ShieldCheck,
  MessageSquare,
  Activity,
  Lock,
  ArrowRight,
  Radio,
  X,
  AlertTriangle,
  Box,
} from 'lucide-react';
import {api, authorize, names, titles, duration} from './protocol';
import type {Robot, Settings, State, Run} from './protocol';
import {Services, SettingsPage, HistoryPage, Conversation, status} from './Panels';
import Viewer from './Viewer';
import './style.css';

const tabs = ['工作台', '服务管理', '历史记录', '系统设置'];
const commands: Record<string, string> = {
  connect: '连接设备',
  release: '释放控制',
  enable: '使能双臂',
  cameras: '重连相机',
  preview_home: '回零预检',
  home: '机械回零',
  task: '运行任务',
};
function Brand() {
  return (
    <div className="brand">
      <span>
        <Box size={23} strokeWidth={1.8} />
      </span>
      Fast-RUA <em>/</em> <b>piper</b>
    </div>
  );
}

function Login({done}: {done: () => void}) {
  const [pw, set] = useState(''),
    [error, fail] = useState('');
  return (
    <div className="login grid-bg">
      <form
        className="panel stack"
        onSubmit={async (e) => {
          e.preventDefault();
          try {
            await api('login', {password: pw});
            done();
          } catch (e) {
            fail((e as Error).message);
          }
        }}
      >
        <Brand />
        <div>
          <h2>双臂控制工作台</h2>
          <p>输入工作站密码，连接本机或局域网控制台。</p>
        </div>
        <label>
          工作台密码
          <input
            autoFocus
            required
            autoComplete="current-password"
            type="password"
            value={pw}
            onChange={(e) => set(e.target.value)}
          />
        </label>
        {error && <span className="warn">{error}</span>}
        <button className="primary">
          登录工作台 <ArrowRight />
        </button>
        <small>
          <Lock /> HTTPS · 真机控制
        </small>
      </form>
    </div>
  );
}

function Camera({role, label, robot: r}: {role: string; label: string; robot: Robot}) {
  const img = useRef<HTMLImageElement>(null);
  const [large, expand] = useState(false);
  const [failed, mark] = useState(false);
  useEffect(() => {
    if (!r.images) return;
    let alive = true,
      t = 0,
      prev = '';
    const controller = new AbortController();
    async function frame() {
      try {
        const res = await fetch('/api/camera/' + role, {signal: controller.signal});
        if (!res.ok) throw Error();
        const blob = await res.blob();
        if (alive && img.current) {
          const url = URL.createObjectURL(blob);
          img.current.src = url;
          mark(false);
          if (prev) URL.revokeObjectURL(prev);
          prev = url;
        }
      } catch {
        if (alive) mark(true);
      } finally {
        if (alive) t = window.setTimeout(frame, 115);
      }
    }
    frame();
    return () => {
      alive = false;
      controller.abort();
      clearTimeout(t);
      if (prev) URL.revokeObjectURL(prev);
    };
  }, [role, r.images]);
  return (
    <button aria-label={label} className={'camera ' + (large ? 'expanded' : '')} onClick={() => expand(!large)}>
      {r.images ? (
        <>
          <img ref={img} alt={label} hidden={failed} />
          {failed && <div className="empty">画面连接中断</div>}
        </>
      ) : (
        <div className="empty">
          <VideoOff size={26} />
          等待连接
        </div>
      )}
      <span className="cam-top">
        <Video />
        {label}
      </span>
      <Maximize2 className="zoom" />
      {r.images && !failed && (
        <span className="cam-low">
          {r.fps} FPS · {Math.round(r.age * 1000)} ms
        </span>
      )}
    </button>
  );
}

function Arms({robot: r}: {robot: Robot}) {
  return (
    <section className="panel arms">
      {(['left', 'right'] as const).map((s) => {
        const a = r.view?.arms[s];
        return (
          <div key={s}>
            <div className="row">
              <b>{s === 'left' ? '左臂' : '右臂'}</b>
              <small>
                {a?.channel} {a?.can}
              </small>
              <span className="grow" />
              <small>{a ? (a.enabled ? '已使能' : a.powered ? '带电' : '未使能') : '未连接'}</small>
            </div>
            <p>
              TCP mm{' '}
              <span>
                {a
                  ? a.tcp
                      .slice(0, 3)
                      .map((row) => Math.round(row[3] * 1000))
                      .join('  /  ')
                  : '—'}
              </span>
            </p>
            <p>
              俯仰/偏航/滚转 ° <span>{a?.angles.join('  /  ') || '—'}</span>
            </p>
            <p>
              夹爪 <span>{a ? (a.opening_m * 1000).toFixed(1) + ' mm' : '—'}</span>
            </p>
            {a && <small>J1–6 °　{a.joints_rad.map((v) => ((v * 180) / Math.PI).toFixed(1)).join('　')}</small>}
          </div>
        );
      })}
    </section>
  );
}

function App() {
  const [tab, go] = useState(0),
    [settings, configure] = useState<Settings>(),
    [state, update] = useState<State>(),
    [online, connect] = useState(false);
  const [error, fail] = useState(''),
    [notice, notify] = useState(''),
    [task, write] = useState(''),
    [confirm, ask] = useState(''),
    [run, setRun] = useState<Run>();
  const [auth, login] = useState<boolean | null>(null);
  const [waiting, wait] = useState(false);
  const scroller = useRef<HTMLDivElement>(null);
  const load = () =>
    api<Settings>('config')
      .then((s) => {
        configure(s);
        login(true);
      })
      .catch(() => login(false));
  useEffect(() => {
    const deny = () => login(false);
    window.addEventListener('unauthorized', deny);
    load();
    return () => window.removeEventListener('unauthorized', deny);
  }, []);
  useEffect(() => {
    if (!auth) return;
    let active = true,
      socket: WebSocket,
      hb = 0,
      retry = 0,
      last = 0;
    const open = () => {
      socket = new WebSocket('wss://' + location.host + '/api/live');
      socket.onmessage = (e) => {
        if (!active) return;
        last = Date.now();
        const data = JSON.parse(e.data);
        if (data.token) {
          authorize(data.token);
          socket.send('heartbeat');
          clearInterval(hb);
          hb = window.setInterval(() => {
            if (Date.now() - last > 2800) {
              socket.close();
              connect(false);
            } else if (socket.readyState === 1) socket.send('heartbeat');
          }, 650);
        } else {
          update(data);
          connect(true);
        }
      };
      socket.onclose = () => {
        clearInterval(hb);
        authorize('');
        connect(false);
        if (active) {
          ask('');
          retry = window.setTimeout(() => {
            api('state')
              .then(() => {
                if (active) open();
              })
              .catch(() => {
                if (active) load();
              });
          }, 1600);
        }
      };
    };
    open();
    return () => {
      active = false;
      clearInterval(hb);
      clearTimeout(retry);
      socket?.close();
    };
  }, [auth]);
  const r = state?.robot;
  const id = r?.run;
  const running = r?.pending === 'task';
  useEffect(() => {
    if (!id) return;
    let live = true;
    const read = () =>
      api<Run>('run?id=' + encodeURIComponent(id))
        .then((x) => {
          if (live) setRun(x);
        })
        .catch(() => {});
    read();
    const interval = running ? window.setInterval(read, 1200) : 0;
    return () => {
      live = false;
      clearInterval(interval);
    };
  }, [id, running]);
  useEffect(() => {
    if (scroller.current) scroller.current.scrollTop = scroller.current.scrollHeight;
  }, [run?.cells?.length, run?.replies?.length]);
  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => notify(''), 4000);
    return () => clearTimeout(t);
  }, [notice]);
  async function send(path: string, body: object = {}) {
    try {
      fail('');
      await api(path, body);
      if (path === 'config') {
        await load();
        notify('配置已保存');
      }
      if (path === 'check') notify('连接检查完成，请查看服务状态');
      if (path === 'stop') notify('停止请求已发送，请核对机械臂状态');
      return true;
    } catch (e) {
      fail((e as Error).message);
      return false;
    }
  }
  if (auth === false) return <Login done={load} />;
  if (!settings || !state || !r)
    return (
      <div className="login">
        <div className="stack">
          <Brand />
          <p>正在连接工作台，请确认没有其他控制页面。</p>
          <button className="stop" onClick={() => send('stop')}>
            <Square />
            停止运动
          </button>
          {notice || error}
        </div>
      </div>
    );
  const c = settings.config;
  const liveRobot = online ? r : {...r, images: false, view: undefined};
  const busy = waiting || !!r.pending || !online;
  const halted = !!(r.fault || r.camera_error);
  const model = c.mode === 'local' ? c.model : c.remote_model;
  const changed = names.some((n) => state.services[n].pending);
  const message = r.fault || r.camera_error || error || r.error;
  const selectedRun = run?.id === id && (!running || !run?.end) ? run : undefined;
  const common = {state, settings, send};
  const last = selectedRun?.replies?.at(-1);
  const stop = () => {
    ask('');
    send('stop');
  };
  const confirmAction = async () => {
    const key = confirm;
    ask('');
    wait(true);
    if (key === 'task') setRun(undefined);
    const ok = await send(key, {confirmed: true, task, id: r.plan?.id});
    if (ok && key === 'task') write('');
    wait(false);
  };
  const prompt: Record<string, string> = {
    release: '将关闭相机、停止控制线程并释放 CAN。电机和夹爪仍可能带电，请现场核对。',
    enable: '即将接管并使能双臂。请确认现场有人值守、急停可用，工作区安全。',
    home: '将先打开双爪，再执行已预检的机械回零轨迹。请确认双爪空载，路径上没有障碍物。',
    task: '任务将直接控制真机。请确认现场人员已就位，急停可用。',
  };
  return (
    <>
      <header>
        <div className="wrap row">
          <Brand />
          <nav>
            {tabs.map((title, i) => {
              const Icon = [LayoutDashboard, Server, History, Settings2][i];
              return (
                <button key={title} className={tab === i ? 'active' : ''} onClick={() => go(i)}>
                  <Icon />
                  {title}
                </button>
              );
            })}
          </nav>
          <span className="grow" />
          <span className={'online ' + (online ? 'on' : '')}>
            <i />
            {online ? '在线' : '已断开'}
          </span>
          <span className="badge real">真机</span>
          <button className="stop" onClick={stop}>
            <Square fill="currentColor" />
            停止运动
          </button>
        </div>
      </header>
      <main className="wrap">
        {!online && (
          <div className="warn">
            <AlertTriangle />
            控制连接已断开，正在重新连接，请现场确认机械臂状态。
          </div>
        )}
        {message && (
          <div className="warn row">
            <AlertTriangle />
            {message}
            <span className="grow" />
            {error && (
              <button onClick={() => fail('')}>
                <X />
              </button>
            )}
          </div>
        )}
        {notice && <div className="toast">{notice}</div>}
        {r.report && !r.report.confirmed && (
          <div className="warn">未能确认停止，请现场检查并根据需要使用物理急停。</div>
        )}
        {tab === 1 ? (
          <Services {...common} />
        ) : tab === 2 ? (
          <HistoryPage />
        ) : tab === 3 ? (
          <SettingsPage {...common} />
        ) : (
          <>
            <div className="title row">
              <h2>双臂工作台</h2>
              <span className="grow" />
              <small>
                <Radio /> {liveRobot.images ? '实时预览 · 模型单独采集观测' : '设备待连接'}
              </small>
              <button
                className={r.connected ? '' : 'primary'}
                disabled={busy}
                onClick={() => (r.connected || r.fault ? ask('release') : send('connect'))}
              >
                <Plug />
                {r.pending === 'connect' ? '连接中…' : r.connected || r.fault ? '释放控制' : '连接设备'}
              </button>
            </div>
            <div className="cameras">
              {['head', 'left_wrist', 'right_wrist'].map((role, i) => (
                <Camera key={role} label={['头顶相机', '左腕相机', '右腕相机'][i]} role={role} robot={liveRobot} />
              ))}
              <Arms robot={liveRobot} />
            </div>
            <Viewer view={online ? r.view : undefined} plan={r.plan} />
            <div className="lower">
              <section className="panel chat">
                <div className="row heading">
                  <h3>
                    <MessageSquare />
                    任务对话
                  </h3>
                  <span className="grow" />
                  <small>{model}</small>
                </div>
                <div className="scroll" ref={scroller}>
                  <Conversation run={selectedRun} instruction={r.task} />
                </div>
                <div className="composer">
                  <textarea
                    aria-label="任务指令"
                    placeholder="输入要让双臂执行的任务…"
                    value={task}
                    onChange={(e) => write(e.target.value)}
                    maxLength={12000}
                  />
                  <div className="row">
                    <small>
                      步数上限 {c.steps} · {c.sam3 ? 'SAM3 已启用' : '无 SAM3'}
                    </small>
                    <span className="grow" />
                    <button
                      className="primary"
                      disabled={busy || halted || !r.enabled || !task.trim() || !r.images}
                      onClick={() => ask('task')}
                    >
                      <Send />
                      执行任务
                    </button>
                  </div>
                </div>
              </section>
              <aside className="panel controls stack">
                <h3>
                  <Activity />
                  真机控制
                </h3>
                <div className="status">
                  <strong>
                    {halted
                      ? '设备异常'
                      : r.pending
                        ? commands[r.pending] + '中…'
                        : r.enabled
                          ? '已使能 · 保持姿态'
                          : r.connected
                            ? '只读预览'
                            : '等待连接'}
                  </strong>
                  <small>
                    {r.report?.gripper
                      ? '夹爪可能继续运动'
                      : r.report?.confirmed
                        ? '已确认保持姿态'
                        : '软件停止不能替代现场急停'}
                  </small>
                </div>
                {!!r.blockers?.length && <div className="warn">{r.blockers.join(' · ')}</div>}
                <div className="actions">
                  <button
                    disabled={busy || !r.connected || halted || r.enabled || !r.images || !!r.blockers?.length}
                    onClick={() => ask('enable')}
                  >
                    <Power />
                    使能双臂
                  </button>
                  <button disabled={busy || !r.enabled || halted} onClick={() => send('preview_home')}>
                    <Home />
                    回零预检
                  </button>
                  <button disabled={busy || !r.connected} onClick={() => send('cameras')}>
                    <RotateCcw />
                    重连相机
                  </button>
                  <button disabled={busy || !r.connected} onClick={() => ask('release')}>
                    释放控制
                  </button>
                </div>
                {r.plan && r.home_id === r.plan.id && !busy && (
                  <button className="primary" onClick={() => ask('home')}>
                    确认机械回零 · {r.plan.duration.toFixed(1)} s
                  </button>
                )}
                <div className="row">
                  <h3>
                    <Server />
                    推理服务
                  </h3>
                  <span className="grow" />
                  <button onClick={() => go(1)}>管理</button>
                </div>
                <div className="row">
                  {names.map((n) => (
                    <small key={n} className={state.services[n].ready ? 'on' : ''}>
                      {titles[n]} · {status(state.services[n])}
                    </small>
                  ))}
                </div>
                {changed && <small className="warn">服务参数已修改，重启后生效</small>}
                <div className="row">
                  <select
                    aria-label="模型选择"
                    disabled={busy}
                    value={c.mode}
                    onChange={(e) => send('config', {config: {...c, mode: e.target.value}})}
                  >
                    <option value="local">本地 · {c.model}</option>
                    <option value="remote" disabled={!c.remote}>
                      远端 · {c.remote_model}
                    </option>
                  </select>
                  <label className="row">
                    <input
                      type="checkbox"
                      disabled={busy}
                      checked={c.sam3}
                      onChange={(e) => send('config', {config: {...c, sam3: e.target.checked}})}
                    />{' '}
                    SAM3
                  </label>
                </div>
                <button
                  disabled={busy || state.working}
                  onClick={() => send('service', {name: 'all', action: 'start'})}
                >
                  启动推理服务
                </button>
                {(c.mode === 'remote' || c.remote_sam3) && (
                  <button disabled={busy} onClick={() => send('check')}>
                    检查远端连接 {state.remote.model ? ' · 在线' : ''}
                  </button>
                )}
                {id && (
                  <div className="data">
                    <span>步数 / 回合</span>
                    <strong>
                      {r.step} / {r.turn}
                    </strong>
                    <span>上次推理</span>
                    <strong>{last?.seconds ?? '—'} s</strong>
                    <span>已用时间</span>
                    <strong>{duration(running ? Date.now() / 1000 - r.started : selectedRun?.seconds || 0)}</strong>
                    <span>生成 Token</span>
                    <strong>
                      {selectedRun?.replies?.reduce((sum, v) => sum + (v.usage?.completion || 0), 0) || 0}
                    </strong>
                  </div>
                )}
              </aside>
            </div>
          </>
        )}
      </main>
      {confirm && (
        <div className="overlay">
          <div className="panel dialog stack">
            <h2>
              <ShieldCheck /> 确认{commands[confirm]}
            </h2>
            <p>{prompt[confirm]}</p>
            {confirm === 'task' && (
              <>
                <strong>
                  {model} · {c.steps} 步
                </strong>
                <pre>{task}</pre>
                {(c.mode === 'remote' || c.remote_sam3) && <div className="warn">任务和图像将发送至所选远端服务。</div>}
              </>
            )}
            <div className="row">
              <span className="grow" />
              <button onClick={() => ask('')}>取消</button>
              <button disabled={busy} className="primary" onClick={confirmAction}>
                确认{commands[confirm]}
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
createRoot(document.getElementById('root')!).render(<App />);
