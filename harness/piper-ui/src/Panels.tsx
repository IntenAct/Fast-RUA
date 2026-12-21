import {useEffect, useRef, useState} from 'react';
import {
  Activity,
  RefreshCw,
  Play,
  Square,
  FileText,
  Download,
  Search,
  Save,
  Cpu,
  SlidersHorizontal,
  CheckCircle,
  History,
  MessageSquare,
  Terminal,
  Images,
} from 'lucide-react';
import {api, names, titles, duration} from './protocol';
import type {Config, Name, State, Settings, Run, Service} from './protocol';
import Viewer from './Viewer';

export function status(s: Service) {
  return s.busy || (s.ready ? (s.owned ? '运行中' : '外部服务') : s.error ? '异常' : s.owned ? '未就绪' : '未启动');
}
type Common = {state: State; settings: Settings; send: (path: string, body?: object) => Promise<boolean>};

function Logs({name}: {name: Name}) {
  const [text, set] = useState(''),
    [auto, follow] = useState(true),
    [filter, search] = useState('');
  const pre = useRef<HTMLPreElement>(null);
  const url = '/api/logs?name=' + name;
  useEffect(() => {
    if (!auto) return;
    let active = true;
    const load = async () => {
      try {
        const r = await fetch(url);
        const t = await r.text();
        if (active) set(t);
      } catch {
        if (active) set('日志连接中断');
      }
    };
    load();
    const t = setInterval(load, 1800);
    return () => {
      active = false;
      clearInterval(t);
    };
  }, [auto, url]);
  useEffect(() => {
    if (auto && pre.current) pre.current.scrollTop = pre.current.scrollHeight;
  }, [text, auto]);
  return (
    <section className="panel">
      <div className="heading row">
        <h3>
          <Terminal />
          {titles[name]} 日志
        </h3>
        <span className="grow" />
        <Search />
        <input placeholder="搜索日志" value={filter} onChange={(e) => search(e.target.value)} />
        <button onClick={() => follow(!auto)}>{auto ? '暂停' : '跟随'}</button>
        <a className="btn" href={url} download={name + '.log'}>
          <Download />
          下载
        </a>
      </div>
      <pre ref={pre} className="logs">
        {text
          ? text
              .split('\n')
              .filter((l) => l.toLowerCase().includes(filter.toLowerCase()))
              .join('\n')
          : '暂无本机托管日志'}
      </pre>
    </section>
  );
}

export function ModelSelect({
  config: c,
  models,
  disabled,
  editing = false,
  onChange,
}: {
  config: Config;
  models: string[];
  disabled: boolean;
  editing?: boolean;
  onChange: (config: Config) => void;
}) {
  const shared = c.sam3 && !c.remote_sam3 && c.sam3_gpu === 0;
  const presets = [
    {size: '4B', gpus: '0', gpu_memory: shared ? 0.65 : 0.85},
    {size: '9B', gpus: '0,1', gpu_memory: 0.74},
  ].map(({size, gpus, gpu_memory}) => ({
    size,
    model: `fast-rua-${size.toLowerCase()}-sft`,
    model_path: models.find((path) => path.endsWith(`/Fast-RUA-${size}-SFT`)),
    gpus,
    gpu_memory,
  }));
  const current = presets.find((p) => p.model === c.model && p.model_path === c.model_path && !c.upstream);
  function choose(value: string) {
    const preset = presets.find((p) => p.size === value);
    if (!preset || preset === current) {
      onChange({...c, mode: value === 'remote' ? 'remote' : 'local'});
    } else if (preset.model_path) {
      const {model, model_path, gpus, gpu_memory} = preset;
      onChange({...c, mode: 'local', model, model_path, gpus, gpu_memory, upstream: ''});
    }
  }
  return (
    <select
      aria-label="模型选择"
      disabled={disabled}
      value={c.mode === 'remote' ? 'remote' : (current?.size ?? 'custom')}
      onChange={(e) => choose(e.target.value)}
    >
      {presets.map(({size, model_path}) => (
        <option key={size} value={size} disabled={!model_path}>
          本地 · Fast-RUA {size}
          {!model_path && '（未找到）'}
        </option>
      ))}
      {!current && <option value="custom">本地 · {c.model}</option>}
      <option value="remote" disabled={!editing && !c.remote}>
        远端 · {c.remote_model}
      </option>
    </select>
  );
}

export function InferenceToggle({state, settings, send, disabled}: Common & {disabled: boolean}) {
  const {config} = settings;
  const [sending, setSending] = useState(false);
  const stopping = names.some((n) => state.services[n].busy === '停止中');
  const managed = state.working || names.some((n) => state.services[n].owned);
  const local = names.filter((n) => (n === 'sam3' ? config.sam3 && !config.remote_sam3 : config.mode === 'local'));
  if (!managed && !local.length) return null;

  const external = !managed && local.every((n) => state.services[n].ready);
  const stop = managed || external;
  const toggle = async () => {
    setSending(true);
    try {
      await send('service', {name: 'all', action: stop ? 'stop' : 'start'});
    } finally {
      setSending(false);
    }
  };
  return (
    <button
      className={stop ? '' : 'primary'}
      disabled={disabled || sending || stopping || external}
      title={external ? '外部服务由启动它的进程管理' : stop ? '仅停止工作台启动的本地服务' : '按当前配置启动推理服务'}
      onClick={toggle}
    >
      {stop ? <Square /> : <Play />}
      {stopping ? '正在停止服务…' : stop ? '停止推理服务' : '启动推理服务'}
    </button>
  );
}

export function Services({state, settings, send}: Common) {
  const [name, select] = useState<Name>('vllm');
  const cmd = (name: string, action: string) => send('service', {name, action});
  const disabled = !!state.robot.pending;
  return (
    <div className="stack">
      <div className="row title">
        <h2>服务管理</h2>
        <span className="grow" />
        <button onClick={() => send('check')}>
          <RefreshCw />
          检查连接
        </button>
        <InferenceToggle state={state} settings={settings} send={send} disabled={disabled} />
      </div>
      <div className="services">
        {names.map((n) => {
          const s = state.services[n];
          return (
            <article className="panel padded stack" key={n}>
              <div className="row">
                <h3>
                  <Activity />
                  {titles[n]}
                </h3>
                <span className="grow" />
                <span className={'badge ' + (s.ready ? 'good' : '')}>{status(s)}</span>
              </div>
              <div className="data">
                <span>监听端口</span>
                <strong>{s.port}</strong>
                <span>进程 PID</span>
                <strong>{s.pid || '—'}</strong>
                <span>运行时间</span>
                <strong>{s.started ? duration(Date.now() / 1000 - s.started) : '—'}</strong>
              </div>
              {s.pending && <small className="warn">配置已修改，需重启生效</small>}
              {s.error && <div className="warn">{s.error}</div>}
              {s.owned && (
                <details>
                  <summary>当前运行参数</summary>
                  <pre>{JSON.stringify(s.active, null, 2)}</pre>
                </details>
              )}
              <div className="row buttons">
                <button disabled={disabled || state.working || s.owned || s.ready} onClick={() => cmd(n, 'start')}>
                  <Play />
                  启动
                </button>
                <button disabled={disabled || !s.owned} onClick={() => cmd(n, 'stop')}>
                  <Square />
                  停止
                </button>
                <button disabled={disabled || state.working || !s.owned} onClick={() => cmd(n, 'restart')}>
                  <RefreshCw />
                  重启
                </button>
                <button onClick={() => select(n)}>
                  <FileText />
                  日志
                </button>
              </div>
            </article>
          );
        })}
      </div>
      <section className="panel padded stack">
        <h3>
          <Cpu />
          计算资源
        </h3>
        {state.gpu.length ? (
          state.gpu.map(([id, n, used, total]) => (
            <div className="row" key={id}>
              <b>GPU {id}</b> {n}
              <progress className="grow" max={+total} value={+used} />
              {used} / {total} MiB
            </div>
          ))
        ) : (
          <small>未检测到可用 GPU</small>
        )}
        {(['remote', 'remote_sam3'] as const).map(
          (k) =>
            settings.config[k] && (
              <div className="row" key={k}>
                {k === 'remote' ? '远端模型' : '远端 SAM3'} <code>{settings.config[k]}</code>
                <span className="grow" />
                {health(state.remote[k === 'remote' ? 'model' : 'sam3'])}
              </div>
            ),
        )}
      </section>
      <Logs key={name} name={name} />
    </div>
  );
}
function health(ready?: boolean) {
  return ready === undefined ? '待检查' : ready ? '已连接' : '连接失败';
}
const groups: [string, Record<string, string>][] = [
  [
    '模型与 GPU',
    {
      mode: '模型选择',
      model: '本地模型名称',
      model_path: '模型目录',
      gpus: 'vLLM GPU 编号',
      gpu_memory: '显存利用率 (0–1)',
      vllm_port: 'vLLM 端口',
      model_len: '上下文长度',
      sequences: '最大并发数',
      images: '最大图片数',
    },
  ],
  [
    '推理与网关',
    {
      temperature: 'Temperature',
      top_p: 'Top P',
      tokens: '最大生成 Token',
      gateway_port: 'Gateway 端口',
      upstream: '上游完整 URL · 留空使用本地 vLLM',
      timeout: '请求超时 (秒)',
    },
  ],
  [
    'SAM3 分割',
    {
      sam3: '启用 SAM3',
      sam3_path: '本机权重文件',
      sam3_gpu: 'SAM3 GPU 编号',
      sam3_port: 'SAM3 端口',
      remote_sam3: '远端 SAM3 URL · 留空使用本机',
    },
  ],
  ['远端推理', {remote: 'API Base · 包含 /v1', remote_model: '远端模型名称'}],
  [
    '任务与工作台',
    {steps: '最大步数', turns: '最大回合', results: '结果目录 · 相对于 runs', web_port: '网页端口 · 重启工作台后生效'},
  ],
];
export function SettingsPage({state, settings, send}: Common) {
  const [c, set] = useState(settings.config),
    [key, secret] = useState(''),
    [clear, remove] = useState(false);
  const change = (k: string, v: string | boolean | number) => set({...c, [k]: v});
  async function save(apply = false) {
    if (await send('config', {config: c, key: clear ? '' : key || undefined})) {
      secret('');
      remove(false);
      if (apply) await send('service', {name: 'all', action: 'restart'});
    }
  }
  const dirty = JSON.stringify(c) !== JSON.stringify(settings.config) || !!key || clear;
  return (
    <div className="stack">
      <div className="row title">
        <h2>系统设置</h2>
        <small>{dirty ? '有未保存的更改' : '已同步'}</small>
        <span className="grow" />
        <button
          onClick={() => {
            set(settings.defaults);
            secret('');
            remove(false);
          }}
        >
          恢复默认值
        </button>
        <button disabled={dirty} onClick={() => send('check')}>
          检查连接
        </button>
        <button onClick={() => save()}>
          <Save />
          保存配置
        </button>
        <button
          className="primary"
          onClick={() => {
            if (window.confirm('将重启工作台托管的推理服务，并按新配置启动。继续吗？')) save(true);
          }}
        >
          保存并重启推理服务
        </button>
      </div>
      <div className="settings">
        {groups.map(([group, fields]) => (
          <section key={group} className="panel padded">
            <h3>
              <SlidersHorizontal />
              {group}
            </h3>
            <div className="fields">
              {Object.entries(fields).map(([k, label]) => (
                <label
                  key={k}
                  className={['model_path', 'remote', 'upstream', 'remote_sam3', 'sam3_path'].includes(k) ? 'wide' : ''}
                >
                  {label}
                  {k === 'mode' ? (
                    <ModelSelect
                      config={c}
                      models={settings.models}
                      disabled={!!state.robot.pending || state.working}
                      editing
                      onChange={set}
                    />
                  ) : k === 'sam3' ? (
                    <input type="checkbox" checked={c.sam3} onChange={(e) => change(k, e.target.checked)} />
                  ) : (
                    <input
                      list={k === 'model_path' ? 'paths' : undefined}
                      value={String(c[k])}
                      type={typeof settings.defaults[k] === 'number' ? 'number' : 'text'}
                      step="any"
                      onChange={(e) =>
                        change(
                          k,
                          e.target.type === 'number'
                            ? e.target.value === ''
                              ? ''
                              : Number(e.target.value)
                            : e.target.value,
                        )
                      }
                    />
                  )}
                </label>
              ))}
              {group === '模型与 GPU' && (
                <>
                  <datalist id="paths">
                    {settings.models.map((m) => (
                      <option key={m}>{m}</option>
                    ))}
                  </datalist>
                  <div className="wide row">
                    {state.gpu.map(([id, n, used, total]) => (
                      <button
                        key={id}
                        className={c.gpus.split(',').includes(id) ? 'selected' : ''}
                        onClick={() => {
                          const a = new Set(c.gpus.split(',').filter(Boolean));
                          if (a.has(id)) a.delete(id);
                          else a.add(id);
                          change('gpus', [...a].join(','));
                        }}
                      >
                        GPU {id} · {n} · {used}/{total} MiB
                      </button>
                    ))}
                  </div>
                </>
              )}
              {group === '远端推理' && (
                <>
                  <label className="wide">
                    API Key
                    <input
                      type="password"
                      autoComplete="new-password"
                      placeholder={
                        settings.hasKey && c.remote === settings.config.remote ? '已保存 · 留空保留原密钥' : '可选'
                      }
                      value={key}
                      onChange={(e) => secret(e.target.value)}
                    />
                  </label>
                  <label>
                    <input type="checkbox" checked={clear} onChange={(e) => remove(e.target.checked)} />
                    清除当前地址密钥
                  </label>
                  <small>
                    模型 {health(state.remote.model)} · SAM3 {health(state.remote.sam3)}
                  </small>
                </>
              )}
            </div>
          </section>
        ))}
        <section className="panel padded">
          <h3>工作台访问</h3>
          <p>局域网免登录。请仅向可信设备开放端口。默认启动工作台会使能双臂、打开双爪并回零。</p>
          <p>保存配置不会自动重启服务。模型路径使用工作站上的目录。修改网页端口后需在工作站重启控制台。</p>
        </section>
      </div>
    </div>
  );
}

export function Conversation({run, instruction}: {run?: Run; instruction?: string}) {
  const [photo, expand] = useState('');
  const turns = [...new Set([...(run?.replies || []), ...(run?.cells || [])].map((v) => v.turn))].sort((a, b) => a - b);
  return (
    <>
      <div className="conversation">
        {!run && !instruction ? (
          <div className="empty">
            <MessageSquare size={30} />
            等待任务指令
          </div>
        ) : (
          <div className="user">{run?.instruction || instruction}</div>
        )}
        {turns.map((n) => {
          const reply = run?.replies?.find((r) => r.turn === n);
          return (
            <article key={n}>
              <div className="row">
                <strong>Fast-RUA</strong>
                <small>
                  回合 {n} · {reply?.seconds ?? '—'} s · {reply?.usage?.completion ?? 0} tokens
                </small>
              </div>
              {reply?.text && <p>{reply.text}</p>}
              {run?.cells
                ?.filter((c) => c.turn === n)
                .map((c) => (
                  <div key={c.cell}>
                    <pre className="code">{c.code}</pre>
                    <pre>{c.output}</pre>
                    {c.error && <p className="warn">{c.error}</p>}
                  </div>
                ))}
            </article>
          );
        })}
        {!!run?.images?.length && (
          <>
            <h4>
              <Images /> 模型观测
            </h4>
            <div className="pictures">
              {run.images.map((n) => {
                const url = '/api/picture?id=' + encodeURIComponent(run.id) + '&name=' + encodeURIComponent(n);
                return <img alt={n} loading="lazy" key={n} src={url} onClick={() => expand(url)} />;
              })}
            </div>
          </>
        )}
        {run?.end && (
          <p className="outcome">
            <CheckCircle /> {run.end === 'operator_stop' ? '任务已人工停止' : run.end}{' '}
            {run.finish && (
              <>
                · {run.finish.status} {run.finish.summary}
              </>
            )}
          </p>
        )}
        {run?.errors?.map((e, i) => (
          <p className="warn" key={i}>
            {e}
          </p>
        ))}
      </div>
      {photo && (
        <div className="overlay" onClick={() => expand('')}>
          <img src={photo} alt="模型观测" />
        </div>
      )}
    </>
  );
}

export function HistoryPage() {
  const [list, set] = useState<Run[]>([]),
    [run, show] = useState<Run>(),
    [error, fail] = useState(''),
    [q, search] = useState('');
  useEffect(() => {
    api<Run[]>('history')
      .then(set)
      .catch((e) => fail(e.message));
  }, []);
  return (
    <div className="stack">
      <div className="title row">
        <h2>历史记录</h2>
        <span className="grow" />
        <Search />
        <input value={q} placeholder="任务、时间、模型或结束原因" onChange={(e) => search(e.target.value)} />
      </div>
      {error && <div className="warn">{error}</div>}
      <div className="history">
        <aside className="panel">
          {list
            .filter((r) => [r.instruction, r.id, r.model, r.end].join(' ').toLowerCase().includes(q.toLowerCase()))
            .map((r) => (
              <button
                className={r.id === run?.id ? 'selected' : ''}
                key={r.id}
                onClick={() =>
                  api<Run>('run?history=1&id=' + encodeURIComponent(r.id))
                    .then(show)
                    .catch((e) => fail(e.message))
                }
              >
                <small>{r.id}</small>
                <strong>{r.instruction || '未完成任务'}</strong>
                <small>
                  {r.model} · {r.end} · {r.seconds} s
                </small>
              </button>
            ))}
        </aside>
        <div className="stack">
          {run ? (
            <>
              <div className="panel padded stack">
                <h3>
                  <History />
                  {run.id}
                </h3>
                <small>
                  {run.model} · {run.step} 步 · {run.turns} 回合 · {run.seconds} s · {run.tokens?.completion} tokens
                </small>
                {!!run.trajectory?.length && <Viewer key={run.id} run={run} />}
                <Conversation run={run} />
                <details>
                  <summary>运动和停止记录</summary>
                  <pre>{JSON.stringify({states: run.states, stop: run.operator_stop}, null, 2)}</pre>
                </details>
              </div>
            </>
          ) : (
            <div className="panel empty">
              <History size={32} />
              选择一条任务记录
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
