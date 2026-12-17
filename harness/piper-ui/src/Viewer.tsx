import {useMemo, useEffect, useRef, useState} from 'react';
import {Box, Maximize2, RotateCcw, Trash2} from 'lucide-react';
import {createScene, loadModel, errors, sides} from './scene';
import type {IKFeedback, IKPlan, Run} from './protocol';

export default function Viewer({view, plan, run}: {view?: IKFeedback; plan?: IKPlan; run?: Run}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const scene = useRef<ReturnType<typeof createScene> | null>(null);
  const [error, setError] = useState('');
  const [time, seek] = useState(0);
  const [playing, play] = useState(false);
  const [ready, set] = useState(false);
  const frames = run?.trajectory;
  const visible = !!(view || frames?.length);
  const current = frames?.[time]?.view || view;
  const plans = useMemo(() => {
    let previous: IKPlan | undefined;
    return frames?.map((frame) => (previous = frame.plan || previous));
  }, [frames]);
  const target = plans?.[time] || plan;
  useEffect(() => {
    if (!visible) return;
    let active = true;
    loadModel()
      .then((model) => {
        if (active && canvas.current) {
          scene.current = createScene(canvas.current, model);
          set(true);
        }
      })
      .catch((e) => setError(e.message));
    return () => {
      active = false;
      scene.current?.dispose();
      scene.current = null;
      set(false);
    };
  }, [visible]);
  useEffect(() => {
    if (current && ready) scene.current?.update(current, target);
  }, [current, target, ready]);
  useEffect(() => {
    if (playing && frames) {
      if (time >= frames.length - 1) {
        play(false);
        return;
      }
      const t = setTimeout(() => seek(time + 1), Math.max(10, 1000 * (frames[time + 1].t - frames[time].t)));
      return () => clearTimeout(t);
    }
  }, [playing, frames, time]);
  return (
    <section className="panel viewer">
      <div className="row heading">
        <h3>
          <Box /> {run ? '轨迹回放' : '三维工作空间'}
        </h3>
        <span className="legend">
          <b /> 实测轨迹 <b /> 规划轨迹 <b /> 目标姿态
        </span>
        <span className="grow" />
        <button onClick={() => scene.current?.view('Top')}>俯视</button>
        <button onClick={() => scene.current?.view('Front')}>正视</button>
        <button title="复位视角" onClick={() => scene.current?.view('Reset')}>
          <RotateCcw />
        </button>
        <button title="清除轨迹" onClick={() => scene.current?.clear()}>
          <Trash2 />
        </button>
        <button title="展开三维视图" onClick={(e) => e.currentTarget.closest('section')?.classList.toggle('expanded')}>
          <Maximize2 />
        </button>
      </div>
      {visible && !error ? (
        <div className="viewport">
          <canvas ref={canvas} />
          <i data-side="left">L</i>
          <i data-side="right">R</i>
          <small>拖动旋转 · Ctrl + 滚轮缩放</small>
        </div>
      ) : (
        <div className="empty grid-bg">
          <Box size={30} />
          {error || '连接设备后显示实测姿态和运动轨迹'}
        </div>
      )}
      {target && current && (
        <div className="row metrics">
          预计 {target.duration.toFixed(2)} s{' '}
          {sides.map((s) => (
            <span key={s}>
              {s === 'left' ? '左' : '右'}臂误差 {errors(current.arms[s].tcp, target.arms[s].target)}
            </span>
          ))}
        </div>
      )}
      {!!frames?.length && (
        <div className="row metrics">
          <button
            onClick={() => {
              if (time === frames.length - 1) {
                scene.current?.clear();
                seek(0);
              }
              play(!playing);
            }}
          >
            {playing ? '暂停' : '播放'}
          </button>
          <input
            aria-label="回放进度"
            className="grow"
            type="range"
            min={0}
            max={frames.length - 1}
            value={time}
            onChange={(e) => {
              scene.current?.clear();
              seek(+e.target.value);
            }}
          />
          {(frames[time].t - frames[0].t).toFixed(1)} s
        </div>
      )}
    </section>
  );
}
