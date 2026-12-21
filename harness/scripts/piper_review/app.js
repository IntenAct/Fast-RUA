const runs = JSON.parse(document.getElementById('records').textContent);
const $ = (id) => document.getElementById(id);
const esc = (x) =>
  String(x ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
const paths = {
  video: 'M3 5h13v14H3z M16 10l6-4v12l-6-4',
  bars: 'M4 20V9h3v11zM11 20V4h3v16zM18 20V12h3v8z',
  lock: 'M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3',
  clock: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M12 6v6l4 2',
  chip: 'M5 5h14v14H5zM9 9h6v6H9z M9 2v3m6-3v3M2 9h3m-3 6h3M9 19v3m6-3v3M19 9h3m-3 6h3',
  steps: 'M3 18h5v-5h6V8h6M15 3h6v6',
  terminal: 'M4 5l7 7-7 7M13 19h7',
  file: 'M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h6',
  expand: 'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5',
  chart: 'M2 12h5l3-9 4 18 3-9h5',
  prev: 'M5 5v14M19 5L9 12l10 7z',
  next: 'M19 5v14M5 5l10 7-10 7z',
  play: 'M5 3l15 9-15 9z',
  pause: 'M5 4h4v16H5zM15 4h4v16h-4z',
  close: 'M6 6l12 12M6 18L18 6',
  alert: 'M12 3L2 21h20z M12 9v5m0 3v.2',
  download: 'M12 3v12m-5-5 5 5 5-5M4 15v6h16v-6',
  arrow: 'M6 12h12m-5-5 5 5-5 5',
};
function icon(name, w = 17) {
  return (
    '<svg aria-hidden="true" width="' +
    w +
    '" height="' +
    w +
    '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    paths[name] +
    '"/></svg>'
  );
}
document.querySelectorAll('[data-icon]').forEach((el) => (el.outerHTML = icon(el.dataset.icon)));
const pad = (n) => String(n).padStart(2, '0');
const duration = (s) => pad(Math.floor(s / 60)) + ':' + pad(Math.floor(s % 60));
const time = (r) => r.stamp.slice(-6).replace(/(..)(..)(..)/, '$1:$2:$3');
const date = (r) => r.stamp.slice(0, 8).replace(/(....)(..)(..)/, '$1.$2.$3');
const tag = (r) => '<span class="tag ' + (r.short === '9B' ? 'alt' : '') + '">' + esc(r.short) + '</span>';
const end = (r) =>
  ({operator_stop: '人工停止', episode_over: '执行终止', finish: '模型结束'})[r.end] || r.end || '未知';
const pill = (r) => '<span class="pill ' + (r.end === 'episode_over' ? 'orange' : '') + '">' + esc(end(r)) + '</span>';
const closeList = (r) => r.cells.flatMap((c) => c.closes);
const nErrors = (r) => Object.values(r.problems).reduce((a, b) => a + b, 0);
const type = (c) =>
  c.kind === '运动拒绝' ? 'reject' : c.kind === '人工中断' ? 'halt' : c.kind ? 'bad' : c.closes.length ? 'grip' : 'ok';
const label = (c) => c.kind || (c.closes.length ? '闭爪' : '已执行');
const legend =
  '<div class="legend">' +
  [
    ['ok', '正常'],
    ['grip', '闭爪'],
    ['reject', '动作拒绝'],
    ['bad', '异常'],
    ['halt', '中断'],
  ]
    .map(([cls, text]) => '<span><i class="' + cls + '"></i>' + text + '</span>')
    .join('') +
  '</div>';
let run = runs[0],
  filter = '全部',
  compare = false,
  cursor = 0,
  mode = 0,
  playing = false,
  raf,
  previous,
  activeCell,
  activeShot,
  layout,
  speed = 1;
const cameraNames = ['头顶相机', '左腕相机', '右腕相机'];
const multiDay = date(runs[0]) !== date(runs.at(-1));
function taskName(r) {
  const instruction = r.instruction || '';
  if (/towel|抹布/i.test(instruction)) return '抹布对折';
  if (/paper box|纸盒/i.test(instruction)) {
    if (/apple|苹果/i.test(instruction)) return '苹果入盒';
    if (/orange|橙子/i.test(instruction)) return '橙子入盒';
  }
  return 'PiPER 测试';
}
const mixedTasks = new Set(runs.map(taskName)).size > 1;
const filtered = () => runs.filter((r) => filter === '全部' || r.short === filter);
function issue(r) {
  const error = Object.entries(r.problems).sort((a, b) => b[1] - a[1])[0];
  if (error) return '<span class="red">' + esc(error[0]) + ' × ' + error[1] + '</span>';
  if (r.cells.some((c) => c.output.includes('possible_thin_object'))) return '<span class="green">疑似夹持薄物</span>';
  if (closeList(r).length) return '<span>闭爪 ' + closeList(r).length + ' 次</span>';
  if (r.refused) return '<span class="orange">动作拒绝 × ' + r.refused + '</span>';
  return '<span>' + esc(end(r)) + '</span>';
}
function sidebar() {
  $('count').textContent = filtered().length;
  $('date').textContent = date(run);
  $('filters').innerHTML = ['全部', ...new Set(runs.map((r) => r.short))]
    .map((x) => '<button aria-pressed="' + (filter === x) + '">' + esc(x) + '</button>')
    .join('');
  $('runs').innerHTML = filtered()
    .map(
      (r) =>
        '<button class="run" aria-pressed="' +
        (!compare && r === run) +
        '" title="' +
        esc(r.id) +
        '"><span class="row"><strong>' +
        (multiDay ? date(r).slice(5) + ' ' : '') +
        time(r) +
        '</strong>' +
        tag(r) +
        '<small>' +
        (mixedTasks ? taskName(r) : duration(r.seconds)) +
        '</small></span><span class="row sub">' +
        issue(r) +
        '<span>' +
        r.cells.length +
        ' 轮</span></span></button>',
    )
    .join('');
  $('single').classList.toggle('active', !compare);
  $('multi').classList.toggle('active', compare);
}
function choose(r) {
  run = r;
  compare = false;
  render();
  const el = $('runs').querySelector('[aria-pressed=true]');
  if (el) el.scrollIntoView({block: 'nearest', inline: 'nearest'});
}
$('runs').onclick = (e) => {
  const b = e.target.closest('button');
  if (b) choose(filtered()[[...$('runs').children].indexOf(b)]);
};
$('filters').onclick = (e) => {
  const b = e.target.closest('button');
  if (!b || filter === b.textContent) return;
  filter = b.textContent;
  if (!filtered().includes(run)) run = filtered()[0];
  render();
};
$('single').onclick = () => {
  if (compare) choose(run);
};
$('multi').onclick = () => {
  compare = true;
  render();
};
function modal(title, body) {
  pause();
  $('modalTitle').textContent = title;
  $('modalBody').innerHTML = body;
  $('modal').showModal();
}
$('close').onclick = () => $('modal').close();
$('modal').onclick = (e) => {
  if (e.target === $('modal') && e.target.getBoundingClientRect().top > e.clientY) $('modal').close();
};
const stat = (iconName, t) => '<span>' + icon(iconName, 15) + t + '</span>';
function replay() {
  const title = taskName(run);
  $('workspace').innerHTML = `
 <div class="row hero">
 <div><div class="title"><h1>${title}</h1><span class="name">${time(run)}</span>${pill(run)}</div>
 <div class="meta">${stat('chip', esc(run.model))}${stat('clock', duration(run.seconds))}${stat('steps', run.steps + ' 步')}${stat('terminal', run.cells.length + ' 轮')}</div></div>
 <button class="outline" id="prompt">${icon('file')}任务卡</button></div>
 <div class="shots" id="shots"></div>
 <div class="panel chart">
 <div class="row"><div class="chart-head"><h2 class="caption">${icon('chart', 19)}双臂轨迹</h2><div id="values" class="values"></div></div>
 <div class="switch" id="views"><button>离桌高度</button><button>夹爪开度</button><button>俯仰角</button></div></div>
 <div id="plot"></div>
 <div class="controls"><div class="handles">
 <button id="prev" title="上一轮" aria-label="上一轮">${icon('prev')}</button>
 <button id="play" class="play" title="播放" aria-label="播放">${icon('play')}</button>
 <button id="next" title="下一轮" aria-label="下一轮">${icon('next')}</button></div>
 <div class="clock"><b id="now"></b> / ${duration(run.seconds)}</div>
 <input id="seek" aria-label="回放时间（秒）" type="range" min="0" max="${run.seconds}" step="0.001">
 <select aria-label="回放速度" id="speed">${[0.5, 1, 2, 4, 8].map((n) => '<option value="' + n + '">' + n + '×</option>').join('')}</select></div>
 </div>
 <div class="panel log"><div class="row"><h2 class="caption">${icon('terminal', 19)}执行记录</h2>${legend}</div>
 <div class="strip ${run.cells.length > 35 ? 'dense' : ''}" id="rounds">${run.cells.map((c, i) => '<button class="' + type(c) + '" title="第 ' + c.n + ' 轮 · ' + esc(label(c)) + '" aria-label="第 ' + c.n + ' 轮 · ' + esc(label(c)) + '">' + c.n + '</button>').join('')}</div>
 <div id="detail"></div></div>`;
  $('prompt').onclick = () =>
    modal(
      '任务卡 · ' + time(run),
      '<pre>' + esc(run.id + '\n' + run.model + '\n桌面世界 Z = ' + run.floor + ' mm\n\n' + run.instruction) + '</pre>',
    );
  $('rounds').onclick = (e) => {
    const b = e.target.closest('button');
    if (b) jump([...$('rounds').children].indexOf(b));
  };
  $('prev').onclick = () => jump(activeCell - 1);
  $('next').onclick = () => jump(activeCell + 1);
  $('play').onclick = () => (playing ? pause() : start());
  $('speed').value = speed;
  $('speed').onchange = () => (speed = Number($('speed').value));
  $('seek').oninput = (e) => {
    pause();
    seek(Number(e.target.value));
  };
  $('views').onclick = (e) => {
    const b = e.target.closest('button');
    if (b) {
      mode = [...$('views').children].indexOf(b);
      plot();
      seek(cursor);
    }
  };
  $('plot').onpointerdown = (e) => {
    pause();
    e.currentTarget.setPointerCapture(e.pointerId);
    seekPoint(e);
  };
  $('plot').onpointermove = (e) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) seekPoint(e);
  };
  activeCell = activeShot = null;
  plot();
  // Open at the first code error, otherwise the first grip or final recorded observation.
  const initial =
    run.cells.find((c) => Object.hasOwn(run.problems, c.kind)) ||
    run.cells.find((c) => c.closes.length) ||
    run.cells.at(-1);
  seek(initial?.t || 0);
}
function plot() {
  Array.from($('views').children).forEach((b, i) => b.setAttribute('aria-pressed', i === mode));
  const w = $('plot').clientWidth,
    h = $('plot').clientHeight;
  const left = 35,
    right = w - 13,
    top = 12,
    bottom = h - 23;
  const col = 1 + mode * 2;
  const data = run.trace;
  if (!data.length) {
    layout = null;
    $('plot').textContent = '无轨迹采样';
    return;
  }
  const all = data.flatMap((a) => a.slice(col, col + 2));
  const step = [25, 25, 15][mode];
  const low = Math.min(0, Math.floor(Math.min(...all) / step) * step);
  const high = Math.max(step, Math.ceil(Math.max(...all) / step) * step);
  const x = (s) => left + ((right - left) * s) / (run.seconds || 1);
  const y = (v) => top + ((bottom - top) * (high - v)) / (high - low);
  layout = {x, y, left, right, col};
  let svg = '';
  const ticks = Math.max(1, Math.ceil((high - low) / (step * 4))) * step;
  for (let tick = low; tick <= high; tick += ticks) {
    svg += `<line x1="${left}" y1="${y(tick)}" x2="${right}" y2="${y(tick)}" stroke="#e1e8f1" stroke-dasharray="4 4"/><text x="${left - 8}" y="${y(tick) + 4}" text-anchor="end">${tick}</text>`;
  }
  const divisions = w < 530 ? 4 : 8;
  for (let i = 0; i <= divisions; i++) {
    const s = (run.seconds * i) / divisions;
    svg += `<text x="${x(s)}" y="${h - 3}" text-anchor="middle">${Math.round(s)}s</text>`;
  }
  for (const c of run.cells) {
    if (type(c) === 'ok') continue;
    const color = {grip: '#009a85', bad: '#e86e72', reject: '#e6973c', halt: '#8091ac'}[type(c)];
    svg += `<circle cx="${x(c.t)}" cy="${bottom}" r="3.4" fill="${color}" stroke="white" stroke-width="1"/>`;
  }
  const colors = ['#3265df', '#009984'];
  for (const side of [0, 1]) {
    const pts = data.map((a) => x(a[0]).toFixed(1) + ',' + y(a[col + side]).toFixed(1)).join(' ');
    svg += `<polyline points="${pts}" fill="none" stroke="${colors[side]}" stroke-width="2.4" stroke-linejoin="round" ${side ? 'stroke-dasharray="6 4"' : ''}/>`;
  }
  svg +=
    `<line id="hair" y1="1" y2="${bottom + 3}" stroke="#677a93" stroke-dasharray="4 3"/>` +
    colors
      .map((color, i) => `<circle id="dot${i}" r="${i ? 4 : 5.5}" stroke="white" stroke-width="1.6" fill="${color}"/>`)
      .join('');
  $('plot').innerHTML = '<svg aria-hidden="true" width="100%" height="100%">' + svg + '</svg>';
}
function seekPoint(e) {
  if (layout)
    seek(
      ((e.clientX - $('plot').getBoundingClientRect().left - layout.left) / (layout.right - layout.left)) * run.seconds,
    );
}
function jump(i) {
  pause();
  seek(i < 0 ? 0 : (run.cells[i]?.t ?? run.seconds));
}
function showShots(shot) {
  const [n, t, images] = shot;
  const stamp = n ? '第 ' + n + ' 轮 · ' + duration(t) : '起始画面';
  $('shots').innerHTML = cameraNames
    .map(
      (
        name,
        i,
      ) => `<button class="shot" data-cam="${i}" aria-label="放大${name} · ${stamp}" ${images[i] ? '' : 'disabled'}>
 ${images[i] ? '<img alt="' + name + '" src="' + images[i] + '">' : '暂无快照'}
 <span class="label">${icon('video', 14)}${name}</span><span class="expand">${icon('expand', 14)}</span><span class="stamp">${stamp}</span></button>`,
    )
    .join('');
  $('shots').onclick = (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    const i = Number(b.dataset.cam);
    modal(cameraNames[i] + ' · ' + stamp, '<img alt="' + cameraNames[i] + '" src="' + images[i] + '">');
  };
}
function detail(i) {
  const c = run.cells[i];
  $('prev').disabled = i < 0;
  $('next').disabled = i >= run.cells.length - 1;
  Array.from($('rounds').children).forEach((el, j) => el.setAttribute('aria-pressed', j === i));
  if (!c) {
    $('detail').innerHTML = '<p class="help">起始状态 · 尚无已完成的执行记录</p>';
    return;
  }
  let a = i,
    b = i;
  if (c.error) {
    while (a > 0 && run.cells[a - 1].error === c.error && run.cells[a - 1].code === c.code) a--;
    while (b + 1 < run.cells.length && run.cells[b + 1].error === c.error && run.cells[b + 1].code === c.code) b++;
  }
  const repeat =
    b > a ? '第 ' + run.cells[a].n + '–' + run.cells[b].n + ' 轮连续出现 ' + (b - a + 1) + ' 次相同错误' : '';
  const message =
    c.error
      .split('\n')
      .find((l) => l.includes('note:'))
      ?.replace('note:', '')
      .trim() || c.error.trim().split('\n').at(-1);
  const fatal = run.reason && i === run.cells.length - 1 ? run.reason : '';
  const summary = c.closes
    .map(([s, h]) => (s ? '右' : '左') + '爪闭合时离桌 ' + (h == null ? '未采样' : h.toFixed(1) + ' mm'))
    .join(' · ');
  $('detail').innerHTML = `
 <div class="logtitle"><strong>第 ${c.n} 轮</strong><span class="pill ${type(c)}">${esc(label(c))}</span>
 ${c.pictures?.length ? '<button id="observed">' + icon('video', 15) + '模型所见 · ' + c.pictures.length + ' 张</button>' : ''}
 <span class="time">${duration(c.t)} · 第 ${c.step} 步</span></div>
 ${message ? '<div class="notice ' + type(c) + '">' + icon('alert', 16) + '<span>' + esc(message) + (repeat ? '　' + repeat : '') + '</span></div>' : ''}
 ${summary ? '<p class="help">' + esc(summary) + '</p>' : ''}
 ${fatal ? '<p class="help">' + esc(fatal) + '</p>' : ''}
 <div class="detail"><div><h3>模型生成的 Python</h3><pre class="code">${esc(c.code)}</pre></div>
 <div><h3>执行反馈</h3><pre><span class="err">${esc(c.error)}</span>${c.error && c.output ? '\n' : ''}${esc(c.output || (!c.error ? '无文本输出' : ''))}</pre></div></div>`;
  if ($('observed'))
    $('observed').onclick = () =>
      modal(
        '模型所见 · 第 ' + c.n + ' 轮',
        c.pictures.map((src) => '<img alt="模型收到的画面" src="' + src + '">').join(''),
      );
}
function seek(t) {
  cursor = Math.min(run.seconds, Math.max(0, t));
  $('seek').value = cursor;
  $('now').textContent = duration(cursor);
  const i = run.cells.findLastIndex((c) => c.t <= cursor);
  if (i !== activeCell) {
    activeCell = i;
    detail(i);
  }
  const shot = run.shots.findLast((s) => s[1] <= cursor);
  if (shot !== activeShot) {
    activeShot = shot;
    showShots(shot);
  }
  if (!layout) {
    $('values').textContent = '无采样';
    return;
  }
  const {x, y, col} = layout;
  const row = run.trace.findLast((s) => s[0] <= cursor) || run.trace[0];
  $('hair').setAttribute('x1', x(cursor));
  $('hair').setAttribute('x2', x(cursor));
  $('values').innerHTML = ['左臂', '右臂']
    .map((s, j) => {
      const v = row[col + j];
      $('dot' + j).setAttribute('cx', x(cursor));
      $('dot' + j).setAttribute('cy', y(v));
      return (
        '<span><i class="dot ' +
        (j ? 'right' : '') +
        '"></i>' +
        s +
        ' <b>' +
        v.toFixed(1) +
        '</b>' +
        (mode === 2 ? '°' : 'mm') +
        '</span>'
      );
    })
    .join('');
}
function pause() {
  cancelAnimationFrame(raf);
  playing = false;
  if ($('play')) {
    $('play').innerHTML = icon('play');
    $('play').title = '播放';
    $('play').setAttribute('aria-label', '播放');
  }
}
function start() {
  if (cursor >= run.seconds) seek(0);
  playing = true;
  previous = performance.now();
  $('play').innerHTML = icon('pause');
  $('play').title = '暂停';
  $('play').setAttribute('aria-label', '暂停');
  function tick(now) {
    if (!playing) return;
    if (now - previous >= 40) {
      seek(cursor + ((now - previous) / 1000) * speed);
      previous = now;
    }
    if (cursor >= run.seconds) pause();
    else raf = requestAnimationFrame(tick);
  }
  raf = requestAnimationFrame(tick);
}
window.addEventListener('resize', () => {
  if (!compare) {
    plot();
    seek(cursor);
  }
});
function comparison() {
  const list = filtered();
  const total = (fn) => list.filter(fn).length;
  const stats = [
    ['steps', '执行过动作', total((r) => r.steps > 0), '动作步数大于零'],
    ['chip', '执行过闭爪', total((r) => closeList(r).length), '独立闭爪指令有返回'],
    ['alert', '出现代码异常', total((r) => nErrors(r) > 0), '不含运动拒绝和中断'],
  ];
  const headings = [
    '开始时间',
    '任务',
    '模型',
    '耗时',
    '轮次',
    '动作步',
    '执行分布',
    '代码异常',
    '拒绝',
    '左爪 mm',
    '右爪 mm',
    '结束方式',
  ];
  const height = (r, side) => {
    const h = closeList(r).find((c) => c[0] === side)?.[1];
    return h == null ? '—' : h.toFixed(1);
  };
  const table = list.map((r, i) => [
    '<button data-row="' +
      i +
      '">' +
      (multiDay ? date(r).slice(5) + ' ' : '') +
      time(r) +
      icon('arrow', 14) +
      '</button>',
    taskName(r),
    tag(r),
    duration(r.seconds),
    r.cells.length,
    r.steps,
    '<div class="strip">' +
      r.cells.map((c) => '<i title="第 ' + c.n + ' 轮 · ' + esc(label(c)) + '" class="' + type(c) + '"></i>').join('') +
      '</div>',
    '<span class="' + (nErrors(r) ? 'red' : '') + '">' + nErrors(r) + '</span>',
    r.refused ?? '—',
    height(r, 0),
    height(r, 1),
    pill(r),
  ]);
  $('workspace').innerHTML = `
 <div class="row hero"><div><h1>测试对比</h1><div class="meta">${date(list.at(-1))}　${time(list.at(-1))} – ${multiDay ? date(list[0]) + ' ' : ''}${time(list[0])}　·　${list.length} 次测试</div></div>
 <button id="export" class="outline">${icon('download')}导出 CSV</button></div>
 <div class="metrics">${stats.map(([ic, name, n, help]) => '<div class="metric panel"><div class="caption">' + icon(ic) + name + '</div><strong>' + n + ' <small>/ ' + list.length + ' 次</small></strong><small>' + help + '</small></div>').join('')}</div>
 <div class="panel summary"><div class="row"><h2>执行明细</h2>${legend}</div>
 <div class="tablebox"><table><thead><tr>${headings.map((h) => '<th>' + h + '</th>').join('')}</tr></thead>
 <tbody>${table.map((row) => '<tr>' + row.map((v) => '<td>' + v + '</td>').join('') + '</tr>').join('')}</tbody></table></div>
 <p class="help">点击开始时间进入回放。每格代表一轮，拒绝列仅统计实际请求被拒次数。<br>
 左右爪读数取首次独立闭爪指令返回时最接近的轨迹采样，按当次桌面换算 TCP 离桌高度。横线表示没有对应记录。闭爪反馈不能单独证明抓取成功。</p></div>`;
  $('workspace')
    .querySelectorAll('[data-row]')
    .forEach((b) => (b.onclick = () => choose(list[Number(b.dataset.row)])));
  $('export').onclick = () => {
    const rows = list.map((r) => [
      date(r),
      time(r),
      taskName(r),
      r.model,
      r.seconds,
      r.cells.length,
      r.steps,
      r.floor,
      nErrors(r),
      r.refused,
      r.previews,
      closeList(r).length,
      r.unconfirmed,
      height(r, 0),
      height(r, 1),
      end(r),
    ]);
    const cols = [
      '日期',
      '时间',
      '任务',
      '模型',
      '耗时 (s)',
      '轮次',
      '动作步',
      '桌面 Z (mm)',
      '代码异常',
      '动作拒绝',
      '预演不可达',
      '闭爪次数',
      '抓取未确认次数',
      '左爪首次离桌 (mm)',
      '右爪首次离桌 (mm)',
      '结束方式',
    ];
    const quote = (v) =>
      '"' +
      String(v ?? '')
        .replace(/^[=+@-]/, (m) => (typeof v === 'number' ? m : "'" + m))
        .replaceAll('"', '""') +
      '"';
    const csv = [cols, ...rows].map((row) => row.map(quote).join(',')).join('\r\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob(['\ufeff', csv], {type: 'text/csv;charset=utf-8'}));
    a.download = 'piper-tests-' + date(list[0]) + '.csv';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
}
function render() {
  pause();
  sidebar();
  if (compare) comparison();
  else replay();
}
render();
