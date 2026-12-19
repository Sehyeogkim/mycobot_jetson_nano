'use strict';
const $ = (s, root = document) => root.querySelector(s);
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const clock = date => date.toTimeString().slice(0, 8);
const feeds = [];
let toastTimer, capturing = false, recording;

function notify(message) {
  clearTimeout(toastTimer);
  $('#toast').textContent = message;
  $('#toast').hidden = false;
  toastTimer = setTimeout(() => $('#toast').hidden = true, 3500);
}

async function api(path, post = false) {
  const response = await fetch('/api/' + path, {
    method: post ? 'POST' : 'GET', headers: {'X-Monitor':'1'}, signal: AbortSignal.timeout(5500)
  });
  const data = await response.json();
  if (!response.ok) throw Error(data.error || '요청을 처리할 수 없습니다.');
  return data;
}

function draw(feed, image) {
  const canvas = feed.canvas, ctx = canvas.getContext('2d', {alpha:false});
  const {width:w, height:h} = image;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.fillStyle = '#101622';
  ctx.fillRect(0, 0, w, h);
  ctx.save();
  ctx.translate(w/2, h/2);
  ctx.rotate(feed.rotation * Math.PI / 2);
  if (feed.rotation % 2) ctx.scale(h/w, h/w);
  ctx.drawImage(image, -w/2, -h/2);
  ctx.restore();
}

async function preview(feed) {
  let seq = '';
  for (;;) {
    try {
      if (document.hidden && !recording) { await wait(400); continue; }
      const res = await fetch('/frame/' + feed.key + '.jpg?after=' + seq, {signal: AbortSignal.timeout(2600)});
      if (res.status === 204) continue;
      if (!res.ok) throw Error();
      const frame = await createImageBitmap(await res.blob());
      draw(feed, frame);
      frame.close();
      seq = res.headers.get('X-Sequence');
      feed.last = performance.now();
      feed.canvas.dataset.seq = seq;
    } catch { await wait(450); }
  }
}

function add(key, label, rotation) {
  const element = $('#feed').content.firstElementChild.cloneNode(true);
  const feed = {key, element, canvas:$('canvas', element), last:-Infinity, live:false,
                rotation:Number(localStorage.getItem(key + '-rotate') ?? rotation)};
  $('.name', element).textContent = label;
  $('.number', element).textContent = '0' + (feeds.length + 1);
  for (const btn of element.querySelectorAll('[data-action]')) {
    btn.onclick = async () => {
      const action = btn.dataset.action;
      if (action === 'rotate') {
        feed.rotation = (feed.rotation + 1) % 4;
        localStorage.setItem(key + '-rotate', feed.rotation);
        return;
      }
      if (action === 'expand') {
        try {
          if (document.fullscreenElement) await document.exitFullscreen();
          else await $('.view', element).requestFullscreen();
        } catch { notify('이 브라우저는 전체 화면을 지원하지 않습니다.'); }
        return;
      }
      btn.disabled = true;
      try {
        feed.last = -Infinity;
        await api(key + '/' + action, true);
      } catch { notify('카메라 서버 연결을 확인하세요.'); }
      finally { btn.disabled = false; }
    };
  }
  $('#feeds').append(element);
  feeds.push(feed);
  preview(feed);
}

function render(feed, data) {
  const el = feed.element;
  const state = data?.state === 'live' && performance.now() - feed.last > 2000
    ? 'stalled' : data?.state || 'disconnected';
  feed.live = state === 'live';
  el.classList.toggle('live', feed.live);
  const message = {
    offline:['OFF', data?.error ? '카메라 연결과 접근 권한을 확인한 뒤 다시 연결하세요.' : '꺼짐 · 다시 연결 버튼으로 켜세요.'],
    stalled:['지연', '새 영상이 도착하지 않습니다.'],
    disconnected:['OFF', 'Mac의 카메라 서버에 연결할 수 없습니다.'],
    starting:['연결 중', data?.error ? '영상 수신이 끊겨 다시 연결 중입니다.' : '첫 프레임을 기다리고 있습니다.'], live:['LIVE', '']
  }[state];
  $('.badge', el).textContent = message[0];
  $('.notice', el).textContent = message[1];
  $('.notice', el).title = data?.error || '';
  $('.device', el).textContent = data?.device || '—';
  $('.size', el).textContent = feed.live ? feed.canvas.width + ' × ' + feed.canvas.height : '—';
  $('.fps', el).textContent = (feed.live ? data.fps.toFixed(1) : '—') + ' FPS';
}

async function statusLoop() {
  for (;;) {
    let state;
    try { state = await api('status'); } catch {}
    feeds.forEach(feed => render(feed, state?.[feed.key]));
    const count = feeds.filter(f => f.live).length;
    $('#connection').textContent = state ? '카메라 ' + count + ' / 2 연결' : '서버 연결 끊김';
    $('#connection').classList.toggle('ok', count === 2);
    $('#capture').disabled = count !== 2 || capturing;
    $('#record').disabled = !recording && count !== 2;
    if (recording && count !== 2) stopRecording('연결이 끊겨 녹화를 종료했습니다.');
    await wait(700);
  }
}

function galleryItem(pair) {
  const button = document.createElement('button');
  button.className = 'pair';
  const date = new Date(pair.time);
  const label = date.toLocaleDateString('ko-KR') + ' ' + clock(date);
  button.title = label + ' · 원본 보기';
  for (const feed of feeds) {
    const img = new Image();
    img.src = '/captures/' + pair.id + '/' + feed.key + '.jpg';
    img.alt = $('.name', feed.element).textContent;
    img.loading = 'lazy';
    button.append(img);
  }
  const time = document.createElement('time'), gap = document.createElement('small');
  time.textContent = clock(date);
  gap.textContent = '수신 차이 ' + pair.skew_ms + ' ms';
  time.append(gap);
  button.append(time);
  button.onclick = () => {
    $('#pairTitle').textContent = label + ' · 원본';
    $('#pair').replaceChildren();
    for (const img of button.querySelectorAll('img')) {
      const link = document.createElement('a');
      link.href = img.src;
      link.download = pair.id + '-' + img.src.split('/').pop();
      const copy = img.cloneNode();
      copy.loading = 'eager';
      link.append(copy, img.alt + ' 다운로드 ↓');
      $('#pair').append(link);
    }
    $('dialog').showModal();
  };
  return button;
}

async function refresh() {
  $('#gallery').replaceChildren(...(await api('captures')).map(galleryItem));
}
$('#dismiss').onclick = () => $('dialog').close();
$('#capture').onclick = async () => {
  capturing = $('#capture').disabled = true;
  try {
    const pair = await api('capture', true);
    await refresh();
    $('#gallery').scrollLeft = 0;
    notify('원본 2장 저장 완료 · 수신 차이 ' + pair.skew_ms + ' ms');
  } catch (err) { notify(err.message); }
  finally { capturing = false; }
};

function stopRecording(message) {
  clearInterval(recording.timer);
  recording.recorder.stop();
  recording = null;
  $('#record').classList.remove('on');
  $('#record span').textContent = '녹화';
  if (message) notify(message);
}

$('#record').onclick = () => {
  if (recording) return stopRecording();
  if (!window.MediaRecorder || !HTMLCanvasElement.prototype.captureStream)
    return notify('녹화는 최신 Chrome에서 이용하세요.');
  const canvas = document.createElement('canvas');
  canvas.width = 2560;
  canvas.height = 720;
  const ctx = canvas.getContext('2d');
  const start = Date.now(), chunks = [];
  const paint = () => {
    ctx.fillStyle = '#101622';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    feeds.forEach(({canvas:source}, i) => {
      const scale = Math.min(1280/source.width, 720/source.height);
      const w = source.width * scale, h = source.height * scale;
      ctx.drawImage(source, i*1280 + (1280-w)/2, (720-h)/2, w, h);
    });
    $('#record span').textContent = '중지 ' + new Date(Date.now()-start).toISOString().slice(14,19);
  };
  try {
    const stream = canvas.captureStream(15);
    const recorder = new MediaRecorder(stream);
    recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    recorder.onstop = () => {
      stream.getTracks().forEach(track => track.stop());
      const link = document.createElement('a');
      link.href = URL.createObjectURL(new Blob(chunks, {type:recorder.mimeType}));
      link.download = 'dual-' + start + (recorder.mimeType.includes('mp4') ? '.mp4' : '.webm');
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    };
    recorder.start(1000);
    paint();
    recording = {recorder, timer:setInterval(paint, 1000/15)};
    $('#record').classList.add('on');
  } catch { notify('이 브라우저에서 녹화를 시작할 수 없습니다.'); }
};
window.addEventListener('beforeunload', e => { if (recording) { e.preventDefault(); e.returnValue = ''; } });
add('wrist','손목 카메라',2);
add('iphone','iPhone',0);
setInterval(() => $('#clock').textContent = clock(new Date()), 500);
statusLoop();
refresh().catch(() => notify('최근 캡처를 불러올 수 없습니다.'));
