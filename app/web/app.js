// kao web client: microphone -> websocket -> Moshi (voice) + AURA (face) -> this page.
// Protocol: see app/server.py. Voice is Opus both ways (WebCodecs; int16 PCM if this browser lacks it), 24 kHz mono;
// face frames are JPEG, frame k shows media time k/fps s.
//
// Lip sync: Moshi's voice is played D seconds after it arrives, and frame k is shown when the voice clock reaches k/fps s.
// D adapts (auto mode): for every face frame the page records the delay that frame needed (the D at which it would
// have arrived exactly on time). D is kept at the 95th percentile of the needs of the last 20 s plus a safety margin:
//   - a frame later than D by more than 150 ms grows D at once (a short pause is inserted into the voice); a frame
//     less late than that is shown one frame late instead;
//   - otherwise growing and shrinking are applied only during silence in Moshi's voice (pauses get a little longer or
//     shorter), so speech is never cut or stretched.
// URL options: ?server=https://host (default: this origin)  ?token=...  ?autostart=1  ?theme=light|dark
(() => {
  "use strict";
  const SR = 24000, FRAME = 1920, BUDGET = 80;
  let fps = 16;  // face frames per second, from the server's "ready" message (frame k shows media time k / fps)
  const D_START = 3.0;  // until the server says (ready.start_delay_s): 1 s chunks need max 2.316 s server side (results/live_duplex_l40sx3_s4_sample3.json) + network
  // D follows the 95th percentile of the delay frames needed over the last 20 s plus a margin (was: the maximum over
  // 10 s + 0.35 s, which let one slow frame hold the voice back for 10 s). Replayed on the one-H100 2-step run
  // (scripts/delay_policy_replay.py on results/chrome_s2_20261202_0119_H1.json): mean hold 1.28 s with 1.3 % of frames
  // shown one frame late, vs 1.48 s and 0 % for the old rule. A frame later than D by more than URGENT_S still grows D
  // at once (a real stall); anything else moves D only in pauses of Moshi's voice.
  // Shrinking may start once MIN_HIST_S of frames have arrived (was WINDOW_S): calls start at the server's 2.2 s and
  // a 20 s wait kept D there for most of a short call. Replayed on 12 one-H100 calls (scripts/delay_policy_replay2.py,
  // results/delay_policy_replay2.json): on the 9 calls without a network stall mean D 1.61 s (was 2.10), 0 late frames.
  const MIN_HIST_S = 5;
  const WINDOW_S = 20, NEED_PCT = 0.95, URGENT_S = 0.15, D_MIN = 0.5, D_MAX = 8, CHART_S = 20;
  // Auto mode never holds the voice back more than this: on a slow link the face skips late frames instead, so the
  // conversation stays live (the server also shrinks the video, app/server.py VIDEO_LEVELS).
  const D_MAX_AUTO = 3.5;
  const q = new URLSearchParams(location.search);
  // ?transport=lk: LiveKit (WebRTC). The server holds voice and face on one clock and publishes both as live tracks
  // (app/lk_bridge.py); the page just plays them. Default: the websocket path below.
  const transport = q.get("transport") === "lk" ? "lk" : "ws";
  let lkRoom = null, lk = null, lkTimer = null;
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  // ---------- state ----------
  let state = "idle";
  function setState(s, status) {
    state = s; document.body.dataset.state = s;
    if (status) $("status").textContent = status;
    $("callLabel").textContent = s === "connecting" ? "Connecting…" : "Start call";
  }
  function toast(msg, ms = 4000) {
    const t = $("toast"); t.textContent = msg; t.classList.add("show");
    clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("show"), ms);
  }

  // ---------- theme (follows the system until the toggle is used) ----------
  $("themeBtn").onclick = () => {
    const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem("kao-theme", t); } catch (e) { /* private mode */ }
  };
  // settings pop-over (keeps the page to one screen with no scrolling)
  const pop = $("settingsPop");
  function showPop(open) { pop.hidden = !open; $("setBtn").setAttribute("aria-expanded", String(open)); }
  $("setBtn").onclick = (e) => { e.stopPropagation(); showPop(pop.hidden); };
  document.addEventListener("click", (e) => { if (!pop.hidden && !pop.contains(e.target)) showPop(false); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
    let saved = null; try { saved = localStorage.getItem("kao-theme"); } catch (x) { /* */ }
    if (!saved && !q.get("theme")) document.documentElement.dataset.theme = e.matches ? "dark" : "light";
  });

  // ---------- audio worklets ----------
  // Player: starts when D seconds of agent audio have arrived, then plays at 1x. `played` = agent samples played =
  // the voice clock. `lag` = the delay it currently applies (grows with inserted silence and underruns, shrinks with
  // skipped silence); it moves toward the target `d` only in silent stretches, or at once when `urgent`.
  const WORKLETS = `
  class Capture extends AudioWorkletProcessor {
    process(inputs) { const c = inputs[0] && inputs[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; }
  }
  class Player extends AudioWorkletProcessor {
    constructor() {
      super();
      this.buf = new Float32Array(${SR} * 40); this.r = 0; this.w = 0; this.n = 0; this.written = 0;
      this.played = 0; this.under = 0; this.inserted = 0; this.skipped = 0;
      this.d = ${Math.round(D_START * SR)}; this.lag = this.d; this.urgent = false; this.started = false; this.k = 0; this.hold = false;
      this.port.onmessage = (e) => {
        const m = e.data;
        if (m.pcm) {
          const x = m.pcm, L = this.buf.length;
          for (let i = 0; i < x.length; i++) { this.buf[this.w] = x[i]; this.w = (this.w + 1) % L; }
          this.n = Math.min(this.n + x.length, L); this.written += x.length;
        }
        if (m.delay !== undefined) {
          this.d = m.delay; if (m.urgent) this.urgent = true;
          if (!this.started) this.lag = this.d;
        }
      };
    }
    silentAhead(len) {  // next len buffered samples all quiet (or nothing buffered)
      const L = this.buf.length, m = Math.min(len, this.n);
      for (let i = 0; i < m; i++) if (Math.abs(this.buf[(this.r + i) % L]) > 0.015) return false;
      return true;
    }
    process(_, outputs) {
      const out = outputs[0][0], L = this.buf.length, B = out.length;
      if (!this.started && this.written > 0 && this.written >= this.d) { this.started = true; this.lag = this.d; }
      this.hold = false;
      if (!this.started) { out.fill(0); }
      else {
        const diff = this.d - this.lag;
        if (diff > 0 && (this.urgent || this.silentAhead(B * 2))) {
          out.fill(0); const s = Math.min(B, diff); this.lag += s; this.inserted += s; this.hold = true;  // pause the voice clock
          if (this.lag >= this.d) this.urgent = false;
        } else {
          if (diff < 0 && this.n > B * 4 && this.silentAhead(B * 4)) {  // drop up to 4 quanta of silence
            const s = Math.min(-diff, B * 3);
            this.r = (this.r + s) % L; this.n -= s; this.played += s; this.lag -= s; this.skipped += s;
          }
          if (diff <= 0) this.urgent = false;
          for (let i = 0; i < B; i++) {
            if (this.n > 0) { out[i] = this.buf[this.r]; this.r = (this.r + 1) % L; this.n--; this.played++; }
            else { out[i] = 0; this.under++; this.lag++; }
          }
        }
      }
      if (++this.k % 4 === 0) this.port.postMessage({ played: this.played, t: currentTime, n: this.n, hold: this.hold,
        started: this.started, lag: this.lag, d: this.d, under: this.under, inserted: this.inserted, skipped: this.skipped });
      return true;
    }
  }
  registerProcessor("capture", Capture);
  registerProcessor("player", Player);`;

  let ctx, ws, mic, capNode, playNode, pingTimer, t0 = null;
  let muted = false, pending = [], pendingLen = 0;
  let codec = "pcm", enc = null, dec = null, micTs = 0, decTs = 0, videoLevel = null;  // Opus via WebCodecs
  // Face video: "jpeg" (one image per frame) or "h264" (WebCodecs VideoDecoder; each 0.5 s chunk is an IDR + P frames,
  // app/face_codec.py). vdecCodec = the codec string of the configured decoder; needKey = wait for the next IDR.
  let vcodec = "jpeg", vdec = null, vdecCodec = null, needKey = true, vdecErrors = 0, decodeMs = [], faceBad = 0;
  const bad = (entry) => { if (!entry.bad) { entry.bad = true; faceBad++; } };
  const vpending = new Map();  // frame index -> store entry waiting for its decoded picture
  let clock = null, firstAudio = null, callLog = null;
  let moshiMs = [], moshiLate = 0, faceTotal = 0, faceLate = 0, chunks = [], rtts = [], bytesIn = [];
  let faceDropped = 0; const ackAt = new Map();  // end-to-end flow control (server drops face chunks when behind)
  let needs = [], dHist = [], store = [], shown = -1, captionText = "";
  let auto = true, margin = 0.2, D = D_START, lastGrow = -1e9, why = "";

  function serverBase() { return (q.get("server") || location.origin).replace(/\/$/, ""); }
  function serverURL() {
    const tok = q.get("token");
    return `${serverBase().replace(/^http/, "ws")}/api/chat${tok ? `?token=${encodeURIComponent(tok)}` : ""}`;
  }
  let frozenT = 0;  // call time at hang-up, so the chart stays readable after the call
  function nowS() { return t0 === null ? frozenT : (performance.now() - t0) / 1000; }

  // Voice clock: seconds of agent audio heard so far (null before playback starts).
  function mediaNow() {
    if (!clock || !clock.started || !ctx) return null;
    let s = clock.played;
    if (!clock.hold) s += Math.min(clock.n, Math.max(0, (ctx.currentTime - clock.t) * SR));
    return s / SR - (ctx.outputLatency || ctx.baseLatency || 0);
  }
  function lagS() { return clock && clock.started ? clock.lag / SR : D; }

  // ---------- playback delay ----------
  function applyDelay(v, urgent, reason) {
    v = Math.max(D_MIN, Math.min(auto ? D_MAX_AUTO : D_MAX, v));
    const changed = Math.abs(v - D) > 0.001;
    D = v; if (reason) why = reason;
    if (playNode) playNode.port.postMessage({ delay: Math.round(D * SR), urgent: !!urgent });
    if (changed && callLog) callLog.delay_changes.push([+(nowS() * 1000).toFixed(1), +D.toFixed(3), urgent ? 1 : 0, why]);
    renderDelay();
  }
  function recentNeed() {  // NEED_PCT percentile of the delay frames needed in the last WINDOW_S seconds
    const t = nowS(), w = [];
    for (let i = needs.length - 1; i >= 0 && t - needs[i].t <= WINDOW_S; i--) w.push(needs[i].need);
    if (!w.length) return -Infinity;
    w.sort((a, b) => a - b);
    return w[Math.min(w.length - 1, Math.floor(NEED_PCT * w.length))];
  }
  function adapt(need, idx) {  // called for every face frame, and on a timer
    if (!auto) return;
    const r = recentNeed(); if (!isFinite(r)) return;
    const target = r + margin;
    if (need !== null && need > lagS() + URGENT_S) {  // a real stall: grow now (a short pause in the voice)
      lastGrow = nowS();
      const v = Math.max(target, D);
      const v2 = Math.max(v, need + margin);
      if (v2 > D + 0.001) applyDelay(v2, true, `Grew to ${v2.toFixed(2)} s at once: frame ${idx} needed ${need.toFixed(2)} s.`);
      else if (playNode) playNode.port.postMessage({ delay: Math.round(D * SR), urgent: true });  // apply a pending growth now
    } else if (target > D + 0.05) {
      lastGrow = nowS();
      applyDelay(target, false, `Growing to ${target.toFixed(2)} s in the next pause: 95 % of frames needed up to ${r.toFixed(2)} s in the last ${WINDOW_S} s, plus ${margin.toFixed(2)} s margin.`);
    } else if (target < D - 0.15 && nowS() - lastGrow > WINDOW_S && needs.length && nowS() - needs[0].t > MIN_HIST_S) {
      applyDelay(target, false, `Shrinking to ${target.toFixed(2)} s in pauses: 95 % of frames needed at most ${r.toFixed(2)} s in the last ${WINDOW_S} s, plus ${margin.toFixed(2)} s margin.`);
    }
  }

  function resetStats() {
    moshiMs = []; moshiLate = 0; faceTotal = 0; faceLate = 0; chunks = []; rtts = []; bytesIn = [];
    faceDropped = 0; ackAt.clear(); decodeMs = []; vdecErrors = 0; faceBad = 0;
    needs = []; dHist = []; lastGrow = -1e9; frozenT = 0;
    store.forEach((f) => f.bmp && f.bmp.close()); store = []; shown = -1; clock = null; firstAudio = null;
    captionText = ""; $("captions").textContent = ""; callLog = null;
    document.body.classList.remove("has-frame"); $("timecode").hidden = true;
    $("face").getContext("2d").clearRect(0, 0, 576, 576);
    if (auto) { D = D_START; why = "Starting value: the server needs about 2.3 s, plus room for the network."; }
    renderDelay();
  }

  async function start() {
    if (state === "connecting" || state === "live") return;
    resetStats();
    setState("connecting", "Connecting to the model server…");
    if (transport === "lk") return startLK();
    try {
      ctx = new AudioContext({ sampleRate: SR, latencyHint: "interactive" });
      await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLETS], { type: "text/javascript" })));
      playNode = new AudioWorkletNode(ctx, "player", { outputChannelCount: [1] });
      playNode.port.onmessage = (e) => { clock = e.data; };
      playNode.connect(ctx.destination);
      playNode.port.postMessage({ delay: Math.round(D * SR) });
      mic = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
      const src = ctx.createMediaStreamSource(mic);
      capNode = new AudioWorkletNode(ctx, "capture");
      const sink = ctx.createGain(); sink.gain.value = 0;
      src.connect(capNode); capNode.connect(sink).connect(ctx.destination);
      capNode.port.onmessage = (e) => onMic(e.data);
      if (ctx.state === "suspended") await ctx.resume();
    } catch (e) {
      cleanup(); setState("error", "Microphone unavailable");
      toast("Allow microphone access in your browser to talk to Moshi."); return;
    }
    const opusOK = await opusSupported(), h264OK = await h264Supported();
    ws = new WebSocket(serverURL());
    ws.binaryType = "arraybuffer";
    ws.onopen = () => ws.send(JSON.stringify({ type: "hello", audio: opusOK ? "opus" : "pcm", video: h264OK ? "h264" : "jpeg" }));
    ws.onmessage = onMessage;
    ws.onerror = () => { if (state === "connecting") { cleanup(); setState("error", "Server unreachable");
      toast("Could not reach the model server. Is ./start.sh still running?"); } };
    ws.onclose = () => { if (state === "live") finish("Connection closed"); };
    const tc = performance.now();
    clearInterval(start.timer);
    start.timer = setInterval(() => {  // a cold Modal GPU box takes minutes; say so
      if (state !== "connecting") { clearInterval(start.timer); return; }
      const s = Math.floor((performance.now() - tc) / 1000), c = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      if (s >= 3) { $("status").textContent = `Waking the GPUs… ${c}`;
        $("screenMsg").textContent = `Starting three GPUs, loading Moshi and compiling AURA (usually 3–5 minutes). ${c}`; }
      if (s >= 900) { cleanup(); setState("error", "Server not answering"); toast("No answer in 15 minutes. Check the terminal running ./start.sh."); }
    }, 1000);
  }

  // ---------- LiveKit transport ----------
  function loadScript(src) {
    return new Promise((ok, bad) => {
      if (window.LivekitClient) return ok();
      const e = document.createElement("script"); e.src = src; e.onload = ok; e.onerror = () => bad(new Error("could not load " + src));
      document.head.appendChild(e);
    });
  }
  async function startLK() {
    try {
      await loadScript("https://cdn.jsdelivr.net/npm/livekit-client@2.24.1/dist/livekit-client.umd.min.js");
      const LK = window.LivekitClient, tok = q.get("token");
      const lq = new URLSearchParams(); if (tok) lq.set("token", tok);
      for (const k of ["hold", "gate", "dtx"]) if (q.get(k) !== null) lq.set(k, q.get(k));  // test knobs, passed through
      const r = await fetch(`${serverBase()}/api/lk_session?${lq}`, { method: "POST" });
      if (r.status === 409) { cleanup(); setState("error", "Server busy"); toast("The server is in another call. Try again in a moment."); return; }
      if (!r.ok) throw new Error(`session request failed (${r.status})`);
      const sess = await r.json();
      lk = { stats: null, server: null, room: sess.room, hold: sess.hold_s };
      lkRoom = new LK.Room({ adaptiveStream: false, dynacast: false,
        audioCaptureDefaults: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      lkRoom.on(LK.RoomEvent.TrackSubscribed, (track) => {
        if (track.kind === "video") {
          track.attach($("faceVideo")); $("faceVideo").hidden = false; lk.video = track;
          document.body.classList.add("has-frame");
        } else {
          const a = track.attach(); a.hidden = true; document.body.appendChild(a); lk.audio = track; lk.audioEl = a;
        }
      });
      lkRoom.on(LK.RoomEvent.DataReceived, (payload, p, kind, topic) => {
        if (topic === "events") { try { onLKEvent(JSON.parse(new TextDecoder().decode(payload))); } catch (e) { /* */ } }
      });
      lkRoom.on(LK.RoomEvent.Disconnected, () => { if (state === "live") finish("Connection closed"); });
      await lkRoom.connect(sess.url, sess.token);
      await lkRoom.localParticipant.setMicrophoneEnabled(true);
      lkTimer = setInterval(lkPoll, 1000);
    } catch (e) {
      cleanup(); setState("error", "Could not join the call"); toast(String(e.message || e));
    }
  }
  function onLKEvent(m) {
    if (m.type === "ready") {
      goLive(m);
      D = +m.hold_s || D; why = `The server holds voice and face together by ${D.toFixed(2)} s; WebRTC absorbs the network.`;
      renderDelay();
    } else if (m.type === "text") addText(m.text);
    else if (m.type === "frames") {  // Moshi timings, batched
      for (const ms of m.ms) { moshiMs.push(ms); if (ms > BUDGET) moshiLate++; }
    } else if (m.type === "stats") {
      lk.server = m; faceTotal = m.face_sent + m.face_late; faceLate = m.face_late;
      if (m.chunk) chunks.push(m.chunk);
    } else if (m.type === "limit") toast(`Calls are limited to ${Math.round(m.max_call_s / 60)} minutes.`);
  }
  async function lkPoll() {  // the browser's own view: jitter buffer, concealment, video freezes, round trip
    if (!lk) return;
    const row = {};
    for (const k of ["audio", "video"]) {
      const t = lk[k]; if (!t || !t.getRTCStatsReport) continue;
      const rep = await t.getRTCStatsReport(); if (!rep) continue;
      rep.forEach((x) => {
        if (x.type === "inbound-rtp") {
          for (const f of ["jitterBufferDelay", "jitterBufferEmittedCount", "concealedSamples", "totalSamplesReceived",
            "packetsLost", "packetsReceived", "framesDecoded", "freezeCount", "totalFreezesDuration", "framesPerSecond", "bytesReceived"])
            if (x[f] !== undefined) row[`${k}_${f}`] = x[f];
        }
        if (x.type === "candidate-pair" && x.nominated && x.state === "succeeded" && x.currentRoundTripTime !== undefined)
          row.rtt_ms = 1000 * x.currentRoundTripTime;
      });
    }
    if (row.rtt_ms !== undefined) { rtts.push(row.rtt_ms); if (rtts.length > 20) rtts.shift(); }
    if (row.video_bytesReceived !== undefined) bytesIn.push([performance.now(), row.video_bytesReceived - ((lk.stats && lk.stats.video_bytesReceived) || 0)]);
    lk.first = lk.first || row; lk.stats = row;
  }
  function lkSummary() {
    if (!lk || !lk.stats) return null;
    const a = lk.first || {}, b = lk.stats, d = (k) => (b[k] || 0) - (a[k] || 0);
    return { room: lk.room, hold_s: lk.hold, server: lk.server,
      audio_jitter_buffer_ms: +(1000 * d("audio_jitterBufferDelay") / Math.max(1, d("audio_jitterBufferEmittedCount"))).toFixed(1),
      audio_concealed_s: +(d("audio_concealedSamples") / 48000).toFixed(3), audio_packets_lost: d("audio_packetsLost"),
      video_jitter_buffer_ms: +(1000 * d("video_jitterBufferDelay") / Math.max(1, d("video_jitterBufferEmittedCount"))).toFixed(1),
      video_frames_decoded: d("video_framesDecoded"), video_freezes: d("video_freezeCount"),
      video_freeze_s: +d("video_totalFreezesDuration").toFixed(3), rtt_ms_last: b.rtt_ms };
  }

  // Keep a Modal GPU box warm while this page is open and visible; it scales to zero 2 minutes after the tab goes away.
  function keepWarm() {
    if (document.hidden || state === "live") return;
    fetch(`${serverBase()}/api/health`, { mode: "no-cors", cache: "no-store" }).catch(() => {});
  }
  keepWarm(); setInterval(keepWarm, 60000);
  document.addEventListener("visibilitychange", keepWarm);

  function onMic(chunk) {
    if (!ws || ws.readyState !== 1 || state !== "live") return;
    if (codec === "opus" && enc && enc.state === "configured") {
      const data = muted ? new Float32Array(chunk.length) : chunk;
      const ad = new AudioData({ format: "f32", sampleRate: SR, numberOfFrames: data.length, numberOfChannels: 1, timestamp: micTs, data });
      micTs += Math.round(1e6 * data.length / SR);
      enc.encode(ad); ad.close();
      return;
    }
    pending.push(muted ? new Float32Array(chunk.length) : chunk); pendingLen += chunk.length;
    while (pendingLen >= FRAME) {
      const out = new Int16Array(FRAME); let k = 0;
      while (k < FRAME) {
        const c = pending[0], take = Math.min(c.length, FRAME - k);
        for (let i = 0; i < take; i++) out[k + i] = Math.max(-1, Math.min(1, c[i])) * 32767;
        k += take;
        if (take === c.length) pending.shift(); else pending[0] = c.subarray(take);
      }
      pendingLen -= FRAME;
      const msg = new Uint8Array(1 + out.byteLength); msg[0] = 1; msg.set(new Uint8Array(out.buffer), 1);
      ws.send(msg);
    }
  }

  async function opusSupported() {
    try {
      if (typeof AudioEncoder === "undefined" || typeof AudioDecoder === "undefined") return false;
      const a = await AudioEncoder.isConfigSupported({ codec: "opus", sampleRate: SR, numberOfChannels: 1, bitrate: 24000 });
      const b = await AudioDecoder.isConfigSupported({ codec: "opus", sampleRate: SR, numberOfChannels: 1 });
      return !!(a.supported && b.supported);
    } catch (e) { return false; }
  }
  async function h264Supported() {
    if (q.get("video") === "jpeg") return false;  // ?video=jpeg forces the old path (for A/B tests)
    try {
      if (typeof VideoDecoder === "undefined") return false;
      const r = await VideoDecoder.isConfigSupported({ codec: "avc1.42c015", optimizeForLatency: true });
      return !!r.supported;
    } catch (e) { return false; }
  }
  function setVideo(v) {
    vcodec = v === "h264" ? "h264" : "jpeg"; vdecCodec = null; needKey = true;
    if (callLog) callLog.video_codec = vcodec;
    if (vcodec !== "h264") return;
    vdec = new VideoDecoder({
      output: (frame) => {
        const idx = Math.round(frame.timestamp * fps / 1e6), entry = vpending.get(idx);
        vpending.delete(idx);
        if (!entry) { frame.close(); return; }
        createImageBitmap(frame).then((b) => { entry.bmp = b; decodeMs.push(performance.now() - entry.t); if (decodeMs.length > 4000) decodeMs.shift(); })
          .catch(() => { bad(entry); }).finally(() => frame.close());
      },
      error: (e) => { vdecErrors++; console.warn("h264 decoder", e); needKey = true; vdecCodec = null; },
    });
  }
  function codecFromSps(data) {  // "avc1.PPCCLL" from the SPS NAL (type 7) in an Annex B access unit
    for (let i = 0; i + 7 < data.length; i++) {
      if (data[i] === 0 && data[i + 1] === 0 && data[i + 2] === 1 && (data[i + 3] & 0x1f) === 7) {
        return "avc1." + [data[i + 4], data[i + 5], data[i + 6]].map((b) => b.toString(16).padStart(2, "0")).join("");
      }
    }
    return null;
  }
  function decodeH264(entry, key, data) {
    if (!vdec || vdec.state === "closed") { bad(entry); return; }
    if (key) {
      const c = codecFromSps(data);
      if (c && (c !== vdecCodec || vdec.state !== "configured")) {
        try { vdec.configure({ codec: c, optimizeForLatency: true }); vdecCodec = c; }
        catch (e) { vdecErrors++; bad(entry); return; }
      }
      needKey = false;
    }
    if (needKey || vdec.state !== "configured") { bad(entry); return; }  // a P frame without its IDR
    vpending.set(entry.idx, entry);
    try { vdec.decode(new EncodedVideoChunk({ type: key ? "key" : "delta", timestamp: Math.round(entry.idx * 1e6 / fps), data })); }
    catch (e) { vdecErrors++; bad(entry); vpending.delete(entry.idx); needKey = true; }
  }
  function playPCM(f) {
    if (firstAudio === null) firstAudio = performance.now();
    if (playNode) playNode.port.postMessage({ pcm: f }, [f.buffer]);
  }
  function setCodec(c) {
    codec = c; micTs = 0; decTs = 0;
    if (callLog) callLog.audio_codec = c;
    if (c !== "opus") return;
    enc = new AudioEncoder({
      output: (chunk) => {
        if (!ws || ws.readyState !== 1) return;
        const b = new Uint8Array(1 + chunk.byteLength); b[0] = 6; chunk.copyTo(b.subarray(1)); ws.send(b);
      },
      error: (e) => { console.warn("opus encoder", e); },
    });
    enc.configure({ codec: "opus", sampleRate: SR, numberOfChannels: 1, bitrate: 24000 });
    dec = new AudioDecoder({
      output: (ad) => {
        const n = ad.numberOfFrames, rate = ad.sampleRate, x = new Float32Array(n);
        try { ad.copyTo(x, { planeIndex: 0, format: "f32-planar" }); } catch (e) { ad.copyTo(x, { planeIndex: 0 }); }
        ad.close();
        if (rate === SR) { playPCM(x); return; }
        const m = Math.floor(n * SR / rate), y = new Float32Array(m), k = rate / SR;  // linear resample to 24 kHz
        for (let i = 0; i < m; i++) { const p = i * k, j = Math.floor(p), t = p - j; y[i] = x[j] * (1 - t) + (x[Math.min(j + 1, n - 1)] || 0) * t; }
        playPCM(y);
      },
      error: (e) => { console.warn("opus decoder", e); },
    });
    dec.configure({ codec: "opus", sampleRate: SR, numberOfChannels: 1 });
  }

  function goLive(info) {
    t0 = performance.now();
    callLog = { kind: "kao_app_call", started: new Date().toISOString(), page: location.origin,
      user_agent: navigator.userAgent, server: info, delay_mode: auto ? "auto" : "manual", start_delay_s: D,
      margin_s: margin, window_s: WINDOW_S, delay_changes: [], delay_changes_columns: ["t_ms", "delay_s", "urgent", "reason"],
      moshi_columns: ["t_ms", "frame_ms", "encode_ms", "lm_ms", "decode_ms", "speech"], moshi_frames: [],
      face_columns: ["frame", "arrival_ms", "voice_clock_s", "delay_needed_s", "applied_delay_s", "late", "bytes"], face_frames: [],
      chunks: [], rtt_ms: [] };
    const f = info.face || {}, m = info.moshi || {};
    fps = +(info.fps || f.fps || 16);
    const cs = f.chunk_s ? `${(+f.chunk_s).toFixed(2).replace(/0$/, "")} s chunks` : "";
    $("engrave").textContent = ["AURA-1.3B", f.resolution ? `${f.resolution.width}×${f.resolution.height}` : "", `${fps} fps`, cs].filter(Boolean).join(" · ");
    $("chunkText").textContent = f.chunk_s ? `${(+f.chunk_s).toFixed(2).replace(/0$/, "")} s` : "short";
    if (auto && info.start_delay_s && t0 !== null && !needs.length) {
      applyDelay(+info.start_delay_s, false, `Starting value from the server for ${cs || "this chunk size"}; it adapts once frames arrive.`);
    }
    const res = f.resolution ? `${f.resolution.width}×${f.resolution.height}` : "";
    const steps = f.steps && f.steps.length ? `${f.steps.length} steps` : "";
    const chunkLabel = cs;
    $("config").textContent = [`Moshi ${m.gpu ? `on ${m.gpu}${m.device ? ` (${m.device})` : ""}` : ""}`,
      `AURA-1.3B ${[steps, chunkLabel, res, `${fps} fps`].filter(Boolean).join(", ")}; DiT ${f.device || "?"}, VAE ${f.vae_device || "?"}, JPEG ${f.jpeg_device || "?"}`,
      info.machine || ""].filter(Boolean).join(" · ");
    setState("live", "Live");
    sendQuality();
    pingTimer = setInterval(ping, 1000);
  }

  function onFace(buf, h264) {
    const now = performance.now();
    const idx = new DataView(buf, 1, 4).getUint32(0, true), mt = idx / fps;
    const head = h264 ? 6 : 5;  // 0x08 + uint32 k + uint8 is_key + H.264 | 0x03 + uint32 k + JPEG
    if (ackAt.has(idx)) {  // end-to-end flow control: tell the server this chunk is fully here
      if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "ack", r: ackAt.get(idx) }));
      ackAt.delete(idx);
    }
    const mn = mediaNow(), lag = lagS();
    // the delay at which this frame would have been exactly on time
    const need = mn !== null ? lag - (mt - mn) : firstAudio === null ? null : (now - firstAudio) / 1000 - mt;
    const late = mn !== null && mn > mt;
    faceTotal++; if (late) faceLate++;
    bytesIn.push([now, buf.byteLength]);
    if (need !== null) { needs.push({ t: nowS(), need, late }); }
    if (callLog) callLog.face_frames.push([idx, +(now - t0).toFixed(1), mn === null ? null : +mn.toFixed(4),
      need === null ? null : +need.toFixed(4), +lag.toFixed(4), late ? 1 : 0, buf.byteLength - head]);
    const entry = { idx, bmp: null, t: now };
    store.push(entry);
    if (h264) decodeH264(entry, new Uint8Array(buf, 5, 1)[0] === 1, new Uint8Array(buf, head));
    else createImageBitmap(new Blob([new Uint8Array(buf, head)], { type: "image/jpeg" }))
      .then((b) => { entry.bmp = b; decodeMs.push(performance.now() - now); if (decodeMs.length > 4000) decodeMs.shift(); })
      .catch(() => bad(entry));
    if (need !== null) adapt(need, idx);
  }

  function addText(s) {
    captionText = (captionText + s).slice(-240);
    const span = document.createElement("span"); span.textContent = captionText.replace(/^\S*\s/, "");
    $("captions").replaceChildren(span);
  }

  function onMessage(e) {
    if (typeof e.data === "string") {
      const m = JSON.parse(e.data);
      if (m.type === "ready") goLive(m);
      else if (m.type === "codec") { setCodec(m.audio); setVideo(m.video); }
      else if (m.type === "video_level") {
        videoLevel = m;
        if (callLog) (callLog.video_levels = callLog.video_levels || []).push({ ...m, at_ms: +(performance.now() - t0).toFixed(1) });
      }
      else if (m.type === "busy") { cleanup(); setState("error", "Server busy"); toast("The server is in another call. Try again in a moment."); }
      else if (m.type === "frame") {
        moshiMs.push(m.ms); if (m.ms > BUDGET) moshiLate++;
        if (callLog) callLog.moshi_frames.push([+(performance.now() - t0).toFixed(1), m.ms, m.encode, m.lm, m.decode, m.speech ? 1 : 0]);
      } else if (m.type === "chunk") {
        chunks.push(m);
        ackAt.set(m.first_frame + m.frames - 1, m.r);  // ack once the chunk's last frame has arrived
        if (callLog) callLog.chunks.push({ ...m, arrival_ms: +(performance.now() - t0).toFixed(1) });
      } else if (m.type === "dropped") {
        faceDropped += m.frames;
        if (callLog) callLog.dropped = (callLog.dropped || []).concat([{ r: m.r, frames: m.frames, inflight: m.inflight, at_ms: +(performance.now() - t0).toFixed(1) }]);
      } else if (m.type === "limit") toast(`Calls are limited to ${Math.round(m.max_call_s / 60)} minutes.`);
      return;
    }
    const kind = new Uint8Array(e.data, 0, 1)[0];
    if (kind === 7) {
      if (dec && dec.state === "configured") {
        dec.decode(new EncodedAudioChunk({ type: "key", timestamp: decTs, data: new Uint8Array(e.data, 1) }));
        decTs += 20000;
      }
      bytesIn.push([performance.now(), e.data.byteLength]);
    } else if (kind === 1) {
      const pcm = new Int16Array(e.data.slice(1)), f = new Float32Array(pcm.length);
      for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
      bytesIn.push([performance.now(), e.data.byteLength]);
      playPCM(f);
    } else if (kind === 2) addText(new TextDecoder().decode(new Uint8Array(e.data, 1)));
    else if (kind === 3) onFace(e.data, false);
    else if (kind === 8) onFace(e.data, true);
    else if (kind === 5) {
      const r = performance.now() - new Float64Array(e.data.slice(1, 9))[0];
      rtts.push(r); if (rtts.length > 20) rtts.shift();
      if (callLog) callLog.rtt_ms.push(+r.toFixed(1));
    }
  }

  function ping() {
    if (!ws || ws.readyState !== 1) return;
    const m = new Uint8Array(9); m[0] = 5; m.set(new Uint8Array(new Float64Array([performance.now()]).buffer), 1);
    ws.send(m);
  }
  function sendQuality() {  // video level: "auto" (server adapts to the link) or a fixed level 0..3
    const v = $("quality").value;
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "video_level", value: v === "auto" ? "auto" : +v }));
  }

  function cleanup() {
    clearInterval(pingTimer); clearInterval(start.timer);
    if (ws && ws.readyState <= 1) { ws.onclose = null; ws.close(); }
    if (mic) mic.getTracks().forEach((t) => t.stop());
    if (ctx) ctx.close();
    for (const c of [enc, dec, vdec]) { try { if (c && c.state !== "closed") c.close(); } catch (e) { /* */ } }
    clearInterval(lkTimer);
    if (lkRoom) { try { lkRoom.disconnect(); } catch (e) { /* */ } }
    if (lk && lk.audioEl) lk.audioEl.remove();
    $("faceVideo").hidden = true; lkRoom = null;
    ws = ctx = mic = playNode = capNode = enc = dec = vdec = null; pending = []; pendingLen = 0; codec = "pcm"; videoLevel = null;
    vcodec = "jpeg"; vdecCodec = null; needKey = true; vpending.clear();
    muted = false; $("muteBtn").setAttribute("aria-pressed", "false"); $("muteBtn").querySelector(".label").textContent = "Mute";
  }

  function summary() {
    const r3 = (x) => +x.toFixed(3);
    const st = (v) => v.length ? { n: v.length, p50: r3(pct(v, 0.5)), p95: r3(pct(v, 0.95)), p99: r3(pct(v, 0.99)), max: r3(Math.max(...v)) } : null;
    return {
      moshi_frame_ms: st(moshiMs), moshi_late_frames: moshiLate, moshi_frames: moshiMs.length,
      face_frames: faceTotal, face_late_frames: faceLate, delay_needed_s: st(needs.map((x) => x.need)),
      final_delay_s: r3(D), delay_changes: callLog ? callLog.delay_changes.length : null,
      server_D_s: st(chunks.map((c) => c.D_s)), server_tokens_to_frames_s: st(chunks.map((c) => c.tokens_to_frames_s)),
      server_jpeg_ms: st(chunks.map((c) => c.jpeg_ms).filter((x) => x !== undefined)),
      audio_codec: codec, video_codec: vcodec, video_level: videoLevel ? videoLevel.level : 0,
      face_decode_ms: st(decodeMs), face_decode_errors: vdecErrors, face_frames_undecodable: faceBad,
      transport, livekit: transport === "lk" ? lkSummary() : undefined,
      face_kbit_s: chunks.length ? r3(chunks.reduce((a, c) => a + (c.jpeg_kb || 0), 0) * 8 * 1.024 / Math.max(1e-3, chunks.length * (chunks[0].chunk_s || 0.5))) : null,
      rtt_ms: st(rtts), audio_underrun_samples: clock ? clock.under : null,
      voice_silence_inserted_s: clock ? r3(clock.inserted / SR) : null, voice_silence_skipped_s: clock ? r3(clock.skipped / SR) : null,
    };
  }
  function snapshot() {
    if (!callLog) return null;
    return { ...callLog, ended: state === "live" ? null : callLog.ended, snapshot_during_call: state === "live",
      duration_s: t0 !== null ? +nowS().toFixed(1) : callLog.duration_s, summary: callLog.summary || summary(),
      note: "Face frame k shows media time k/fps s on the voice clock (agent audio samples played). delay_needed = the " +
        "playback delay at which the frame would have arrived exactly on time; late = it arrived after its time." };
  }

  function finish(reason) {
    const s = summary();
    if (callLog) Object.assign(callLog, { ended: new Date().toISOString(), duration_s: +nowS().toFixed(1), summary: s });
    const sec = Math.floor(nowS());
    $("sDur").textContent = `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
    $("sMoshi").textContent = s.moshi_frames ? `${s.moshi_late_frames} / ${s.moshi_frames}` : "–";
    $("sFace").textContent = s.face_frames ? `${s.face_late_frames} / ${s.face_frames}` : "–";
    $("sD").textContent = `${D.toFixed(2)} s`;
    $("saveLog").hidden = !callLog;
    frozenT = nowS(); cleanup(); t0 = null;
    setState("ended", reason || "Call ended");
  }

  function saveLog() {
    const log = snapshot(); if (!log) return;
    const name = `app_call_${log.started.slice(0, 16).replace(/[-:]/g, "").replace("T", "_")}.json`;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(log)], { type: "application/json" }));
    a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    toast(`Saved ${name} to your downloads`);
  }

  // ---------- controls ----------
  function toggleMute() {
    if (state !== "live") return;
    muted = !muted; $("muteBtn").setAttribute("aria-pressed", muted ? "true" : "false");
    if (lkRoom) lkRoom.localParticipant.setMicrophoneEnabled(!muted);
    $("muteBtn").querySelector(".label").textContent = muted ? "Unmute" : "Mute";
    toast(muted ? "Microphone muted. Moshi hears silence." : "Microphone on.", 1800);
  }
  $("startBtn").onclick = start;
  $("againBtn").onclick = start;
  $("endBtn").onclick = () => finish("Call ended");
  $("muteBtn").onclick = toggleMute;
  $("saveLive").onclick = saveLog;
  $("saveLog").onclick = saveLog;
  $("autoD").onchange = () => {
    auto = $("autoD").checked; $("manD").disabled = auto;
    if (auto) { why = "Automatic again: following how late frames arrive."; adapt(null, 0); }
    else applyDelay(+$("manD").value, false, "Set by hand in Settings.");
    if (callLog) callLog.delay_changes.push([+(nowS() * 1000).toFixed(1), +D.toFixed(3), 0, auto ? "mode auto" : "mode manual"]);
    renderDelay();
  };
  $("manD").oninput = () => { $("manVal").textContent = `${(+$("manD").value).toFixed(1)} s`;
    if (!auto) applyDelay(+$("manD").value, false, "Set by hand in Settings."); };
  $("margin").oninput = () => { margin = +$("margin").value; $("marVal").textContent = `${margin.toFixed(2)} s`; };
  $("quality").onchange = sendQuality;
  addEventListener("keydown", (e) => {
    if (e.target.closest && e.target.closest("input, select, textarea")) return;
    if (e.key === "Escape" && !pop.hidden) { showPop(false); return; }
    if (e.key === "m" || e.key === "M") toggleMute();
    else if (e.key === "Escape" && state === "live") finish("Call ended");
  });

  // ---------- presentation and instruments ----------
  function pct(a, p) { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; }
  function fit(c) { const r = devicePixelRatio || 1, w = Math.round(c.clientWidth * r), h = Math.round(c.clientHeight * r);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; } return [c.getContext("2d"), w, h, r]; }

  function drawFace() {
    const mn = mediaNow();
    if (mn !== null && store.length) {
      let k = -1;
      for (let i = 0; i < store.length; i++) { if (store[i].idx / fps > mn) break; if (store[i].bmp) k = i; }
      if (k >= 0 && store[k].idx !== shown) {
        const f = store[k];
        $("face").getContext("2d").drawImage(f.bmp, 0, 0, 576, 576);
        shown = f.idx;
        document.body.classList.add("has-frame"); $("timecode").hidden = false;
        $("fIdx").textContent = f.idx; $("fT").textContent = (f.idx / fps).toFixed(2);
        for (let i = 0; i < k; i++) if (store[i].bmp) store[i].bmp.close();
        store = store.slice(k);
      }
    }
  }

  function drawChart() {
    const [g, w, h, r] = fit($("chart"));
    g.clearRect(0, 0, w, h);
    const t = nowS(), ymax = Math.max(4, Math.ceil(Math.max(D, ...needs.slice(-400).map((x) => x.need)) + 0.5));
    const padL = 24 * r, padB = 8 * r, plotW = w - padL - 4 * r, plotH = h - padB - 10 * r;
    const x = (tt) => padL + plotW - ((t - tt) / CHART_S) * plotW, y = (v) => h - padB - (Math.max(0, Math.min(v, ymax)) / ymax) * plotH;
    g.font = `${10 * r}px -apple-system, Inter, sans-serif`; g.textBaseline = "middle"; g.fillStyle = css("--ink-3");
    const step = ymax > 6 ? 2 : 1;
    for (let v = 0; v <= ymax; v += step) {
      g.fillText(`${v}s`, 0, y(v));
      g.strokeStyle = css("--line"); g.lineWidth = r; g.beginPath(); g.moveTo(padL, y(v)); g.lineTo(w, y(v)); g.stroke();
    }
    // applied delay over time
    g.strokeStyle = css("--green"); g.lineWidth = 2 * r; g.beginPath();
    const pts = dHist.filter((p) => t - p[0] <= CHART_S);
    pts.forEach((p, i) => { const X = Math.max(padL, x(p[0])); if (i) g.lineTo(X, y(p[1])); else g.moveTo(X, y(p[1])); });
    if (pts.length) g.lineTo(w, y(pts[pts.length - 1][1]));
    g.stroke();
    const blue = css("--blue"), red = css("--danger");
    for (let i = needs.length - 1; i >= 0 && t - needs[i].t <= CHART_S; i--) {
      const n = needs[i];
      g.fillStyle = n.late ? red : blue; g.globalAlpha = n.late ? 1 : 0.55;
      g.beginPath(); g.arc(x(n.t), y(n.need), (n.late ? 2.6 : 1.7) * r, 0, Math.PI * 2); g.fill();
    }
    g.globalAlpha = 1;
  }

  function renderDelay() {
    const lag = lagS();
    $("dBig").textContent = lag.toFixed(2);
    const moving = Math.abs(D - lag) > 0.05;
    $("dTarget").hidden = !moving; if (moving) $("dTarget").textContent = `→ ${D.toFixed(2)}`;
    $("dWhy").textContent = why;
    $("modeChip").textContent = auto ? "auto" : "manual";
    $("modeChip").className = `chip ${auto ? "auto" : "manual"}`;
    if (!auto) { $("manD").value = D.toFixed(1); $("manVal").textContent = `${D.toFixed(1)} s`; }
    const G = 226, frac = (v) => Math.max(0, Math.min(1, v / 6));
    const gv = $("gValue"); gv.setAttribute("stroke-dasharray", `${(G * frac(lag)).toFixed(1)} 302`); gv.style.opacity = "1";
    const rn = recentNeed();
    gv.style.stroke = !isFinite(rn) ? css("--green") : rn > lag ? css("--danger") : rn > lag - 0.15 ? css("--amber") : css("--green");
    const gn = $("gNeed");
    if (isFinite(rn)) { gn.setAttribute("stroke-dasharray", `${(G * frac(rn)).toFixed(1)} 302`); gn.style.opacity = "1"; }
    else gn.style.opacity = "0";
  }

  function cls(id, good) { $(id).className = good === null ? "" : good ? "good" : "bad"; }
  function updateStats() {
    if (state === "live") { dHist.push([nowS(), lagS()]); if (dHist.length > 400) dHist.shift(); if (auto) adapt(null, 0); }
    renderDelay();
    if (!moshiMs.length && state !== "live") return;
    const p50 = pct(moshiMs, 0.5), p99 = pct(moshiMs, 0.99);
    $("mP50").textContent = isNaN(p50) ? "–" : `${p50.toFixed(1)} ms`;
    $("mP99").textContent = isNaN(p99) ? "–" : `${p99.toFixed(1)} ms`; cls("mP99", isNaN(p99) ? null : p99 <= BUDGET);
    $("mLate").textContent = moshiMs.length ? `${moshiLate} / ${moshiMs.length}` : "–"; cls("mLate", moshiMs.length ? moshiLate === 0 : null);
    const d = chunks.map((c) => c.D_s);
    $("fLat").textContent = d.length ? `${pct(d, 0.5).toFixed(2)} s` : "–";
    $("fLate").textContent = faceTotal ? `${faceLate} / ${faceTotal}` : "–"; cls("fLate", faceTotal ? faceLate === 0 : null);
    $("rtt").textContent = rtts.length ? `${pct(rtts, 0.5).toFixed(0)} ms` : "–";
    const nowMs = performance.now(); bytesIn = bytesIn.filter((b) => nowMs - b[0] < 3000);
    $("kbps").textContent = bytesIn.length ? `${(bytesIn.reduce((s, b) => s + b[1], 0) / 3 / 1024).toFixed(0)} KB/s`
      + (videoLevel ? ` · ${videoLevel.size}px` : "") : "–";
    if (t0 !== null) { const s = Math.floor(nowS()); $("clock").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }
  }

  function loop() { drawFace(); drawChart(); requestAnimationFrame(loop); }
  setInterval(updateStats, 250);
  requestAnimationFrame(loop);

  why = "Starting value: the server needs about 2.3 s, plus room for the network.";
  renderDelay();
  setState("idle", "Ready");
  window.kao = { summary: () => ({ ...summary(), state, auto, delay_s: D }) };  // read-only, for scripts/browser_smoke.py
  if (q.has("autostart")) start();
})();
