// ── EsaSim block ──────────────────────────────────────────────────────
// KATE Desktop Console (ws-kate-desktop-console) · version 2 · view, JavaScript: function render(ctx)
// Shows desktop checks, live setup stages and portrait test results. Start one action per click on the selected worker.
// Workspace: Scott ONanski's workspace · Author: Scott ONanski
// Saved: 2026-12-26
//
// Inputs   ctx.input("id") gives { files, stream }; ctx.rows("id"), ctx.json("id"), ctx.text("id")
//   live        Stream                    Status · optional
//   report      Files (json)              Final report · optional
// Settings ctx.params.key
//   page        select    Page = "Desktop" of Desktop | Setup
//   target      text      Worker block ID = ""
// EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
// ── end of EsaSim block header ────────────────────────────────────────

function render(ctx) {
  const root = ctx.el;
  const desktop = ctx.params.page === 'Desktop';
  const actions = desktop ? ['Check desktop'] : ['Check', 'Install', 'Verify', 'Launch'];
  const copy = {
    'Check desktop': 'Check the worker for a display, audio, camera access and NVIDIA device files. No capture.',
    Check: 'Find missing tools and check the desktop session. No camera or microphone capture.',
    Install: 'Install KATE, Hugging Face Qwen 3.5 and Google GNM on the selected worker. Allow 40 GiB free and internet access.',
    Verify: 'Test CUDA, the local model and both vision checks with the bundled portrait. No camera or microphone capture.',
    Launch: 'Opens KATE on the worker’s desktop and starts its microphone and camera. Use only your own desktop with permission from anyone in view.'
  };
  root.innerHTML = `
  <style>
  .ka{box-sizing:border-box;height:100%;overflow:auto;background:#0e1118;color:#f2f5fb;font:14px/1.5 system-ui,sans-serif;container-type:inline-size;color-scheme:dark}
  .ka *{box-sizing:border-box}
  .ka main{max-width:970px;margin:auto;padding:clamp(14px,4cqw,40px)}
  .ka header,.ka .line,.ka .row{display:flex;align-items:center;gap:12px}
  .ka .line,.ka .row{justify-content:space-between;flex-wrap:wrap}
  .ka .pic{display:block;width:clamp(65px,12cqw,104px);aspect-ratio:1;object-fit:cover;object-position:center 36%;border-radius:22%;background:#252c3e}
  .ka .pic[hidden],.ka [hidden]{display:none}
  .ka .eyebrow{font:600 11px/1.5 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.13em;color:#aabcfb}
  .ka h1{font:600 clamp(21px,4.5cqw,35px)/1.18 system-ui;margin:5px 0;letter-spacing:-.035em}
  .ka h2{font:600 16px/1.3 system-ui;margin:0}
  .ka p{margin:5px 0;color:#b7c0d2;overflow-wrap:anywhere}
  .ka .actions:not([hidden]){display:flex;gap:6px;flex-wrap:wrap;margin:22px 0 10px}
  .ka button{font:600 14px system-ui;min-height:40px;padding:8px 15px;border:1px solid #354056;color:#e7eaf6;background:#1b2130;border-radius:10px;cursor:pointer}
  .ka .actions button{flex:1}
  .ka button[aria-pressed=true]{background:#2a3658;border-color:#94abff;color:white}
  .ka button:focus-visible{outline:2px solid #c4d1ff;outline-offset:2px}
  .ka button:not(:disabled):hover{filter:brightness(1.22)}
  .ka button:disabled{opacity:.54;cursor:default}
  .ka .go{background:#adc1ff;color:#10182b;border:none}
  .ka .launch{background:#ffcb90;color:#271808}
  .ka .explain{flex:1 1 235px;min-width:0}
  .ka .report{margin-top:20px;padding:clamp(14px,3cqw,24px);border:1px solid #2a3243;background:#171c27;border-radius:15px}
  .ka .badge,.ka .value{font-size:13px;font-weight:550;color:#b9c6df}
  .ka .ok{color:#76e5be}.ka .warn{color:#ffca8f}
  .ka .row{padding:12px 0;gap:5px;border-top:1px solid #303849}
  .ka .value{max-width:100%;overflow-wrap:anywhere;text-align:right}
  .ka .rows{margin-top:15px}
  .ka progress{height:6px;width:100%;accent-color:#9ab3ff;margin-top:15px}
  .ka .footer{font-size:12px;color:#9aa8bc;margin-top:14px}
  .ka .note{margin:10px 0 0}
  </style>
  <section class="ka"><main>
    <header><img hidden class="pic" alt="KATE"><div><div class="eyebrow">K.A.T.E. &nbsp; / &nbsp; ${desktop ? '01' : '02'}</div>
    <h1>${desktop ? 'Desktop check' : 'Setup and launch'}</h1>
    <p>${desktop ? 'Check the computer that will run KATE.' : 'Qwen 3.5 4B · NVIDIA worker · Ubuntu desktop'}</p></div></header>
    <div class="actions" ${desktop ? 'hidden' : ''}></div>
    <div class="line" style="margin-top:16px"><p class="explain"></p><button class="go" type="button"></button></div>
    <p class="warn error" role="alert"></p>
    <section class="report" aria-live="polite">
      <div class="line"><h2>Results</h2><span class="badge"></span></div>
      <progress hidden max="100"></progress>
      <p class="note"></p><div class="rows"></div>
    </section>
    <p class="footer">${desktop ? 'These are visibility checks only. Continue in flow 02 for installation and a full check.' : 'Only status and check results appear here. The avatar, camera preview and conversation stay on the worker. Close KATE on that desktop to finish.'}</p>
  </main></section>`;
  const el = selector => root.querySelector(selector);
  const go = el('.go'), error = el('.error'), bar = el('progress'), rows = el('.rows');
  const pic = el('.pic');
  if (ctx.assets && ctx.assets.find) Promise.resolve().then(async () => {
    const img = await ctx.assets.find('covers/kate.webp');
    if (!img) return;
    pic.onload = () => { pic.hidden = false; };
    pic.src = await ctx.assets.url(img);
  }).catch(() => {});
  let selected = actions[0], busy = false, lastId, report, sequence = 0;
  const choices = desktop ? [] : actions.map(a => {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = a;
    b.onclick = () => { selected = a; error.textContent = ''; paint(); };
    el('.actions').append(b);
    return b;
  });
  function row(name, value, tone) {
    const line = document.createElement('div'), label = document.createElement('span'), result = document.createElement('span');
    line.className = 'row'; label.textContent = name;
    result.className = 'value ' + (tone || '');
    result.textContent = String(value);
    line.append(label, result); rows.append(line);
  }
  function visible(name, value) {
    if (value == null) return row(name,'Not checked');
    row(name, value ? 'Detected' : 'Not detected', value ? 'ok' : 'warn');
  }
  function paint() {
    const r = ctx.run || {};
    const failed = ['failed','canceled','cancelled','error','stopped'].includes(r.status);
    const active = !!r.active;
    const done = r.status === 'succeeded';
    const d = report || {};
    const shown = active && actions.includes(d.action) ? d.action : selected;
    choices.forEach((b,i) => { b.setAttribute('aria-pressed', String(shown === actions[i])); b.disabled = active || busy; });
    el('.explain').textContent = copy[shown];
    go.disabled = busy || active || !!ctx.sample || typeof ctx.run !== 'function';
    go.textContent = busy ? 'Starting…' : active ? (desktop || !d.action ? 'In progress' : shown + ' in progress') : selected === 'Launch' ? 'Start mic & camera' : desktop ? 'Check desktop' : 'Run ' + selected.toLowerCase();
    go.className = selected === 'Launch' ? 'go launch' : 'go';
    const badge = el('.badge');
    badge.textContent = r.id ? 'Run #' + r.id + ' · ' + (r.status || 'loading') : 'No run selected';
    badge.className = 'badge ' + (failed ? 'warn' : done ? 'ok' : '');
    bar.hidden = !active;
    if (typeof d.progress === 'number') bar.value = d.progress; else bar.removeAttribute('value');
    rows.replaceChildren();
    el('h2').textContent = desktop ? 'Device visibility' : d.action ? d.action + ' results' : 'Worker results';
    const note = el('.note');
    note.className = 'note';
    if (failed) {
      note.textContent = d.issue || 'This run did not complete. Open Runs → Logs for details.';
      note.className += ' warn';
    } else if (active) note.textContent = d.stage || 'Waiting for the worker…';
    else if (!report) note.textContent = r.id ? 'No report available for this run. Run a new check to refresh.' : 'Select your worker under Compute, then run a check.';
    else note.textContent = d.stage || 'Report received';
    if (desktop) {
      visible('Linux',d.linux); visible('AVX2',d.avx2);
      visible('Display',report ? d.wayland_socket || d.x11_display_set : null);
      visible('Audio session',report ? d.pipewire_socket || d.pulse_socket : null);
      visible('Audio input device',d.alsa_capture_device);
      visible('Audio output device',d.alsa_playback_device);
      visible('Camera device',d.camera_device);
      visible('NVIDIA device',report ? d.nvidia_control && d.nvidia_device : null);
      if (d.ram) row('System memory',d.ram + ' GiB');
      if (d.disk != null) row('Free storage',d.disk + ' GiB');
      if (d.tools) row('Setup tools',d.tools.length ? 'Missing ' + d.tools.join(', ') : 'Detected',d.tools.length ? 'warn':'ok');
      if (report && !failed && !active && !(d.wayland_socket || d.x11_display_set)) {
        note.textContent = 'No desktop display detected. For Launch, run the worker from a terminal in your desktop session.';
        note.className += ' warn';
      }
    } else {
      if (Array.isArray(d.missing)) {
        row('Prerequisites',d.missing.length ? 'Needs attention' : 'Detected', d.missing.length ? 'warn':'ok');
        d.missing.forEach(m=>row('Missing',m,'warn'));
      }
      if (d.installed != null) row('KATE installation', d.installed ? 'Present' : 'Run Install',d.installed ? 'ok':'warn');
      if (d.vision_python != null) visible('GNM environment',d.vision_python);
      if (d.model) row('Qwen 3.5 · 4B','Hugging Face · GPU','ok');
      if (d.runtime) row('CUDA and local assets','Passed','ok');
      if (d.gnm) row('GNM face detection','Passed','ok');
      if (d.text) row('Qwen text generation','Passed','ok');
      if (d.qwen) row('Qwen image request','Passed','ok');
      if (d.revision) row('KATE revision',d.revision.slice(0,7));
      if (!rows.children.length && !active && !failed) row('Desktop app','Runs on your worker');
    }
  }
  function refresh() {
    const r = ctx.run || {};
    const token = ++sequence;
    if (lastId !== r.id) { lastId = r.id; report = null; busy = false; error.textContent = ''; selected = actions[0]; }
    const incoming = !ctx.sample && ctx.input('live') || {};
    const stream = incoming.stream || [];
    for (let i=stream.length-1;i>=0;i--) {
      if (stream[i].data && stream[i].data.kind === 'kate-1') { report = stream[i].data; break; }
    }
    paint();
    const files = !ctx.sample && (ctx.input('report') || {}).files;
    if (files && files.length && !r.active) {
      Promise.resolve(ctx.files.json(files[files.length-1])).then(obj => {
        if (token === sequence && obj && obj.kind === 'kate-1') { report=obj; paint(); }
      }).catch(()=>{ if (token === sequence && !report) error.textContent='Report unavailable. Check that the worker is online.'; });
    }
  }
  go.onclick = async function() {
    if (go.disabled) return;
    error.textContent = '';
    const source = (ctx.sources || []).find(s=>s.side === 'backend' && s.node);
    const target = source ? source.node : ctx.params.target;
    if (!target) { error.textContent='Connect the KATE worker to this view.'; return; }
    const params = {};
    if (!desktop) params[target] = {mode:selected};
    busy = true; paint();
    try { await ctx.run({params}); }
    catch(e){ error.textContent = e.message || 'Could not start. Check Compute and run permissions.'; }
    finally { busy = false; selected=actions[0]; paint(); }
  };
  ctx.on('run',refresh); ctx.on('update',refresh); refresh();
}