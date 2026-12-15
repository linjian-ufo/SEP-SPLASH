/* Windows additions to the upstream Splash web client. */
(() => {
  const select = $('#model-select'), unload = $('#unload');
  let models = [], current, updating = false, offline = false, invalid = false;
  let noticeTimer, requestVersion = 0;
  const local = ['localhost','127.0.0.1'].includes(location.hostname);
  const print = (id, value) => { if ($(id).textContent !== value) $(id).textContent = value; };
  const pct = (id, n, d) => $(id).style.width = (d ? Math.max(0, Math.min(100, 100 * n / d)) : 0) + '%';
  const metric = n => n >= 1024 ? +(n / 1024).toFixed(1) + 'K' : String(n);
  const status = (state, text) => {
    $('#engine-status').dataset.state = state;
    print('#engine-text', text);
  };
  function notice(message) {
    clearTimeout(noticeTimer);
    print('#notice', message);
    $('#notice').hidden = !message;
    if (message) noticeTimer = setTimeout(() => $('#notice').hidden = true, 7000);
  }
  async function query(url, params, timeout=6000) {
    const res = await fetch(url, {method: params ? 'POST' : 'GET', cache:'no-store',
      headers: {'Content-Type':'application/json', ...authorization()},
      body: params ? JSON.stringify(params) : undefined, signal: AbortSignal.timeout(timeout)});
    askForKeyIfUnauthorized(res);
    if (res.status === 401) {
      if (credentials.hidden === false && mobileLayout.matches && !invalid) setSidebarOpen(true);
      invalid = true;
      throw new Error('Enter a valid API key');
    }
    const json = await res.json();
    if (!res.ok) throw new Error(json.error?.message || res.statusText);
    invalid = false;
    return json;
  }
  function updateControls() {
    const busy = !current || offline || changingModel || current.queue.running ||
                 current.queue.waiting > 0 || Boolean(controller);
    select.disabled = busy || models.length < 2 || !local;
    unload.disabled = busy || !local || !['ready','released','failed'].includes(current?.state);
    print('#unload', current?.state === 'failed' ? 'Reload' :
        current?.state === 'released' ? 'Load model' : 'Unload model');
    updateComposer();
  }
  function show(s) {
    const {gpu: g, kv, last_request: last, splash, queue} = s;
    const budget = splash?.verify_budget;
    const hw = s.state === 'ready' ? splash?.machine : null;
    const runs = hw && Object.entries(hw).reduce((sum, [k,v]) => sum + (k.endsWith('_exec') ? Number(v) : 0), 0);
    const used = hw?.status === 'loaded';
    const route = !hw ? '—' : runs ? 'SM89 · SASS' : !used ? 'Standard CUDA' :
      hw.mode === 'packed' ? 'CUDA · Packed' : 'SM89 · Idle';
    print('#native-path',route);
    $('#native-path').title = hw ? (used ? 'Native module SHA-256 ' + hw.sha256 : hw.status) : '';
    const count = n => used ? n.toLocaleString() : '—';
    print('#native-runs',count(runs));
    print('#native-up',count((hw?.up_exec || 0) + (hw?.iq_exec || 0)));
    print('#native-down',count(hw?.down_exec));
    print('#native-dense',count(hw && hw.shared_exec + (hw.hc_exec || 0) + (hw.gate_exec || 0) + (hw.paired_exec || 0) + (hw.output_exec || 0) + (hw.route_exec || 0)));
    print('#native-prompt',count(hw?.aux_exec));
    print('#native-qsa',count((hw?.qsa_exec || 0) + (hw?.scan_exec || 0) + (hw?.select_exec || 0) + (hw?.attention_exec || 0) + (hw?.recurrent_exec || 0) + (hw?.tree_exec || 0)));
    const selected = models.find(m => m.key === s.key);
    if (models.length) select.value = s.key;
    else select.replaceChildren(new Option(s.model, s.key));
    const features = [metric(s.context_limit) + ' context'];
    if (s.has_vision ?? selected?.vision) features.push(VideoUI.enabled() ? 'Images / Video' : 'Vision');
    if (VideoUI.asr()) features.push('Local transcription');
    if (s.drafter?.kind === 'dflash2') features.push('DFlash2');
    if (s.drafter?.kind === 'hybrid') features.push('DFlash2 + suffix matching');
    print('#capabilities', features.join('  ·  '));
    const transitions = {released:'Unloaded · Send to reload',loading:'Loading',releasing:'Unloading',failed:'Load failed'};
    if (s.state === 'ready') {
      const word = queue.waiting ? 'Queued ' + queue.waiting : queue.running ? 'Generating' : 'Ready';
      status(queue.running ? 'working' : 'ready', word);
    } else status(s.state === 'failed' || s.state === 'released' ? s.state : 'working', transitions[s.state] || s.state);
    if(s.error && s.error !== current?.error) notice(s.error);
    print('#gpu-name', g?.name?.replace(/^NVIDIA GeForce /,'') || 'Local inference');
    print('#vram', g ? (g.vram_used_bytes / 2**30).toFixed(1) + ' / ' + (g.vram_total_bytes / 2**30).toFixed(1) + ' GiB' : '—');
    pct('#vram-bar',g?.vram_used_bytes,g?.vram_total_bytes);
    print('#context-use', metric(kv?.used_tokens || 0) + ' / ' + metric(s.context_limit));
    pct('#context-bar',kv?.used_tokens || 0,s.context_limit);
    print('#last-wait',last?.ttft_s ? last.ttft_s < 1 ? Math.round(last.ttft_s*1000)+' ms' : last.ttft_s.toFixed(2)+' s' : '—');
    print('#last-speed', last?.decode_tok_s ? last.decode_tok_s.toFixed(1) + ' tok/s' : '—');
    print('#accepted',last?.spec_tokens_per_round ? last.spec_tokens_per_round.toFixed(2) + ' token' : '—');
    print('#cycles', budget?.enabled ? (budget.cycles || 0).toLocaleString() + ' steps' : '—');
    print('#refits',budget?.enabled ? (budget.refits || 0).toLocaleString() : '—');
    const line=budget?.step_cost_ms, dist=$('#row-dist');
    print('#step-cost',line && Number.isFinite(line[1]) ? line[1].toFixed(3)+' ms' : '—');
    print('#priority-count',(queue.promotions || 0).toLocaleString());
    $('#priority-row').hidden=!queue.promotions;
    dist.hidden=!budget?.enabled || !budget.cycles;
    if(!dist.hidden){
      const h=budget.histogram, sizes=[2,4,6,8];
      const avg=h.reduce((total,n,index)=>total+n*index,0)/budget.cycles;
      print('#avg-rows',avg.toFixed(2)+' rows/step');
      const hint=sizes.map((rows,index)=>{
        dist.children[index].style.width=(100*h[rows]/budget.cycles)+'%';
        return rows+' rows × '+h[rows].toLocaleString()+' steps';
      }).join('，');
      dist.title=hint;
      dist.setAttribute('aria-label',hint);
    }else print('#avg-rows','—');
    print('#compact',splash?.compact_passes ? 'Q4 · ' + splash.compact_passes.toLocaleString() + ' steps' : splash?.compact_rows ? 'Q4 ready' : '—');
    print('#ple',splash ? (splash.ple_mapped ? 'GPU direct' : 'Host staging') : '—');
    print('#idle-info', s.idle_release_s ? s.idle_release_s % 60 ? s.idle_release_s + ' s' : s.idle_release_s / 60 + ' min' : 'Off');
    current = s;
    updateControls();
  }
  async function refresh() {
    if (updating || changingModel) return;
    updating = true;
    const v = requestVersion;
    try {
      if (local && !models.length) {
        models = (await query('admin/models')).models;
        select.replaceChildren(...models.map(m => new Option(m.key + '  ·  ' + m.label,m.key)));
      }
      const s = await query('v1/stats');
      if (v !== requestVersion) return;
      offline = false;
      if (s.model !== activeModel) await loadModel();
      if (v === requestVersion) show(s);
    } catch(e) {
      if (v !== requestVersion) return;
      status('failed',invalid?'Sign in':'Disconnected');
      offline = true;
      updateControls();
    } finally { updating = false; }
  }
  async function manage(action, key) {
    if (controller || changingModel || !local || !current) return;
    const previous = current.key;
    requestVersion++;
    changingModel = true;
    updateControls();
    notice('');
    status('working',action === 'release' ? 'Unloading' : 'Loading model ' + key);
    try {
      if (action === 'release') await query('v1/memory/release',{},90000);
      else {
        await query('admin/load',{model:key},600000);
        await loadModel();
        if (key !== previous) newChat();
      }
    } catch(e) { notice(e.message || 'Request failed'); }
    finally {
      changingModel = false;
      await refresh();
      updateControls();
    }
  }
  select.addEventListener('change',() => manage('load',select.value));
  unload.addEventListener('click',() => manage(current?.state === 'ready' ? 'release' : 'load',current.key));
  apiKey.addEventListener('change',refresh);
  document.addEventListener('visibilitychange', () => {if (!document.hidden) refresh()});
  window.refreshStatus = refresh;
  setInterval(() => {if (!document.hidden) refresh()}, 1700);
  refresh();
})();

