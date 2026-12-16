// Page-scoped live commentary. A player only consumes media from this
// authenticated origin. Never persist stream addresses, transcripts or tokens.
(() => {
  'use strict';
  const open = document.getElementById('open-live');
  const title = {capture:'Share a tab', pull:'Stream URL', obs:'OBS', push:'HTTP push'};
  const phase = {waiting:'Waiting for input', listening:'Waiting for OBS', connecting:'Connecting', live:'Live',
    reconnecting:'Reconnecting', complete:'Playback complete', error:'Connection failed', ended:'Ended'};
  const time = ms => {
    const n = Math.floor(ms/1000);
    return [Math.floor(n/3600),Math.floor(n/60)%60,n%60].slice(n>=3600 ? 0 : 1)
      .map(v=>String(v).padStart(2,'0')).join(':');
  };
  const span = r => time(r.start_ms)+' – '+time(r.end_ms);
  const clean = id => typeof id==='string' && /^[a-f0-9]{32}$/.test(id);
  const root = 'v1/live';
  const supported = () => Boolean(navigator.mediaDevices?.getDisplayMedia && window.MediaRecorder &&
    MediaRecorder.isTypeSupported('video/webm;codecs=vp8'));
  async function request(url, opts={}) {
    const r=await fetch(url,{cache:'no-store',...opts,headers:{...authorization(),...opts.headers}});
    if (!r.ok) {
      askForKeyIfUnauthorized(r);
      let msg;
      try {msg=(await r.json()).error?.message;} catch {}
      const e = new Error(msg || 'Live commentary is unavailable');
      e.status=r.status;
      throw e;
    }
    return r;
  }
  async function json(url,opts){return (await request(url,opts)).json();}
  const end = id => clean(id) ? json(root+'/'+id,{method:'DELETE',keepalive:true}) : Promise.resolve();
  // Incremental UTF-8 decoder. State messages contain newly completed
  // windows and the latest partial answer. Reconnect by sequence, not token.
  async function states(res,accept) {
    const reader=res.body.getReader(), decoder=new TextDecoder();
    let buf='';
    try {
      while(true) {
        const {done,value}=await reader.read();
        if (done) break;
        buf+=decoder.decode(value,{stream:true});
        const events=buf.split(/\r?\n\r?\n/);
        buf=events.pop();
        if (buf.length>2*1024*1024) throw new Error('Stream status message too large');
        for (const event of events) {
          const data=event.split(/\r?\n/).filter(s=>s.startsWith('data:')).map(x=>x.slice(5)).join('\n');
          if (data && accept(JSON.parse(data))===false) return;
        }
      }
    } finally {await reader.cancel().catch(()=>{});reader.releaseLock();}
  }
  function once(node, name, signal) {
    return new Promise((resolve,reject)=>{
      const finish=event=>{
        for(const type of [name,'error','abort'])node.removeEventListener(type,finish);
        signal.removeEventListener('abort',finish);
        clearTimeout(timer);
        if(event?.type===name)resolve();
        else reject(new Error('Preview interrupted'));
      };
      const timer=setTimeout(finish,5000);
      for(const type of [name,'error','abort'])node.addEventListener(type,finish);
      signal.addEventListener('abort',finish);
      if(signal.aborted)finish();
    });
  }
  // Consume keyframe-aligned fMP4 fragments. Bound the SourceBuffer in
  // wall time, rebuild it after discontinuities or if the tab fell behind.
  class Preview {
    constructor(player,path,note) {
      this.player=player;this.path=path;this.note=note;
      this.epoch=0;this.next=0;this.closed=false;this.failures=0;
    }
    reset(){
      this.job?.abort();this.job=null;
      this.source=null;this.buffer=null;this.next=0;this.epoch=0;
      this.player.pause();this.player.removeAttribute('src');this.player.load();
      if(this.blob)URL.revokeObjectURL(this.blob);
      this.blob=null;
    }
    close(){this.closed=true;this.reset();}
    edge(){
      const el=this.player,b=el.buffered;
      if (b.length) {
        const i=b.length-1;
        el.currentTime=Math.max(b.start(i),b.end(i)-.65);
        el.play().catch(()=>{});
      }
    }
    async append(data,signal) {
      const sb=this.buffer;
      sb.appendBuffer(data);
      await once(sb,'updateend',signal);
    }
    async init(state){
      this.reset();
      this.job=new AbortController();
      const {signal}=this.job;
      const p=state.preview;
      this.epoch=state.generation;this.next=Math.max(p.first,p.last-1);
      const source=this.source=new MediaSource();
      const ready=once(source,'sourceopen',signal);
      this.blob=URL.createObjectURL(source);
      this.player.src=this.blob;
      await ready;
      if (signal.aborted)throw new Error('Connection closed');
      this.buffer=source.addSourceBuffer('video/mp4; codecs="'+p.codecs+'"');
      await this.append(await (await request(this.path+'init',{signal})).arrayBuffer(),signal);
      this.fresh=true;
    }
    async update(state) {
      this.target=state;
      if(this.closed || this.pumping || !state.preview.last)return;
      if(!window.MediaSource || !MediaSource.isTypeSupported('video/mp4; codecs="'+state.preview.codecs+'"')){
        this.note.textContent='Preview is unavailable in this browser. Text commentary will continue.';
        return;
      }
      this.pumping=true;
      try {
        while(!this.closed){
          const s=this.target, p=s.preview;
          if(!p.last)break;
          if(this.epoch!==s.generation || this.next<p.first || !this.buffer ||
              this.player.error || this.source.readyState!=='open')await this.init(s);
          if(this.closed || this.next>p.last)break;
          const {signal}=this.job;
          const r=await request(this.path+this.next,{signal});
          await this.append(await r.arrayBuffer(),signal);
          this.next++;
          this.failures=0;this.note.textContent='';
          const el=this.player,b=this.buffer.buffered;
          if(!b.length)continue;
          const finish=b.end(b.length-1);
          if(this.fresh || (!el.paused && (finish-el.currentTime>2.5 || el.currentTime<b.start(0)))) {
            this.fresh=false;this.edge();
          }
          if(finish-b.start(0)>24) {
            if(el.currentTime<finish-16)el.currentTime=finish-1;
            this.buffer.remove(0,finish-12);
            await once(this.buffer,'updateend',signal);
          }
        }
      } catch {
        if(!this.closed){
          this.failures++;
          this.note.textContent=this.failures<3?'Resynchronizing preview…':'Preview unavailable. Commentary will continue.';
          this.reset();
        }
      } finally {this.pumping=false;}
    }
  }
  function capture(m,stream,path,signal,fail) {
    const mime=stream.getAudioTracks().length ? 'video/webm;codecs=vp8,opus' : 'video/webm;codecs=vp8';
    const rec=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:2400000,audioBitsPerSecond:96000});
    let queue=Promise.resolve(),seq=0,pending=0,failed=false;
    const reject=msg=>{if(!failed && !signal.aborted){failed=true;fail(msg);}};
    for(const track of stream.getVideoTracks())track.addEventListener('ended',()=>reject('Sharing stopped'),{once:true});
    rec.addEventListener('error',()=>reject('Capture stopped. Share the tab again.'));
    rec.addEventListener('dataavailable',({data})=>{
      if (failed || signal.aborted || !data.size)return;
      pending+=data.size;
      if (pending>8*1024*1024 || data.size>4*1024*1024){reject('Capture cannot keep up. Lower the stream quality and try again.');return;}
      const n=seq++;
      queue=queue.then(async()=>{
        if(failed || signal.aborted)return;
        const reply=await json(path+'/chunks/'+n,{method:'POST',headers:{'Content-Type':'video/webm'},body:data,signal});
        if(reply.next!==n+1)throw new Error('Capture session expired');
      }).catch(e=>reject(e.message)).finally(()=>{pending-=data.size;});
    });
    signal.addEventListener('abort',()=>{if(rec.state!=='inactive')rec.stop();},{once:true});
    rec.start(250);
    m.srcObject=stream;
    m.play().catch(()=>{});
  }
  function makeDialog() {
    const dialog=document.createElement('dialog');
    dialog.className='live-dialog stream-dialog';
    dialog.setAttribute('aria-labelledby','stream-title');
    dialog.innerHTML=`
      <header>
        <div class="stream-title"><strong id="stream-title">Live stream commentary</strong><span id="stream-phase" hidden></span></div>
        <button type="button" id="stream-exit">Close</button>
      </header>
      <div id="stream-setup">
        <div class="source-row" role="group" aria-label="Stream source">
          <button type="button" data-mode="capture">Share a tab</button>
          <button type="button" data-mode="pull">Stream URL</button>
          <button type="button" data-mode="obs">OBS</button>
          <button type="button" data-mode="push">HTTP push</button>
        </div>
        <div class="stream-description">
          <div data-page="capture">Play the stream in another tab, then select that tab in the browser picker. Share tab audio for transcription.</div>
          <div data-page="pull" hidden>
            <label for="stream-url">Stream URL</label>
            <input type="url" inputmode="url" id="stream-url" placeholder="https://…/live.m3u8" spellcheck="false" autocomplete="off" maxlength="8192">
            Use a public HLS, HTTP-FLV or MPEG-TS URL. For a web player, choose Share a tab.
          </div>
          <div data-page="obs" hidden>Click Wait for OBS, then choose Custom under Settings → Stream in OBS.
            <div class="stream-obs"><span>Server</span><code>rtmp://127.0.0.1:1935/live</code>
              <span>Stream key</span><code>splash</code></div>Local OBS only. You can leave the virtual camera off.
          </div>
          <div data-page="push" hidden>Create an authenticated endpoint for MPEG-TS, FLV or WebM. Use live_bridge.py for RTMP or RTSP playback URLs.</div>
        </div>
        <div class="stream-settings">
          <label>Interval<select id="stream-interval"><option value="1">1 s</option><option value="2" selected>2 s</option><option value="4">4 s</option></select></label>
          <label>Quality<select id="stream-quality"><option value="realtime">Low latency</option><option value="balanced">Balanced</option><option value="detail">Detail</option></select></label>
          <label>Speech language<select id="stream-language"><option value="zh">Chinese</option><option value="auto" selected>Auto-detect</option><option value="en">English</option><option value="ja">Japanese</option><option value="ko">Korean</option><option value="es">Spanish</option></select></label>
        </div>
        <div class="stream-sound"><label><input type="checkbox" id="stream-speech" checked>Transcribe audio locally</label><span id="stream-hint"></span></div>
        <details class="stream-extra"><summary>Customize commentary</summary>
          <textarea id="stream-prompt" aria-label="Commentary prompt" rows="2" maxlength="512" placeholder="Describe the software actions on screen in one sentence per segment."></textarea>
          <label><input type="checkbox" id="stream-cpu">Use CPU encoding for compatibility</label>
        </details>
        <p class="stream-error" id="stream-error" role="alert" hidden></p>
        <div class="stream-buttons"><span>The engine does not save a recording.</span><button type="button" id="stream-go" disabled>Checking…</button></div>
      </div>
      <div id="stream-run" hidden>
        <div class="live-layout">
          <div class="stream-main">
            <div class="stream-stage"><video id="stream-video" aria-label="Live stream preview" playsinline muted controls></video><div id="stream-empty"></div></div>
            <div class="stream-line"><p id="stream-config"></p><button id="stream-edge" type="button">Go live</button></div>
            <p class="stream-error" role="status" id="stream-problem" hidden></p>
            <p class="stream-warning" id="stream-video-note"></p>
            <details id="stream-params"><summary>Connection details</summary><div id="stream-data"></div></details>
          </div>
          <section>
            <p class="live-status" role="status" id="stream-counter">Waiting for the first segment</p>
            <ol id="stream-feed" aria-label="Live commentary feed" aria-live="polite"></ol>
          </section>
        </div>
        <div class="stream-buttons">
          <span id="stream-help">Pausing the preview keeps commentary running. Closing this window disconnects you.</span>
          <button type="button" id="stream-back">Change source</button>
        </div>
      </div>`;
    return dialog;
  }
  function showParams(box,session) {
    box.replaceChildren();
    const field=(name,value)=>{
      const wrap=document.createElement('div');
      const label=document.createElement('span'),code=document.createElement('code'),copy=document.createElement('button');
      label.textContent=name;code.textContent=value;copy.type='button';copy.textContent='Copy';
      copy.setAttribute('aria-label','Copy '+name);
      copy.onclick=async()=>{
        try{await navigator.clipboard.writeText(value);copy.textContent='Copied';}
        catch{
          const sel=window.getSelection(),range=document.createRange();
          range.selectNodeContents(code);sel.removeAllRanges();sel.addRange(range);
          copy.textContent='Press Ctrl+C';
        }
        setTimeout(()=>{copy.textContent='Copy';},2200);
      };
      wrap.append(label,code,copy);box.append(wrap);
    };
    const base=location.origin+'/v1/live/'+session.id;
    if(session.source==='obs'){
      field('Server','rtmp://127.0.0.1:1935/live');field('Stream key','splash');
    }
    if(session.source==='push'){
      field('Ingest URL',base+'/ingest');
      field('Local bridge','python -X utf8 tools/live_bridge.py --port '+(location.port || '80')+' --session '+session.id);
    }
    if(session.source!=='obs')field('Event stream',base+'/events');
    const note=document.createElement('p');
    note.textContent=session.source==='obs'?'On this computer, choose Custom in OBS, enter these values and start streaming.':
      'Use your engine credentials. Run the bridge from the project directory to read the local key file.';
    box.append(note);
  }
  function line(feed,r) {
    const li=document.createElement('li'),meta=document.createElement('span'),text=document.createElement('p');
    li.append(meta,text);feed.append(li);
    const update=(item,done)=>{
      text.textContent=item.text;
      meta.textContent=span(item)+(done?' · '+item.completion_ms+' ms'+(item.tokens_per_second>0?' · '+item.tokens_per_second.toFixed(1)+' tok/s':''):' · Generating…');
      if(!done)return;
      meta.title='Measured from segment receipt to completion. First text '+item.first_ms+' ms, '+item.decoder+', reused '+item.reused_tokens+' tokens.';
      if(item.transcript?.trim()){
        const details=document.createElement('details'),summary=document.createElement('summary'),words=document.createElement('p');
        summary.textContent='Show local transcript';words.textContent=item.transcript.trim();
        details.append(summary,words);li.append(details);
      }
    };
    return {li,seq:r.sequence,update};
  }
  function start() {
    const dialog=makeDialog();
    if(!VideoUI.openExternal(dialog))return;
    const el=id=>dialog.querySelector('#stream-'+id);
    const setup=el('setup'),run=el('run'),video=el('video'),feed=el('feed');
    const go=el('go'),speech=el('speech'),interval=el('interval'),language=el('language');
    const modes=[...setup.querySelectorAll('button[data-mode]')];
    const sourcePages=[...setup.querySelectorAll('[data-page]')];
    let mode='',session=null,owner=false,controls,preview,shared,follow=true;
    let ready=false,opening=false,existing=null,capabilities={},alive=true;
    const showError=(node,msg)=>{
      node.textContent=msg || '';node.hidden=!msg;
    };
    const select=k=>{
      mode=k;
      for(const btn of modes)btn.setAttribute('aria-pressed',String(btn.dataset.mode===mode));
      for(const item of sourcePages)item.hidden=item.dataset.page!==mode;
      el('url').disabled=mode!=='pull' || Boolean(existing);
      if(mode!=='pull')el('url').value='';
      go.textContent=existing?'View active stream':{capture:'Choose a tab',pull:'Start commentary',obs:'Wait for OBS',push:'Create endpoint'}[mode];
      go.disabled=opening || !ready;
    };
    const settings=()=>{
      language.disabled=!speech.checked || speech.disabled;
      el('hint').textContent=!VideoUI.asr()?'Whisper unavailable':speech.checked && interval.value==='1'?'Transcribing every second can skip segments. Try 2 seconds.':speech.checked?'Only audio from the source is transcribed.':'Visuals only.';
    };
    const retry=async()=>{
      ready=false;go.disabled=true;
      try{
        const oldID=existing?.id;
        capabilities=await json(root);
        if(!alive || setup.hidden)return;
        existing=capabilities.active;
        for(const b of modes)b.disabled=Boolean(existing) ||
          (b.dataset.mode==='capture' && (!supported() || !capabilities.capture_local)) ||
          (b.dataset.mode==='pull' && !capabilities.pull_local) ||
          (b.dataset.mode==='obs' && !capabilities.obs_local);
        if(existing){
          el('interval').value=String(existing.seconds);
          speech.checked=existing.transcribe;
          showError(el('error'),'A stream is active. You can join and leave the preview without stopping it.');
        }else if(oldID)showError(el('error'),'');
        for(const node of [interval,el('quality'),el('prompt'),el('cpu')])node.disabled=Boolean(existing);
        speech.disabled=Boolean(existing) || !VideoUI.asr();
        ready=true;
        const chosen=modes.find(b=>b.dataset.mode===mode && !b.disabled) || modes.find(b=>!b.disabled);
        select(existing?.source || chosen.dataset.mode);
        settings();
      }catch{
        showError(el('error'),'Cannot read the stream status. Check the server and credentials.');
        go.disabled=false;go.textContent='Check again';
      }
    };
    const teardown=async(stop=false)=>{
      controls?.abort();
      controls=null;
      for(const track of shared?.getTracks() || [])track.stop();
      shared=null;
      preview?.close();preview=null;
      video.pause();video.srcObject=null;
      const old=session;
      session=null;
      el('url').value='';
      el('data').replaceChildren();
      feed.replaceChildren();
      if(stop && old) {
        try {
          const result=await end(old.id);
          if(!result?.ended)throw new Error('Stopping');
        }catch(e){
          if(e.status!==404 && e.status!==410)showError(el('error'),'Stop was not confirmed. Check the stream status.');
        }
      }
      owner=false;
    };
    const back=async(msg='',force=false)=>{
      if(!alive)return;
      el('back').disabled=true;
      showError(el('error'),msg);
      await teardown(owner || force);
      if(!alive)return;
      el('back').disabled=false;
      dialog.classList.remove('is-running');
      run.hidden=true;setup.hidden=false;el('phase').hidden=true;
      el('exit').textContent='Close';
      await retry();
    };
    const watch=async(id,signal)=>{
      let cursor=0,partial=null,generation=0,tries=0;
      const history=(r,done)=>{
        if(r.sequence<=cursor)return;
        if(generation && generation!==r.generation){
          const sep=document.createElement('li');sep.className='stream-cut';
          sep.textContent='Reconnected. Timestamps restart here.';feed.append(sep);
        }
        generation=r.generation;
        if(partial && partial.seq!==r.sequence){partial.li.remove();partial=null;}
        partial=partial || line(feed,r);
        partial.update(r,done);
        if(done){cursor=r.sequence;partial=null;}
        while(feed.childElementCount>60)feed.firstElementChild.remove();
      };
      const render=v=>{
        if(signal.aborted || !alive || session?.id!==id)return false;
        if(v.state==='ended'){back('Stream ended.');return false;}
        tries=0;
        el('phase').dataset.phase=v.state;
        el('phase').textContent=phase[v.state] || 'Connecting';
        const wait=el('empty');
        wait.hidden=Boolean(v.preview.last) || Boolean(shared);
        wait.textContent=v.state==='error'?'No playable frames received':v.source==='obs'?'Start streaming in OBS':v.source==='push'?'Waiting for the publisher':'Receiving video…';
        el('counter').textContent=(v.processing?'Analyzing segment '+v.processing:'Completed '+v.completed)+
          (v.skipped?' · skipped '+v.skipped:'');
        let warning=v.warning || v.notice;
        if(shared && speech.checked && !shared.getAudioTracks().length && !warning)warning='No audio shared. This session will describe the visuals only.';
        if(v.transcribe && v.results.length){
          const voice=v.results.at(-1).asr==='no_audio'?'No audio track':'Local transcription';
          el('config').textContent=title[v.source]+' · every '+v.seconds+' s · '+voice+(shared?'':' · Preview starts muted');
        }
        showError(el('problem'),warning);
        if(v.state==='live' && el('params').dataset.auto==='yes'){
          el('params').open=false;el('params').dataset.auto='no';
        }
        preview?.update(v);
        for(const r of v.results)history(r,true);
        if(v.partial)history(v.partial,false);
        else if(partial && !v.processing){partial.li.remove();partial=null;}
        if(follow)feed.scrollTop=feed.scrollHeight;
        return true;
      };
      while(!signal.aborted && alive){
        try{
          const url=root+'/'+id+'/events?after='+cursor;
          // Cookie-authenticated local pages use the browser's native event
          // stream. Explicit API keys always stay in request headers.
          if(window.EventSource && !Object.keys(authorization()).length) {
            await new Promise((resolve,reject)=>{
              const channel=new EventSource(url);
              const close=()=>{channel.close();signal.removeEventListener('abort',close);resolve();};
              signal.addEventListener('abort',close,{once:true});
              channel.addEventListener('state',msg=>{
                try {if(render(JSON.parse(msg.data))===false)close();}
                catch(e){reject(e);close();}
              });
              channel.onerror=close;
              if(signal.aborted)close();
            });
            if(!signal.aborted && alive)render(await json(root+'/'+id+'?after='+cursor,{signal}));
          } else await states(await request(url,{signal}),render);
        }catch(e){
          if(signal.aborted)return;
          if([401,403,404,410].includes(e.status)){back('Stream ended or authorization expired.');return;}
        }
        if(!signal.aborted){
          showError(el('problem'),'Commentary disconnected. Reconnecting…');
          await new Promise(r=>setTimeout(r,Math.min(5000,400*2**Math.min(tries++,4))));
        }
      }
    };
    const begin=async()=>{
      if(!ready){retry();return;}
      if(opening || session)return;
      if(!existing && mode==='pull' && !/^https?:\/\//i.test(el('url').value.trim())){
        showError(el('error'),'Enter a full HTTP or HTTPS media URL.');el('url').focus();return;
      }
      const selected=mode;
      const cfg={source:selected,seconds:Number(interval.value),preset:el('quality').value,language:language.value,
        transcribe:speech.checked && VideoUI.asr(),software:el('cpu').checked,prompt:el('prompt').value.trim()};
      if(activeModel)cfg.model=activeModel;
      if(selected==='pull')cfg.url=el('url').value.trim();
      showError(el('error'),'');opening=true;go.disabled=true;
      try{
        if(!existing && selected==='capture'){
          // Called only by the button's direct user gesture. No microphone.
          if(!document.hasFocus())throw new Error('Bring this tab to the foreground before choosing a tab to share.');
          const stream=await navigator.mediaDevices.getDisplayMedia({
            video:{frameRate:{ideal:24,max:30},width:{ideal:1280},height:{ideal:720}},audio:cfg.transcribe,
            selfBrowserSurface:'exclude',surfaceSwitching:'exclude',systemAudio:'exclude'
          });
          if(!alive){for(const track of stream.getTracks())track.stop();return;}
          shared=stream;
          if(!stream.getAudioTracks().length)cfg.transcribe=false;
        }
        owner=!existing;
        const live=existing || await json(root,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cfg)});
        if(!clean(live?.id))throw new Error('Invalid live session');
        if(!alive){if(!existing)await end(live.id);return;}
        session=live;el('url').value='';follow=true;
        controls=new AbortController();
        const {signal}=controls;
        setup.hidden=true;run.hidden=false;
        dialog.classList.add('is-running');
        el('phase').hidden=false;el('phase').textContent='Connecting';el('phase').dataset.phase='connecting';
        el('exit').textContent=owner?'Stop commentary':'Leave preview';
        el('back').textContent=owner?'Change source':'End stream';
        el('help').textContent=owner?'Commentary stays in this session. Closing this window ends the stream.':'Viewing an existing stream. Leaving the preview keeps it running.';
        el('empty').hidden=Boolean(shared);el('empty').textContent='Connecting…';
        el('counter').textContent='Waiting for the first segment';
        el('config').textContent=title[live.source]+' · every '+live.seconds+' s · '+(live.transcribe?'Local transcription':'Visuals only')+(shared?'':' · Preview starts muted');
        el('video-note').textContent='';showError(el('problem'),'');
        showParams(el('data'),live);
        el('params').hidden=Boolean(shared);
        el('params').open=owner && ['obs','push'].includes(mode);
        el('params').dataset.auto=el('params').open?'yes':'no';
        el('edge').hidden=Boolean(shared);
        const path=root+'/'+live.id;
        video.muted=true;video.controls=!shared;
        if(shared){
          if(shared.getVideoTracks()[0]?.readyState!=='live')throw new Error('Sharing ended');
          capture(video,shared,path,signal,msg=>{if(!signal.aborted)back(msg);});
        }else preview=new Preview(video,path+'/preview/',el('video-note'));
        watch(live.id,signal);
        el('exit').focus();
      }catch(e){
        if(!alive)return;
        const msg=e.name==='NotAllowedError'?'Sharing was not granted. Choose a tab to try again.':
          e.name==='InvalidStateError'?'Keep this window in front while choosing a tab.':e.message;
        await back(msg);
      }finally{opening=false;if(alive && !session)go.disabled=false;}
    };
    for(const btn of modes)btn.onclick=()=>{if(!opening){showError(el('error'),'');select(btn.dataset.mode);}};
    speech.checked=VideoUI.asr();
    language.value=document.getElementById('video-language').value;
    interval.onchange=speech.onchange=settings;
    feed.onscroll=()=>{follow=feed.scrollHeight-feed.clientHeight-feed.scrollTop<48;};
    go.onclick=begin;
    el('url').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();begin();}});
    el('edge').onclick=()=>preview?.edge();
    el('exit').onclick=()=>dialog.close();
    el('back').onclick=()=>{if(owner || window.confirm('End the stream for all connected viewers?'))back('',true);};
    const dispose=()=>{
      if(!alive)return;
      alive=false;
      window.removeEventListener('pagehide',dispose);
      teardown(owner);
      dialog.remove();
    };
    dialog.addEventListener('close',dispose,{once:true});
    window.addEventListener('pagehide',dispose,{once:true});
    document.body.append(dialog);
    dialog.showModal();
    retry();
  }
  open.addEventListener('click',start);
})();
