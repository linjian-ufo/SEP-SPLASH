// Direct local sound. No browser speech recognition, transcript API, or persistence.
const DirectAudioUI = (() => {
  const trigger = document.getElementById('open-audio');
  function sourceIssue(source) {
    if (source === 'bridge') return '';
    if (!window.isSecureContext) return 'Use a loopback address or HTTPS to capture sound.';
    if (!window.AudioContext || !window.AudioWorkletNode)
      return 'This browser lacks Web Audio capture. Choose External to stream audio with the Python bridge.';
    if (source === 'mic' && !navigator.mediaDevices?.getUserMedia)
      return 'Microphone input is unavailable. Choose Local file or External.';
    if (source === 'share' && !navigator.mediaDevices?.getDisplayMedia)
      return 'Audio sharing is unavailable. Use Chrome or Edge, or choose External.';
    return '';
  }
  const root = '/v1/audio/live';
  const isAudio = file => file.type.startsWith('audio/') || /\.(wav|flac|mp3|ogg|oga|m4a|aac|opus|weba)$/i.test(file.name);
  // MP4 is a container. Read only the track-handler headers, skipping mdat
  // (even a 64-bit, multi-GB payload) without loading or uploading the file.
  async function soundOnlyMp4(file) {
    if (!/\.(mp4|m4v|mov|m4a|3gp)$/i.test(file.name) && !/^(video|audio)\/(mp4|quicktime)/i.test(file.type)) return false;
    let budget=500, voice=false, video=false;
    const tag=(data,p)=>String.fromCharCode(...new Uint8Array(data.buffer,p,4));
    async function boxes(pos,end,parent) {
      while(pos<end){
        if(--budget<0 || end-pos<8)throw new Error('Invalid MP4 header');
        const b=new DataView(await file.slice(pos,Math.min(end,pos+16)).arrayBuffer());
        let len=b.getUint32(0), skip=8;
        const type=tag(b,4);
        if(len===1){len=Number(b.getBigUint64(8));skip=16;}
        if(len===0)len=end-pos;
        if(!Number.isSafeInteger(len) || len<skip || len>end-pos)throw new Error('Invalid MP4 length');
        const start=pos+skip;
        if((!parent && type==='moov') || (parent==='moov' && type==='trak') ||
            (parent==='trak' && type==='mdia')) {
          await boxes(start,pos+len,type);
          if(!parent || video)return;
        } else if(parent==='mdia' && type==='hdlr'){
          if(len<skip+12)throw new Error('Missing handler');
          const h=new DataView(await file.slice(start+8,start+12).arrayBuffer());
          const kind=tag(h,0);
          voice ||= kind==='soun';
          video ||= kind==='vide';
        }
        pos+=len;
      }
    }
    try {await boxes(0,file.size,'');return voice && !video;} catch {return false;}
  }
  const clock = ms => (ms>=3600000 ? Math.floor(ms/3600000)+':'+String(Math.floor(ms/60000)%60).padStart(2,'0') : Math.floor(ms/60000)) + ':' + String(Math.floor(ms/1000) % 60).padStart(2, '0') + '.' + Math.floor(ms/100)%10;
  let ready = false, focusAvailable=false;
  const icons = {
    mic:'<rect x="9" y="2" width="6" height="13" rx="3"/><path d="M5 10v2a7 7 0 0 0 14 0v-2m-7 9v3"/>',
    share:'<rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8m-4-4v4M8 9v2m4-5v8m4-5v2"/>',
    file:'<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M8 14v2m4-5v8m4-5v2"/>',
    bridge:'<path d="M8 6a7 7 0 0 0 0 12m8-12a7 7 0 0 1 0 12M5 3a11 11 0 0 0 0 18M19 3a11 11 0 0 1 0 18"/><circle cx="12" cy="12" r="2"/>'
  };
  const labels = {mic:'Microphone',share:'System audio',file:'Local file',bridge:'External'};
  const tips = {mic:'Microphone permission is requested on Start. Closing the panel stops capture.',share:'Choose a tab or screen and enable audio sharing. Only audio is sent.',file:'Choose audio or video with a soundtrack. Analysis follows playback.',bridge:'Start a session, then send authenticated 16 kHz mono PCM with the local audio bridge.'};
  const sounds = {speech:'Voice',sound:'Sound',mixed:'Voice and sound'};
  function create() {
    const panel = document.createElement('dialog');
    panel.className = 'audio-dialog';
    panel.setAttribute('aria-labelledby','audio-title');
    const icon = k => '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" aria-hidden="true" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">'+icons[k]+'</svg>';
    panel.innerHTML = `
      <header><h2 id="audio-title">Live listening</h2><span id="audio-phase" role="status">Ready</span>
        <button id="audio-close" type="button" aria-label="Close" title="Close">×</button></header>
      <div class="audio-body">
        <div id="audio-sources" role="group" aria-label="Audio input">`+
          Object.keys(icons).map(k=>'<button type="button" data-source="'+k+'">'+icon(k)+labels[k]+'</button>').join('')+`
        </div>
        <div id="audio-setup">
          <p id="audio-hint"></p>
          <label id="audio-devices">Input device<select id="audio-device"><option value="">Default microphone</option></select></label>
          <label id="audio-mix-wrap" hidden><input type="checkbox" id="audio-mix">Include microphone</label>
          <div id="audio-file-wrap" hidden>
            <input type="file" id="audio-file" accept="audio/*,video/*,.flac,.opus,.m4a" hidden>
            <button type="button" id="audio-browse">Choose audio or video</button>
            <span id="audio-name">or drop a file here</span>
            <audio id="audio-preview" controls preload="metadata" hidden></audio>
          </div>
          <div class="audio-options">
            <label>Sound<select id="audio-noise"><option value="off">Off</option><option value="light">Light filter</option><option value="strong">Strong filter</option></select></label>
            <label>Update interval<select id="audio-interval"><option value="400">0.4 s</option><option value="800" selected>0.8 s</option><option value="1500">1.5 s</option><option value="2500">2.5 s</option></select></label>
            <label>Audio context<select id="audio-window"><option value="4000">4 s</option><option value="8000" selected>8 s</option><option value="16000">16 s</option><option value="30000">30 s</option></select></label>
          </div>
          <div id="audio-focus-info" hidden><p id="audio-speaker-hint"></p>
            <input id="audio-ref" type="file" accept="audio/*,.wav,.mp3,.m4a,.flac" aria-label="Speaker sample" hidden>
          </div>
          <label class="audio-early"><input type="checkbox" id="audio-anticipate"><span>Prepare during pauses (beta)<small>A new sound cancels the pending answer.</small></span></label>
          <label class="audio-ask">What should the model listen for? <span>Optional</span>
            <input id="audio-prompt" maxlength="700" autocomplete="off" placeholder="For example, what did the speaker decide?">
          </label>
        </div>
        <div id="audio-monitor" hidden>
          <div id="audio-config"></div>
          <div class="audio-track"><time id="audio-time">0:00.0</time><div id="audio-level" aria-label="Input level" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"></div>
          <label id="audio-mute-wrap" hidden><input type="checkbox" id="audio-mute">Mute playback</label></div>
          <div id="audio-command-wrap" hidden><code id="audio-command"></code><button type="button" id="audio-copy">Copy bridge command</button></div>
        </div>
        <section id="audio-reading" hidden>
          <div class="audio-line"><strong>Live interpretation</strong><span id="audio-range"></span></div>
          <div id="audio-answer" aria-live="polite" aria-atomic="true"></div>
          <div id="audio-latency"></div>
          <div id="audio-explain"></div>
        </section>
        <details id="audio-log" hidden><summary>Recent updates</summary><ul></ul></details>
        <div id="audio-error" role="alert" hidden></div>
      </div>
      <footer><span id="audio-privacy"></span><button type="button" id="audio-cancel" hidden>Cancel</button><button type="button" id="audio-go">Start listening</button></footer>`;
    return panel;
  }
  async function request(url,opts={}) {
    const r = await fetch(url,{cache:'no-store',...opts,headers:{...authorization(),...opts.headers}});
    if (!r.ok) {
      let problem;
      try { problem=(await r.json()).error?.message; } catch {}
      throw new Error(problem || 'HTTP '+r.status);
    }
    return r;
  }
  async function events(response,handle) {
    const reader=response.body.getReader(), decoder=new TextDecoder();
    let pending = '';
    try {
      for (;;) {
        const {done,value}=await reader.read();
        if (done) break;
        pending+=decoder.decode(value,{stream:true});
        let end;
        while ((end=pending.indexOf('\n'))>=0) {
          const line=pending.slice(0,end).trim();
          pending=pending.slice(end+1);
          if (line.startsWith('data:')) handle(JSON.parse(line.slice(5)));
        }
        if (pending.length>131072) throw new Error('The connection closed. Capture stopped.');
      }
    } finally { reader.releaseLock(); }
  }
  function open(file) {
    const panel=create();
    if (!VideoUI.openExternal(panel,true)) return;
    document.body.appendChild(panel);
    const el=id=>panel.querySelector('#audio-'+id);
    const sources=[...el('sources').querySelectorAll('button')];
    let source=file?'file':sourceIssue('mic')?'bridge':'mic', chosen, blob, active, closed=false, previous;
    const preview=el('preview');
    const meter=el('level');
    for(let i=0;i<38;i++) meter.append(document.createElement('i'));
    const bars=[...meter.children];
    function level(amount) {
      meter.setAttribute('aria-valuenow',String(Math.round(amount*100)));
      bars.forEach((bar,i)=>bar.classList.toggle('lit',i<amount*bars.length));
    }
    const modelName=()=>typeof activeModel==='string' ? activeModel : '';
    function phase(label,on=false) {
      el('phase').textContent=label;
      el('phase').classList.toggle('on',on);
    }
    function warn(message='') { el('error').textContent=message; el('error').hidden=!message; }
    if(focusAvailable){
      el('noise').add(new Option('Speaker · intro','first'));
      if(window.OfflineAudioContext)el('noise').add(new Option('Speaker · file','reference'));
    }
    function updateSpeaker(){
      const mode=el('noise').value;
      el('focus-info').hidden=!['first','reference'].includes(mode);
      el('speaker-hint').textContent=mode==='reference'?'Use a clear solo voice recording with permission. This session uses the first 3 seconds. Brief remarks may be missed.':'Have the main speaker talk alone for 3 seconds. Focus starts after this unfiltered intro. Brief remarks may be missed.';
      el('ref').hidden=mode!=='reference';
      if(mode!=='reference')el('ref').value='';
    }
    el('noise').onchange=updateSpeaker;
    async function reference(){
      const file=el('ref').files[0];
      if(!file || file.size>4*1024*1024)throw new Error('Choose a solo voice sample of at least 3 seconds and at most 4 MB.');
      const ctx=new OfflineAudioContext(1,48000,16000);
      let buffer;
      try {buffer=await ctx.decodeAudioData(await file.arrayBuffer());}
      catch {throw new Error('Choose a solo voice sample of at least 3 seconds and at most 4 MB.');}
      if(buffer.length<48000)throw new Error('Choose a solo voice sample of at least 3 seconds and at most 4 MB.');
      const node=ctx.createBufferSource();
      node.buffer=buffer;
      node.connect(ctx.destination);
      node.start();
      const raw=(await ctx.startRendering()).getChannelData(0);
      const dst=new Int16Array(48000);
      for(let i=0;i<dst.length;i++)dst[i]=Math.max(-32768,Math.min(32767,Math.round(raw[i]*32768)));
      const bytes=new Uint8Array(dst.buffer);
      let out='';
      for(let i=0;i<bytes.length;i+=8192)out+=String.fromCharCode(...bytes.subarray(i,i+8192));
      return btoa(out);
    }
    function select(value) {
      if(active)return;
      source=value;
      warn(ready?'':'Install qwen4-direct-audio.bin before listening.');
      for (const button of sources) button.setAttribute('aria-pressed',String(button.dataset.source===value));
      const issue=sourceIssue(value);
      el('hint').textContent=issue || tips[value];
      el('noise').value='off';
      updateSpeaker();
      el('devices').hidden=value!=='mic';
      el('mix-wrap').hidden=value!=='share';
      el('file-wrap').hidden=value!=='file';
      if(value!=='file') preview.pause();
      el('go').disabled=!ready || Boolean(issue);
      if(value==='mic' && navigator.mediaDevices?.enumerateDevices) {
        navigator.mediaDevices.enumerateDevices().then(items=>{
          if(closed || active)return;
          const picked=el('device').value;
          el('device').options.length=1;
          for(const d of items.filter(d=>d.kind==='audioinput' && d.deviceId && d.deviceId!=='default' && d.label)){
            el('device').add(new Option(d.label,d.deviceId));
          }
          if(picked)el('device').value=picked;
        }).catch(()=>{});
      }
    }
    function choose(f) {
      if (!f || active) return;
      select('file');
      chosen=f;
      if (blob) URL.revokeObjectURL(blob);
      preview.src=blob=URL.createObjectURL(f);
      preview.hidden=false;
      el('name').textContent=f.name;
      preview.onloadedmetadata=()=>{
        if(chosen!==f)return;
        const d=preview.duration;
        const only=/\.(mp4|m4v|mov)$/i.test(f.name)?'Audio track · ':'';
        el('name').textContent=only+f.name+(Number.isFinite(d)?' · '+clock(d*1000):'');
        if(source==='file')el('hint').textContent=sourceIssue('file') || 'Seek in the player to start listening at that time.';
      };
    }
    function running(value) {
      for (const b of sources) b.disabled=value;
      el('setup').hidden=value;
      el('cancel').hidden=!value;
      el('monitor').hidden=!value;
      el('go').disabled=!ready;
      el('go').textContent=value?'Finish':'Start again';
      if(!value) level(0);
    }
    function addResult(item) {
      if(previous && previous.text!==item.text) {
        const entry=document.createElement('li'), time=document.createElement('time');
        time.textContent=clock(previous.end_ms);
        entry.append(time, document.createTextNode(previous.text));
        const list=el('log').querySelector('ul');
        list.prepend(entry);
        while(list.children.length>12)list.lastChild.remove();
        el('log').hidden=false;
      }
      previous=item;
    }

    function display(state, item) {
      if (state!==active || closed) return;
      if(item.type==='error'){ warn(item.message); return; }
      if(item.type==='done'){
        const label=item.reason==='finished'?'Finished':item.reason==='idle'?'Timed out':'Stopped';
        if (!previous && item.reason==='finished') el('answer').textContent='Unclear sound';
        clean(state,false,label);
        return;
      }
      if(state.offset && item.end_ms!=null){
        item={...item,start_ms:item.start_ms+state.offset,end_ms:item.end_ms+state.offset};
      }
      if(source==='bridge') el('time').textContent=clock(item.end_ms);
      if(item.type==='quiet' || item.type==='unclear') {
        phase(item.type==='quiet'?'Quiet':'Unclear sound',true);
        el('explain').textContent='Waiting for more sound…';
        return;
      }
      if(!['partial','result'].includes(item.type)) return;
      if(!state.ending) phase('Listening',true);
      el('range').textContent=[sounds[item.audio?.kind],clock(item.start_ms)+' – '+clock(item.end_ms)].filter(Boolean).join(' · ');
      el('answer').textContent=item.text;
      el('explain').textContent=item.last?'':'Early interpretations can change as more sound arrives.';
      const stats=['Encoder '+Math.round(item.audio.encoder_ms)+' ms','First output '+Math.round(item.first_ms)+' ms'];
      if(item.type==='result') {
        stats.push('Completed '+Math.round(item.completion_ms)+' ms');
        addResult(item);
      }
      if(item.prepared){
        stats.splice(0,stats.length,'Prepared in '+Math.round(item.prepare_ms)+' ms',
            'After confirmation '+item.first_ms.toFixed(1)+' ms');
      }
      if(Number.isSafeInteger(item.audio.audio_tokens)){
        stats.unshift('Audio vectors '+item.audio.audio_tokens);
        el('latency').title='Each 2048-dimensional vector occupies one model input position. This is not a word count.';
      }
      if(item.coalesced)stats.push('Coalesced updates '+item.coalesced);
      el('latency').textContent=stats.join('   ·   ');
    }
    function stopTracks(s) {
      for(const stream of s.streams) for(const track of stream.getTracks()) {
        track.onended=null;
        track.stop();
      }
      if(s.media){s.media.onended=null;s.media.onerror=null;s.media.pause();}
    }
    function disconnect(s) {
      stopTracks(s);
      if(s.node){s.node.port.onmessage=null;s.node.disconnect();}
      if(s.ctx && s.ctx.state!=='closed') s.ctx.close().catch(()=>{});
      if(s.media){s.media.removeAttribute('src');s.media.load();}
      clearTimeout(s.deadline);
    }
    function remove(url) {
      if(url) request(url,{method:'DELETE',keepalive:true}).catch(()=>{});
    }
    function clean(s,abort,label) {
      if(s!==active)return;
      active=null;
      disconnect(s);
      s.cancel.abort();
      if(abort) remove(s.url);
      phase(label);
      running(false);
      el('explain').textContent=abort?'':el('error').hidden?'Capture stopped. The final audio window was submitted.':'';
      el('command').textContent='';
      if (!closed) el('go').focus();
    }
    function failure(s,err) {
      if(s!==active || closed)return;
      clean(s,true,'Stopped');
      warn(err.name==='NotAllowedError'?'Audio permission was denied. Check the browser permissions.':err.message || 'The connection closed. Capture stopped.');
    }
    async function finish(s) {
      if(!s || s!==active || s.ending)return;
      if(!s.url){ clean(s,true,'Stopped');return; }
      s.ending=true;
      phase('Finishing');
      el('go').disabled=true;
      try {
        if(s.node){
          if(s.media)s.media.pause();
          const flushed=new Promise(resolve=>{s.flush=resolve;});
          s.node.port.postMessage('finish');
          stopTracks(s);
          await Promise.race([flushed,new Promise((_,reject)=>{
            s.deadline=setTimeout(()=>reject(new Error('The connection closed. Capture stopped.')),2000);
          })]);
          clearTimeout(s.deadline);
        }
        disconnect(s);
        await s.chain;
        if(active===s)await request(s.url+'/finish',{method:'POST',signal:s.cancel.signal});
      } catch(e){failure(s,e);}
    }
    function enqueue(s,data) {
      if(s!==active)return;
      if(data==='finished'){s.flush?.();return;}
      const sound=new Int16Array(data);
      let power=0;
      for(const v of sound)power+=v*v;
      level(Math.min(1,Math.max(0,(20*Math.log10(Math.sqrt(power/sound.length)/32768+.00001)+65)/62)));
      s.samples+=sound.length;
      el('time').textContent=clock(s.samples/16+(s.offset||0));
      if(s.pending>=24){failure(s,new Error('The connection could not keep up. Capture stopped.'));return;}
      s.pending++;
      s.chain=s.chain.then(async()=>{
        if(s!==active)return;
        const r=await request(s.url+'/chunks/'+s.seq,{
          method:'POST',body:data,headers:{'Content-Type':'audio/pcm'},signal:s.cancel.signal
        });
        const ack=await r.json();
        if(ack.next_seq!==++s.seq)throw new Error('The connection closed. Capture stopped.');
        s.pending--;
      }).catch(e=>failure(s,e));
    }
    async function acquire(s) {
      if(source==='bridge') return;
      const issue=sourceIssue(source);
      if(issue)throw new Error(issue);
      if(source==='file' && !chosen)throw new Error('Choose an audio or video file first.');
      const register=stream=>{
        if(s!==active){stream.getTracks().forEach(t=>t.stop());throw new Error('The connection closed. Capture stopped.');}
        for(const track of stream.getVideoTracks()){track.stop();stream.removeTrack(track);}
        const audio=stream.getAudioTracks();
        if(!audio.length || audio.every(t=>t.readyState==='ended')) throw new Error('No audio track was shared. Choose the source again and enable audio.');
        s.streams.push(stream);
        for(const t of audio)t.onended=()=>finish(s);
      };
      phase(source==='file'?'Preparing':'Awaiting access');
      // Request display sharing inside the click gesture. No screen images
      // enter the audio graph, recording API or outgoing HTTP requests.
      if(source==='share'){
        if(el('mix').checked && !navigator.mediaDevices.getUserMedia)
          throw new Error('Turn off microphone mixing to share audio in this browser.');
        register(await navigator.mediaDevices.getDisplayMedia({
          video:{frameRate:{ideal:1,max:2}},audio:{noiseSuppression:false,autoGainControl:false,echoCancellation:false},
          systemAudio:'include',selfBrowserSurface:'exclude'
        }));
      }
      if(source==='mic' || (source==='share' && el('mix').checked)){
        const id=el('device').value;
        register(await navigator.mediaDevices.getUserMedia({video:false,audio:{
          ...(id?{deviceId:{exact:id}}:{}),channelCount:{ideal:1},echoCancellation:true,
          noiseSuppression:false,autoGainControl:true
        }}));
      }
      if(s!==active) return;
      try {s.ctx=new AudioContext({sampleRate:16000,latencyHint:'interactive'});}
      catch {s.ctx=new AudioContext({latencyHint:'interactive'});}
      await s.ctx.resume();
      await s.ctx.audioWorklet.addModule('/chat-assets/audio-worklet.js');
      if(s!==active)return;
      s.node=new AudioWorkletNode(s.ctx,'splash-direct-pcm',{numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1]});
      s.node.onprocessorerror=()=>failure(s,new Error('The connection closed. Capture stopped.'));
      s.node.port.onmessage=e=>enqueue(s,e.data);
      s.node.connect(s.ctx.destination);
      let sink=s.node;
      if(s.ctx.sampleRate>16000) {
        const filter=s.ctx.createBiquadFilter();
        filter.type='lowpass';
        filter.frequency.value=7220;
        filter.Q.value=-3;
        filter.connect(sink);
        sink=filter;
      }
      if(source==='file'){
        s.offset=preview.ended?0:Math.round((preview.currentTime||0)*1000);
        const media=s.media=document.createElement('audio');
        media.preload='auto';
        media.src=blob;
        media.onended=()=>finish(s);
        media.onerror=()=>failure(s,new Error('Cannot play this track. Use the external bridge or convert to WAV or MP3.'));
        const node=s.ctx.createMediaElementSource(media);
        node.connect(sink);
        s.output=s.ctx.createGain();
        s.output.gain.value=el('mute').checked?0:1;
        node.connect(s.output).connect(s.ctx.destination);
      } else {
        for (const stream of s.streams) {
          const gain=s.ctx.createGain();
          gain.gain.value=1/s.streams.length;
          s.ctx.createMediaStreamSource(stream).connect(gain).connect(sink);
        }
      }
    }

    async function start() {
      if(active || closed || !ready)return;
      preview.pause();
      warn();
      previous=null;
      el('log').hidden=true;
      el('log').querySelector('ul').replaceChildren();
      el('reading').hidden=false;
      el('answer').textContent='Speak or play audio to see the interpretation update here.';
      el('range').textContent=el('latency').textContent=el('explain').textContent='';
      el('time').textContent='0:00.0';
      el('mute-wrap').hidden=source!=='file';
      el('command-wrap').hidden=true;
      meter.hidden=source==='bridge';
      const s=active={streams:[],cancel:new AbortController(),pending:0,seq:0,samples:0,chain:Promise.resolve()};
      running(true);
      el('go').disabled=true;
      const signal=s.cancel.signal;
      const opts={interval_ms:Number(el('interval').value),window_ms:Number(el('window').value),
        anticipate:el('anticipate').checked,prompt:el('prompt').value.trim(),model:modelName(),denoise:el('noise').value};
      el('config').textContent=[labels[source],el('noise').selectedOptions[0].textContent,
         opts.interval_ms+' ms',opts.window_ms/1000+' s',opts.anticipate?'Prepare during pauses (beta)':''].filter(Boolean).join(' · ');
      try {
        if(['first','reference'].includes(opts.denoise)){
          opts.speaker=opts.denoise;opts.denoise='off';
        }
        if(opts.speaker==='reference'){
          opts.reference_pcm16=await reference();
          el('ref').value='';
          if(s!==active)return;
        }
        await acquire(s);
        if(s!==active)return;
        phase('Preparing');
        const json=await request(root,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(opts)});
        delete opts.reference_pcm16;
        const response=await json.json();
        if(s!==active){remove(response.url);return;}
        s.url=response.url;
        // Some browsers wait for the first body bytes before resolving fetch.
        // The publisher must be able to start before the first event arrives.
        s.events=request(response.events,{signal})
          .then(r=>events(r,item=>display(s,item)))
          .then(()=>{if(s===active)failure(s,new Error('The connection closed. Capture stopped.'));}).catch(e=>failure(s,e));
        if(s!==active || s.ending)return;
        if(source==='bridge'){
          el('command-wrap').hidden=false;
          const python = /^Win/i.test(navigator.platform) ? 'python' : 'python3';
          el('command').textContent=python+' -X utf8 tools/audio_bridge.py --base '+location.origin+' --session '+response.id+' --input "audio.wav"';
          el('copy').textContent='Copy bridge command';
          phase('Awaiting stream',true);
        }else{
          s.node.port.postMessage('start');
          if(s.media){
            if(s.offset>0) s.media.currentTime=s.offset/1000;
            await s.media.play();
          }
          if(s!==active || s.ending)return;
          phase('Listening',true);
        }
        el('go').disabled=false;
        el('answer').textContent='Receiving audio…';
      }catch(e){failure(s,e);}
    }
    for(const b of sources)b.onclick=()=>select(b.dataset.source);
    el('file').onchange=e=>{choose(e.target.files[0]);e.target.value='';};
    el('browse').onclick=()=>el('file').click();
    el('close').onclick=()=>panel.close();
    el('cancel').onclick=()=>{if(active) clean(active,true,'Stopped');};
    el('go').onclick=()=>active?finish(active):start();
    el('mute').onchange=()=>{if(active?.output)active.output.gain.value=el('mute').checked?0:1;};
    el('copy').onclick=async()=>{
      try {await navigator.clipboard.writeText(el('command').textContent);el('copy').textContent='Copied';}
      catch {const range=document.createRange();range.selectNodeContents(el('command'));getSelection().removeAllRanges();getSelection().addRange(range);}
    };
    panel.ondragover=e=>{e.preventDefault();e.stopPropagation();};
    panel.ondrop=e=>{
      e.preventDefault();e.stopPropagation();
      if(active)return;
      if(e.dataTransfer.files.length!==1){warn('Choose a single file for live listening.');return;}
      choose(e.dataTransfer.files[0]);
    };
    function dispose(){
      if(closed)return;
      closed=true;
      if(active)clean(active,true,'Stopped');
      preview.pause();
      preview.removeAttribute('src');
      if(blob)URL.revokeObjectURL(blob);
      window.removeEventListener('pagehide',dispose);
      panel.remove();
    }
    window.addEventListener('pagehide',dispose);
    panel.addEventListener('close',dispose,{once:true});
    el('privacy').textContent='Audio goes to the connected server. This panel does not save recordings.';
    el('privacy').title='Short audio windows reach the model without a transcript.';
    select(source);
    if(file)choose(file);
    panel.showModal();
  }
  trigger.onclick=()=>open();
  return {
    configure(model) {
      ready=Boolean(model.audio?.enabled);
      focusAvailable=Boolean(model.audio?.speaker_focus);
      trigger.hidden=false;
      trigger.title=ready?'Live listening':'Install qwen4-direct-audio.bin before listening.';
      if(ready) {
        if(!fileInput.accept.includes('audio/*'))fileInput.accept+=',audio/*,.wav,.flac,.mp3,.aac,.opus,.m4a,.mp4';
        attach.title='Add an image, video or audio';
        attach.setAttribute('aria-label',attach.title);
      }
    },
    async files(files) {
      let sound=files.find(isAudio);
      if(!sound)for(const f of files){
        if(await soundOnlyMp4(f)){sound=f;break;}
      }
      if(!sound)return false;
      open(sound);
      if(files.length>1) {
        const e=document.getElementById('audio-error');
        if(e){e.hidden=false;e.textContent='Choose a single file for live listening.';}
      }
      return true;
    }
  };
})();
