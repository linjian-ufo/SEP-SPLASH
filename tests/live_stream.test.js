// node --test tests/live_stream.test.js
// Fixtures execute the real page functions with local streams and no grants.
const {readFileSync}=require('node:fs');
const {join}=require('node:path');
const {test}=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const asset=name=>readFileSync(join(__dirname,'../assets/',name),'utf8');
const page=asset('index.html'),video=asset('chat-assets/video.js'),live=asset('chat-assets/live.js');

test('new videos select continuity, manual opt-out survives other actions',()=>{
  assert.match(page,/id="video-continuous" checked/);
  assert.match(video,/addEventListener\('drop',[\s\S]*addFiles\(e.dataTransfer.files\)/);
  assert.match(page,/async function addFiles[\s\S]*VideoUI\.accepts\(all\)/);
  const acceptSource=video.slice(video.indexOf('  function accepts('),video.indexOf("  scene.addEventListener("));
  const box={checked:false};
  const c={byId:k=>{assert.equal(k,'video-continuous');return box;},enabled:true,live:null,limits:{videos:4},
    attachments:[],messages:[],parts:()=>[],isVideo:v=>v.type.startsWith('video/'),typeFor:f=>f.type,warn:()=>{}};
  vm.runInNewContext(acceptSource,c);
  const movie={type:'video/mp4'};
  assert.equal(c.accepts([movie]),true);
  assert.equal(box.checked,true);
  box.checked=false;
  c.accepts([{type:'image/png'}]);
  assert.equal(box.checked,false);
  assert.equal(c.accepts(Array(5).fill(movie)),false);
  assert.equal(box.checked,false);
  c.accepts([movie]);
  assert.equal(box.checked,true);
  c.live={};box.checked=false;
  assert.equal(c.accepts([movie]),false);
  assert.equal(box.checked,false);
});

test('SSE carries partial text and completed results across split UTF-8',async()=>{
  const c={TextDecoder};
  vm.runInNewContext(live.slice(live.indexOf('  async function states('),live.indexOf('  function once(')),c);
  const wire='id: 2\nevent: state\ndata: {"partial":"red 🔴"}\n\n'+
    'id: 3\r\nevent: state\r\ndata: {"results":[{"text":"green 🟢"}]}\r\n\r\n';
  const body=new ReadableStream({start(ctrl){
    for(const i of new TextEncoder().encode(wire))ctrl.enqueue(Uint8Array.of(i));
    ctrl.close();
  }});
  const seen=[];
  await c.states({body},s=>seen.push(s));
  assert.equal(seen[0].partial,'red 🔴');
  assert.equal(seen[1].results[0].text,'green 🟢');
  assert.equal(body.locked,false);
});

test('a single recorder sends ordered WebM data and stops on cancel',async()=>{
  let recorder;
  class Recording extends EventTarget{
    constructor(stream,{mimeType}){super();recorder=this;this.mime=mimeType;}
    start(delay){this.delay=delay;this.state='recording';}
    stop(){this.state='inactive';}
    data(){const event=new Event('dataavailable');event.data=new Blob(['media']);this.dispatchEvent(event);}
  }
  let next=0,active=0,high=0;
  const c={MediaRecorder:Recording,json:async(path,options)=>{
    assert.equal(path,'/v1/live/abc/chunks/'+next);
    assert.equal(options.headers['Content-Type'],'video/webm');
    high=Math.max(high,++active);
    await new Promise(r=>setImmediate(r));
    active--;
    return {next:++next};
  }};
  vm.runInNewContext(live.slice(live.indexOf('  function capture('),live.indexOf('  function makeDialog(')),c);
  const job=new AbortController();
  c.capture({play:async()=>{}},{getAudioTracks:()=>[],getVideoTracks:()=>[new EventTarget()]},
    '/v1/live/abc',job.signal,assert.fail);
  assert.equal(recorder.delay,250);
  assert.equal(recorder.mime,'video/webm;codecs=vp8');
  recorder.data();recorder.data();recorder.data();
  for(let i=0;i<15 && next<3;i++)await new Promise(r=>setImmediate(r));
  assert.equal(next,3);assert.equal(high,1);
  job.abort();
  assert.equal(recorder.state,'inactive');
  recorder.data();
  await new Promise(r=>setImmediate(r));
  assert.equal(next,3);
});

test('live UI never persists source addresses or captured data',()=>{
  assert.doesNotMatch(live, /localStorage|sessionStorage|indexedDB|getUserMedia/);
  assert.match(live,/getDisplayMedia/);
  assert.match(live,/track\.stop\(\)/);
  assert.match(live,/URL\.revokeObjectURL/);
  assert.match(live,/clearTimeout\(timer\)/);
  assert.match(live,/\.transcribe\?'Local transcription':'Visuals only'/);
});
