// node --test tests/video_stream.test.js
// Exercise the same client code as the page, with split UTF-8 and SSE chunks.
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {test} = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const text = readFileSync(join(__dirname,'../assets/chat-assets/video.js'),'utf8');
const source = text.slice(text.indexOf('  async function commentaryStream'),text.indexOf('  let live = null;'));
const context = {TextDecoder};
vm.runInNewContext(source,context);

function reply(raw) {
  const body = new ReadableStream({
    start(ctrl) {
      for (const n of new TextEncoder().encode(raw)) ctrl.enqueue(Uint8Array.of(n));
      ctrl.close();
    }
  });
  return {ok:true, body};
}
const frame = data => 'data: ' + JSON.stringify(data) + '\r\n\r\n';
const chunk = content => frame({choices:[{delta:{content}}]});
test('fragmented event stream, UTF-8 and timings', async () => {
  const rendered = [];
  const data = ': poll\n\n' + chunk('red 🔴') + chunk(' → blue 🔵') + frame({timings:{predicted_per_second:222.3, cache_n:125}}) + 'data: [DONE]';
  const result = await context.commentaryStream(reply(data), t => rendered.push(t));
  assert.equal(result.text,'red 🔴 → blue 🔵');
  assert.deepEqual(rendered,['red 🔴','red 🔴 → blue 🔵']);
  assert.equal(result.tps,222.3);
  assert.equal(result.reused,125);
});
test('incomplete or failed replies cannot be committed', async () => {
  for (const data of [chunk('partial'), 'data: [DONE]\n\n', chunk('x')+frame({error:{message:'failed'}})]) {
    await assert.rejects(context.commentaryStream(reply(data),() => {}));
  }
});
test('bounded history, stable prefix, and reset on seek', () => {
  const memory = context.commentaryHistory();
  let previous = '';
  for (let i=0;i<60;i++) {
    const u = {role:'user', content:[{type:'video_url',video_url:{start_seconds:i*2}}]};
    const msgs = memory.messages(u);
    assert.ok(msgs.length<=15);
    if (i) {
      assert.equal(msgs.at(-3).content.at(-1).video_url.start_seconds,(i-1)*2);
      if (msgs.length > 3) assert.equal(JSON.stringify(msgs.slice(0,-2)),previous);
    }
    previous = JSON.stringify(msgs);
    memory.commit(u,'x'.repeat(150),String(i));
  }
  memory.clear();
  assert.equal(memory.messages({role:'user'}).length,1);
});
