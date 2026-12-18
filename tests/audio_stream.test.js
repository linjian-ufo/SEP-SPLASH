'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const read = file => fs.readFileSync(path.join(__dirname, '../assets/chat-assets', file), 'utf8');

function pcm(rate) {
  const chunks = [];
  let Processor;
  class AudioWorkletProcessor {
    constructor() {
      this.port = {postMessage(value, transfer) {
        chunks.push(typeof value === 'string' ? value : new Int16Array(structuredClone(value, {transfer})));
      }};
    }
  }
  vm.runInNewContext(read('audio-worklet.js'), {
    AudioWorkletProcessor, sampleRate: rate,
    registerProcessor(id, parser) {
      assert.equal(id, 'splash-direct-pcm');
      Processor = parser;
    }
  });
  return {stream: new Processor(), chunks};
}
for (const rate of [16000, 44100, 48000, 96000, 8000]) {
  test('Worklet preserves duration across fractional blocks at ' + rate + ' Hz', () => {
    const {stream, chunks} = pcm(rate);
    stream.process([[new Float32Array(1000)]]);
    stream.port.onmessage({data:'start'});
    assert.equal(stream.process([[]]), true);
    for (let i = 0; i < rate; i += 128) {
      const n = Math.min(128,rate-i);
      assert.equal(stream.process([[new Float32Array(n).fill(.5),new Float32Array(n).fill(-.25)]]), true);
    }
    stream.port.onmessage({data:'finish'});
    assert.equal(chunks.pop(), 'finished');
    assert.equal(chunks.length, 10);
    for (const c of chunks) {
      assert.equal(c.length, 1600);
      assert.ok(c.every(v=>v === 4096));
    }
  });
}
test('Partial PCM tail, clipping and stop do not leak samples', () => {
  const {stream,chunks} = pcm(16000);
  stream.port.onmessage({data:'start'});
  stream.process([[Float32Array.of(-2, -1, 0, .5, 1, 2)]]);
  stream.port.onmessage({data:'finish'});
  stream.process([[new Float32Array(3200).fill(1)]]);
  assert.equal(chunks.length, 2);
  assert.deepEqual([...chunks[0]],[-32768,-32768,0,16384,32767,32767]);
  assert.equal(chunks[1],'finished');
});

function box(tag,body,large=false) {
  const h = Buffer.alloc(large?16:8);
  h.writeUInt32BE(large ? 1 : h.length+body.length);
  if (large) h.writeBigUInt64BE(BigInt(h.length+body.length),8);
  h.write(tag,4,4,'ascii');
  return Buffer.concat([h,body]);
}
const track = kind => box('trak',box('mdia',box('hdlr',Buffer.concat([Buffer.alloc(8),Buffer.from(kind)]))));
function localFile(bytes, name='test.mp4', type='video/mp4') {
  const blob = new Blob([bytes]);
  return {name, type, size:blob.size, slice(start,end) {
    assert.ok(end-start <= 16);
    this.read += end-start;
    return blob.slice(start,end);
  },read:0};
}
const script = read('audio.js');
const begin = script.indexOf('async function soundOnlyMp4(');
const end = script.indexOf('const clock',begin);
assert.ok(begin>=0 && end>begin);
const audioOnly = vm.runInNewContext('('+script.slice(begin,end).trim()+')');
test('Audio-only MP4 is recognized with moov after mdat without reading media data', async () => {
  const file = localFile(Buffer.concat([
    box('ftyp',Buffer.from('isom')), box('mdat',Buffer.alloc(2**21),true),
    box('moov',Buffer.concat([track('soun'),track('text')]),true)]));
  assert.equal(await audioOnly(file), true);
  assert.ok(file.read < 300);
});
test('Video, even after an audio track, stays on the visual path', async () => {
  for (const tracks of [['vide','soun'],['soun','vide'],['vide'],['text']]) {
    assert.equal(await audioOnly(localFile(box('moov',Buffer.concat(tracks.map(track))))),false);
  }
});
test('Malformed lengths, nesting and excess boxes fail closed', async () => {
  for (const bytes of [Buffer.alloc(1),Buffer.from('000000016d6f6f76','hex'),
      Buffer.from('ffffffff6d6f6f76','hex'),box('moov',box('moov',track('soun'))),
      Buffer.concat([...Array(510).fill(box('free',Buffer.alloc(0))),box('moov',track('soun'))])]) {
    assert.equal(await audioOnly(localFile(bytes)),false);
  }
});

test('File playback, microphone, display capture and external audio have separate requirements', () => {
  const start = script.indexOf('function sourceIssue(');
  const stop = script.indexOf('const root', start);
  assert.ok(start >= 0 && stop > start);
  const window = {isSecureContext: true};
  const navigator = {};
  const issue = vm.runInNewContext(script.slice(start,stop) + '\nsourceIssue', {window,navigator});
  assert.equal(issue('bridge'), '');
  assert.match(issue('file'), /External/);
  window.AudioContext = window.AudioWorkletNode = function() {};
  assert.equal(issue('file'), '');
  assert.ok(issue('mic') && issue('share'));
  navigator.mediaDevices = {getUserMedia() {}};
  assert.equal(issue('mic'), '');
  assert.ok(issue('share'));
  navigator.mediaDevices.getDisplayMedia = function() {};
  assert.equal(issue('share'), '');
  window.isSecureContext = false;
  assert.ok(issue('mic'));
  assert.equal(issue('bridge'), '');
});
