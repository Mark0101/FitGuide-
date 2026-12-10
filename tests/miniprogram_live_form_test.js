// The live page must surface the spec-driven judge (backend/form_engine.py)
// next to the existing rule coach, without letting two corrections speak at once.
const assert = require('node:assert/strict')
const path = require('node:path')

const root = path.resolve(__dirname, '../miniprogram')
const storage = new Map()
const requests = []
let config = null
let played = []

global.Page = value => { config = value }
global.wx = {
  getStorageSync: key => storage.get(key),
  setStorageSync: (key, value) => storage.set(key, value),
  getWindowInfo: () => ({ windowWidth: 375, windowHeight: 812, statusBarHeight: 24, pixelRatio: 1 }),
  createInnerAudioContext: () => ({
    src: '', stop() { played.push('stop') }, play() { played.push(this.src) }, destroy() {},
  }),
  setKeepScreenOn() {},
  createCameraContext: () => ({
    onCameraFrame(cb) { return { cb, start() {}, stop() {} } },
  }),
  request(options) {
    requests.push(options.url)
    const body = /auth\/wechat/.test(options.url) ? { token: 'tok' }
      : /session\/start/.test(options.url) ? { session_id: 'sid-1' }
        : global.__frameReply
    Promise.resolve().then(() => options.success({ statusCode: 200, data: body }))
    return { abort() {} }
  },
  login(options) { Promise.resolve().then(() => options.success({ code: 'wx-code' })) },
}

require(path.join(root, 'pages/live/live.js'))
const live = { ...config, data: structuredClone(config.data) }
live.setData = (data, done) => { Object.assign(live.data, data); if (done) done() }
live.selectComponent = () => null
live.onLoad({ id: 'squat' })
live.setData({ camera: true, ready: true })

const frame = { width: 640, height: 480, data: new ArrayBuffer(640 * 480 * 4) }

async function send(reply) {
  global.__frameReply = reply
  live.lastSent = 0
  await live.frame(frame)
}

function detail(overrides) {
  return Object.assign({
    spec: 'squat', spec_version: 1, score: 62, level: 'bad', issues: [],
    phase: 0.8, phase_name: '接近底部', view: '侧向', pose_hint: null, active: [],
  }, overrides)
}

async function main() {
  await live.start()
  assert.equal(live.data.sid, 'sid-1')
  assert.equal(live.data.running, true)

  // 1. A scored frame with one fault: score chip, issue count and the cue text.
  played = []
  await send({
    detected: true, repetitions: 3, phase: '下蹲', hint: '已识别姿态', view: '侧向',
    form: { status: 'observing', message: '正在检查动作', issues: [], phase_label: '控制下蹲', progress: 0.5, angle: 120 },
    form_detail: detail({ issues: [{ code: 'heel', text: '脚跟别离地，重心压住全脚掌', priority: 2, severity: 'warn', severity_score: 2 }] }),
    form_cue: { code: 'heel', text: '脚跟别离地，重心压住全脚掌' },
  })
  assert.equal(live.data.detailScore, 62)
  assert.equal(live.data.detailLevel, 'bad')
  assert.equal(live.data.detailIssues.length, 1)
  assert.equal(live.data.cue, '脚跟别离地，重心压住全脚掌')
  // "heel" has no recorded clip, so nothing may be played for it.
  assert.deepEqual(played.filter(p => p !== 'stop'), [])

  // 2. Two judges speaking on the same frame: the spec-driven one wins.
  await send({
    detected: true, repetitions: 3, phase: '下蹲', hint: '', view: '侧向',
    form: { status: 'attention', message: '', issues: [{ code: 'range', title: '幅度差一点', text: '再往下蹲一点，蹲到大腿接近水平' }], phase_label: '控制下蹲', progress: 0.5, angle: 120 },
    form_detail: detail({ score: 90, level: 'good', issues: [{ code: 'depth', text: '再蹲低一点，髋要低于膝', priority: 1, severity: 'warn', severity_score: 2 }] }),
    form_cue: { code: 'range', text: '再蹲低一点，髋要低于膝' },
  })
  assert.equal(live.data.cue, '再蹲低一点，髋要低于膝')
  assert.ok(played.includes('/assets/voice/range.wav'), '已录制的纠正码才播语音')

  // 3. A finished rep shows a one-off banner that later expires.
  await send({
    detected: true, repetitions: 4, phase: '起身', hint: '', view: '侧向',
    form: { status: 'ready', message: '起始姿势已确认', issues: [], phase_label: '起身站立', progress: 0.1, angle: 160 },
    form_detail: detail({ score: 88, level: 'good', rep: { index: 4, score: 88, level: 'good', issues: [], duration: 2.4, checks: {} } }),
  })
  assert.equal(live.data.repResult.score, 88)
  assert.equal(live.data.detailIssues.length, 0)

  // 4. An action without a spec keeps the old behaviour untouched.
  await send({
    detected: true, repetitions: 5, phase: '硬拉', hint: '', view: '侧向',
    form: { status: 'attention', message: '', issues: [{ code: 'tempo', title: '放得太快了', text: '慢一点放下来，数两秒再到底' }], phase_label: '下放还原', progress: 0.4, angle: 140 },
    form_detail: null, form_cue: null, cue: { code: 'tempo', text: '慢一点放下来，数两秒再到底' },
  })
  assert.equal(live.data.detail, null)
  assert.equal(live.data.detailScore, null)
  assert.equal(live.data.cue, '慢一点放下来，数两秒再到底')

  // 5. A stale reply must drop the panel instead of freezing it on screen.
  await send({
    detected: true, repetitions: 5, phase: '', hint: '', view: '侧向',
    form: { status: 'ready', message: '', issues: [], phase_label: '', progress: 0, angle: 160 },
    form_detail: detail({ score: 70, level: 'warn' }),
  })
  assert.ok(live.data.detailScore !== null)
  live.clearFeedback('等待新画面，暂缓实时纠正')
  assert.equal(live.data.detail, null)
  assert.equal(live.data.detailScore, null)
  assert.equal(live.data.detailIssues.length, 0)
  assert.equal(live.data.repResult, null)

  console.log('live form-detail tests passed')
  // The page keeps a 1 s training clock alive while running; do not wait on it.
  process.exit(0)
}

main().catch(error => { console.error(error); process.exit(1) })
