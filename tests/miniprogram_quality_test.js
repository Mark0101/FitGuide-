const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const root = path.resolve(__dirname, '../miniprogram')
let definition, route
const storage = new Map()
global.Page = value => { definition = value }
global.getCurrentPages=()=>[]
// This test verifies media/analysis guards; transition timing is covered separately.
const timeout=global.setTimeout
global.setTimeout=fn=>{fn();return 1}
global.wx = {getStorageSync:k=>storage.get(k), redirectTo:o=>{route=o.url},navigateTo:o=>{route=o.url}}
function mount(file) {
  delete require.cache[require.resolve(path.join(root,file))]
  require(path.join(root,file))
  const page={...definition,data:structuredClone(definition.data)}
  page.setData=values=>Object.assign(page.data,values)
  return page
}
const upload=mount('pages/upload/upload.js')
assert.deepEqual(upload.data.items.map(x=>x.id),['squat','barbell_row','overhead_press'])
upload.onLoad({id:'barbell_row'})
assert.equal(upload.data.exercise.id,'barbell_row')
upload.onLoad({id:'overhead_press'})
assert.equal(upload.data.exercise.id,'overhead_press')
assert.equal(upload.data.exercise.videoOnly,true)
assert.equal(upload.data.exercise.maxVideoSeconds,10)
assert.equal(upload.data.error,'')
upload.chooseAction({detail:{id:'overhead_press'}})
assert.equal(route,'/pages/upload/upload?id=overhead_press')
upload.data.file={type:'image',path:'unused.jpg'}
upload.analyze()
assert.ok(upload.data.error.includes('短视频'))
upload.data.file={type:'video',path:'unused.mp4',duration:11}
upload.analyze()
assert.ok(upload.data.error.includes('10 秒'))
upload.onLoad({id:'deadlift'})
assert.ok(upload.data.error.includes('暂未支持'))
assert.equal(upload.data.index,0)
const summary={exercise:'barbell_row',exercise_name:'杠铃划船',repetitions:null,
  quality:{findings:[{code:'Lumbar',status:'uncertain'}]}}
storage.set('fitguide.lastReview',summary)
const review=mount('pages/review/review.js')
review.onLoad({})
assert.deepEqual(review.data.summary,summary)
review.again()
assert.equal(route,'/pages/upload/upload?id=barbell_row')
for(const file of ['pages/upload/upload.wxml','pages/review/review.wxml']) {
  assert.ok(fs.readFileSync(path.join(root,file),'utf8').includes('quality.findings'))
}
console.log('Three quality actions, video-only OHP, duration guards, saved review and retry: OK')
global.setTimeout=timeout
