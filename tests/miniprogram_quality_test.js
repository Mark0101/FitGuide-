const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const root = path.resolve(__dirname, '../miniprogram')
let definition, route
const storage = new Map()
global.Page = value => { definition = value }
global.wx = {getStorageSync:k=>storage.get(k), redirectTo:o=>{route=o.url}}
function mount(file) {
  delete require.cache[require.resolve(path.join(root,file))]
  require(path.join(root,file))
  const page={...definition,data:structuredClone(definition.data)}
  page.setData=values=>Object.assign(page.data,values)
  return page
}
const upload=mount('pages/upload/upload.js')
assert.deepEqual(upload.data.items.map(x=>x.id),['squat','barbell_row'])
upload.onLoad({id:'barbell_row'})
assert.equal(upload.data.exercise.id,'barbell_row')
upload.onLoad({id:'overhead_press'})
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
console.log('Quality exercise selection, unsupported actions, saved review and retry: OK')
