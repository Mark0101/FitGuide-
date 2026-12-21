const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const root=path.resolve(__dirname,'../miniprogram')
// UI mocks use local transport; miniprogram_api_test.js covers WeChat authentication.
const configFile=path.join(root,'config.js')
require.cache[configFile]={id:configFile,filename:configFile,loaded:true,
  exports:{BASE_URL:'http://127.0.0.1:8000',AUTH_MODE:'local'}}
const storage=new Map()
let definition,lastRoute='',back=0,toasts=0,events=[]
let rows=[]
global.Page=value=>{definition=value}
global.Component=value=>{definition=value}
global.wx={
  getStorageSync:key=>storage.get(key),setStorageSync:(key,value)=>storage.set(key,value),
  removeStorageSync:key=>storage.delete(key),
  navigateTo:opts=>{lastRoute=opts.url},redirectTo:opts=>{lastRoute=opts.url},
  reLaunch:opts=>{lastRoute=opts.url},navigateBack:()=>{back++},showToast:()=>{toasts++},
  getWindowInfo:()=>({statusBarHeight:24}),getMenuButtonBoundingClientRect:()=>({top:28,height:32}),
  request:opts=>{opts.success({statusCode:200,data:opts.url.endsWith('/api/sessions')?rows:{configured:false}});return{abort(){}}}
}
function mount(file){
  const resolved=path.join(root,file+'.js')
  delete require.cache[require.resolve(resolved)]
  require(resolved)
  const props=Object.fromEntries(Object.entries(definition.properties||{}).map(([key,value])=>[key,value.value]))
  const instance={...definition,...definition.methods,data:structuredClone({...props,...definition.data})}
  instance.setData=(changes,done)=>{
    for(const [key,value] of Object.entries(changes)){
      const parts=key.split('.'),last=parts.pop()
      parts.reduce((object,part)=>object[part],instance.data)[last]=value
    }
    if(done)done()
  }
  instance.triggerEvent=name=>events.push(name)
  return instance
}
const event=value=>({currentTarget:{dataset:value}})
async function test(){
  const nav=mount('components/navigation/navigation')
  assert.deepEqual(nav.data.tabs.map(x=>x.text),['开始训练','视频评价','健身历史','个人信息'])
  nav.setData({selected:2,locked:true})
  nav.switchPage(event({index:1}));assert.equal(toasts,1);assert.equal(lastRoute,'')
  nav.switchPage(event({index:2}));assert.equal(toasts,1)
  nav.setData({locked:false})
  nav.switchPage(event({index:1}));assert.equal(lastRoute,'/pages/home/home?tab=1')
  nav.switchPage(event({index:3}));assert.equal(lastRoute,'/pages/home/home?tab=3')
  const header=mount('components/page-header/page-header')
  definition.lifetimes.attached.call(header)
  assert.equal(header.data.top,24);assert.ok(header.data.barHeight>=44)
  const welcome=mount('pages/index/index');welcome.onLoad();welcome.start()
  assert.equal(lastRoute,'/pages/level/level')
  storage.set('fitguide.profile.v1',{version:1,age:20})
  welcome.start()
  assert.equal(lastRoute,'/pages/level/level')
  const train=mount('pages/train/train');train.onLoad({id:'bench_press'})
  assert.equal(train.data.exercise.id,'bench_press')
  train.open(event({id:'pull_up'}));assert.equal(train.data.detail.id,'pull_up')
  train.start();assert.equal(lastRoute,'/pages/live/live?id=pull_up');assert.equal(train.data.detail,null)
  train.pick({detail:{current:3}});assert.equal(train.data.exercise.id,'dumbbell_lateral_raise')
  const upload=mount('pages/upload/upload');upload.onLoad({})
  upload.pick({detail:{current:1}});assert.equal(upload.data.exercise.id,'barbell_row')
  upload.setData({busy:true});upload.pick({detail:{current:0}});assert.equal(upload.data.exercise.id,'barbell_row')
  const result={quality:{notice:'已有评价'}}
  upload.setData({busy:false,result});upload.pick({detail:{current:1}});assert.equal(upload.data.result,result)
  upload.setData({busy:false});upload.open(event({id:'squat'}));assert.equal(upload.data.detail.id,'squat');upload.close()
  const equipment=mount('pages/equipment/equipment')
  equipment.toggle(event({name:'杠铃'}));equipment.toggle(event({name:'深蹲架'}))
  assert.equal(equipment.data.selectedText,'杠铃 + 深蹲架')
  assert.ok(equipment.data.recommended.some(item=>item.id==='squat'))
  assert.ok(equipment.data.choices.filter(item=>item.active).every(item=>item.art))
  equipment.recommend();assert.equal(equipment.data.expanded,true)
  equipment.setData({busy:true});equipment.toggle(event({name:'哑铃'}));assert.equal(equipment.data.selected.length,2)
  equipment.setData({busy:false,fromPlan:true});equipment.use();assert.equal(back,1)
  assert.deepEqual(require(path.join(root,'lib/equipment')).takeSelection(),['杠铃','深蹲架'])
  rows=[
    {exercise:'squat',session_id:'train',created_at:1780000000,source:'live',repetitions:12,duration_seconds:42,pose_coverage:.92,feedback_summary:[{code:'tempo',text:'放慢回程，保持控制',count:2}]},
    {exercise:'barbell_row',session_id:'quality',created_at:1780000001,source:'video',repetitions:null,quality:{findings:[{code:'Lumbar',title:'证据不足',timestamps:[]}]}}
  ]
  const logs=mount('pages/logs/logs');await logs.load()
  logs.setData({selectedRecord:logs.data.records[0]});assert.equal(logs.data.selectedRecord.coverage,92)
  assert.equal(logs.data.selectedRecord.repetitions,12)
  logs.again();assert.equal(lastRoute,'/pages/detail/detail?id=squat')
  logs.setData({selectedRecord:logs.data.records[1]});assert.equal(logs.data.selectedRecord.repetitions,null)
  logs.again();assert.equal(lastRoute,'/pages/upload/upload?id=barbell_row')
  const sheet=mount('components/card-sheet/card-sheet')
  sheet.setData({open:true});sheet.syncOpen(true)
  await new Promise(resolve=>setTimeout(resolve,260))
  sheet.touchStart({touches:[{clientY:20}]});sheet.touchEnd({changedTouches:[{clientY:100}]})
  assert.deepEqual(events,[])
  await new Promise(resolve=>setTimeout(resolve,240))
  assert.deepEqual(events,['close'])
  const {items,qualityItems}=require(path.join(root,'lib/catalog'))
  assert.equal(items.length,5);assert.equal(qualityItems.length,3)
  for(const item of [...items,...qualityItems]){
    assert.ok(fs.existsSync(path.join(root,item.art)))
    assert.equal(fs.readFileSync(path.join(root,item.art)).subarray(1,4).toString(),'PNG')
  }
  console.log('V2 navigation guards, welcome, swipe selection, equipment handoff and record sheets: OK')
}
test().catch(error=>{console.error(error);process.exitCode=1})
