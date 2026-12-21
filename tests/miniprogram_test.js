const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const root = path.resolve(__dirname,'../miniprogram')
// Page mocks use local transport; miniprogram_api_test.js covers WeChat authentication.
const configFile = path.join(root,'config.js')
require.cache[configFile] = {id:configFile,filename:configFile,loaded:true,
  exports:{BASE_URL:'http://127.0.0.1:8000',AUTH_MODE:'local'}}
const read = file => fs.readFileSync(path.join(root,file),'utf8').replace(/^\uFEFF/,'')
let config, component, app, privacyHandler, current, pending, lastRoute, keepAwake, listener
let now=10000, started=0
const requests=[]
const storage=new Map()
const played=[]
Date.now=()=>now
global.Page=value=>{config=value}
global.Component=value=>{component=value}
global.App=value=>{app=value}
global.getCurrentPages=()=>[current]
global.wx={
  getStorageSync:k=>storage.get(k),
  setStorageSync:(k,v)=>storage.set(k,structuredClone(v)),
  removeStorageSync:k=>storage.delete(k),
  onNeedPrivacyAuthorization:handler=>{privacyHandler=handler},
  requirePrivacyAuthorize:opts=>privacyHandler(r=>r.event==='agree'?opts.success(r):opts.fail(r)),
  authorize:opts=>{assert.equal(opts.scope,'scope.camera');opts.success()},
  createInnerAudioContext:()=>({stop(){},play(){played.push(this.src)},destroy(){}}),
  createCameraContext:()=>({onCameraFrame:fn=>{
    listener={callback:fn,active:false,start(){this.active=true},stop(){this.active=false}}
    return listener
  }}),
  setKeepScreenOn:opts=>{keepAwake=opts.keepScreenOn},
  redirectTo:opts=>{lastRoute=opts.url},
  request:opts=>{
    const url=new URL(opts.url)
    requests.push({opts,url})
    if(url.pathname.endsWith('/start')) {
      started++
      opts.success({statusCode:200,data:{session_id:'local-test'}})
    }else if(url.pathname.endsWith('/finish')){
      opts.success({statusCode:200,data:{exercise:'squat',repetitions:2,valid_frames:2,pose_coverage:1,
        form_summary:{repetitions_analyzed:2,average_score:72,notice:'reference score only'}}})
    }else{
      pending=opts
    }
    return {abort(){opts.fail({errMsg:'request:fail abort'})}}
  }
}
function mount(def){
  const obj={...def,data:structuredClone(def.data)}
  obj.setData=(changes,done)=>{
    for(const [key,value] of Object.entries(changes)){
      const route=key.split('.'), field=route.pop()
      route.reduce((data,part)=>data[part],obj.data)[field]=value
    }
    if(done)done()
  }
  return obj
}
function markup(file, handlers){
  const source=read(file)
  for(const [,src] of source.matchAll(/<include\s+src="([^"]+)"/g)){
    markup(path.join(path.dirname(file),src),handlers)
  }
  const tokens=/<(\/?)([\w-]+)((?:"[^"]*"|'[^']*'|[^'">])*)>/g
  const stack=[]
  for(const [tag,close,name,attrs] of source.matchAll(tokens)){
    if(close)assert.equal(stack.pop(),name,file+' '+tag)
    else if(!/\/\s*$/.test(attrs))stack.push(name)
    for(const [,method] of attrs.matchAll(/(?:^|\s)(?:bind|catch)[\w:-]+="(\w+)"/g)){
      assert.equal(typeof handlers[method],'function',file+': '+method)
    }
  }
  assert.deepEqual(stack,[],file)
}
function page(file){
  const modulePath=path.join(root,file+'.js')
  delete require.cache[require.resolve(modulePath)]
  require(modulePath)
  markup(file+'.wxml',config)
  return mount(config)
}
async function test(){
  const manifest=JSON.parse(read('app.json'))
  const demos=JSON.parse(read('../backend/data/demo_videos.json')).items
  const catalog=require(path.join(root,'lib/catalog.js')).items
  assert.deepEqual(demos.map(x=>x.url),catalog.map(x=>x.url))
  for(const p of manifest.pages){
    const settings=JSON.parse(read(p+'.json'))
    page(p)
    for(const src of Object.values(settings.usingComponents || {})){
      assert.equal(JSON.parse(read(src.slice(1)+'.json')).component,true)
    }
  }
  for(const tab of require(path.join(root,'lib/ui.js')).tabs){
    assert.ok(manifest.pages.includes('pages/'+tab.page+'/'+tab.page))
    assert.ok(fs.existsSync(path.join(root,'assets/design/'+tab.icon+'.png')))
  }
  for(const src of Object.values(manifest.usingComponents || {})){
    assert.equal(JSON.parse(read(src.slice(1)+'.json')).component,true)
  }
  require(path.join(root,'app.js'))
  app.onLaunch()
  require(path.join(root,'components/privacy/privacy.js'))
  markup('components/privacy/privacy.wxml',component.methods)
  const dialog=mount({...component,...component.methods})

  const routine=require(path.join(root,'lib/routine.js'))
  const plan=routine.begin({exercises:['squat','pull_up'],sets:2,target_repetitions:5,rest_seconds:10})
  const live=page('pages/live/live')
  live.selectComponent=id=>id==='#privacy'?dialog:null
  current=live
  live.onLoad({id:'squat',run:plan.runId,step:0})
  live.onShow()
  let enabling=live.enable()
  assert.equal(dialog.data.visible,true)
  dialog.decline()
  await enabling
  assert.equal(live.data.camera,false)
  enabling=live.enable()
  dialog.agree()
  await enabling
  assert.equal(live.data.camera,true)
  const cameraEvent=()=>({currentTarget:{dataset:{generation:live.data.generation}}})
  live.cameraReady(cameraEvent())
  const oldEvent=cameraEvent()
  live.switchCamera()
  live.cameraStop(oldEvent)
  assert.equal(live.data.position,'front')
  assert.equal(live.data.camera,true)
  live.cameraReady(cameraEvent())
  await live.start()
  assert.equal(started,1)
  assert.ok(keepAwake && listener.active)

  const frame={width:640,height:480,data:new ArrayBuffer(640*480*4)}
  listener.callback(frame)
  assert.equal(pending.data.byteLength,384*288*4)
  assert.equal(requests.at(-1).url.searchParams.get('reset'),'true')
  const frameReply=(extra={})=>pending.success({statusCode:200,data:{repetitions:2,phase:'完成一次',hint:'已识别姿态',...extra}})
  const n=requests.length
  now+=200
  listener.callback(frame)
  assert.equal(requests.length,n)
  frameReply({form:{spec_id:'squat',issues:[{code:'heel',text:'heel feedback'}],last_rep:{score:64}},
    cue:{code:'heel',text:'heel feedback'}})
  await live.pending
  assert.equal(live.data.repetitions,2)
  assert.equal(live.data.form.last_rep.score,64)
  assert.equal(live.data.formText,'heel feedback')
  assert.equal(live.data.cue,'heel feedback')
  assert.deepEqual(played,[],'Missing voice assets must not be requested')
  now+=200;listener.callback(frame)
  frameReply({form:{spec_id:'squat',issues:[{code:'depth',text:'depth feedback'}]},cue:{code:'range',text:'depth feedback'}})
  await live.pending
  assert.deepEqual(played,['/assets/voice/range.m4a'])
  now+=200;listener.callback(frame)
  frameReply({form:{spec_id:'squat',pose_hint:'pose not available',score:null,issues:[]}})
  await live.pending
  assert.equal(live.data.formText,'pose not available')
  assert.equal(live.data.cue,'','Old correction must disappear when pose is unavailable')
  live.onHide()
  assert.equal(live.data.form,null)
  assert.equal(live.data.camera,false)
  assert.equal(listener.active,false)
  assert.equal(keepAwake,false)
  live.onShow()
  live.mountCamera('front')
  live.cameraReady(cameraEvent())
  await live.start()
  assert.equal(started,1)
  live.rotate()
  now+=200
  listener.callback(frame)
  assert.equal(requests.at(-1).url.searchParams.get('rotation'),'90')
  assert.equal(requests.at(-1).url.searchParams.get('reset'),'true')
  const finish=live.finish()
  frameReply()
  await finish
  live.onUnload()
  assert.equal(lastRoute,'/pages/live/live?id=squat&run='+plan.runId+'&step=1&auto=1')

  const review=page('pages/review/review')
  review.onLoad({origin:'live'})
  assert.equal(review.data.summary.repetitions,2)
  assert.equal(review.data.summary.form_summary.average_score,72)
  review.again()
  const next=routine.step(routine.get())
  assert.equal(next.group,2)
  assert.equal(next.readyAt,now+10000)
  assert.equal(lastRoute,routine.url(next))
  assert.equal(routine.advance(next,{exercise:'squat',valid_frames:0}),null)
  assert.equal(routine.advance(plan,{exercise:'squat',valid_frames:1}),null)
  routine.skipRest()
  assert.equal(routine.step(routine.get()).readyAt,0)
  routine.advance(next,{exercise:'squat',valid_frames:2})
  assert.equal(routine.step(routine.get()).exercise,'pull_up')
  console.log('Mini Program page wiring and simulated privacy, camera, pause/resume, review and plan: OK')
}
test().catch(error=>{console.error(error);process.exitCode=1})
