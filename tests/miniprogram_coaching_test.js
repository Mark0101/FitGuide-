const assert=require('node:assert/strict')
const path=require('node:path')
const fs=require('node:fs')
const root=path.resolve(__dirname,'../miniprogram')
const cfg=path.join(root,'config.js')
require.cache[cfg]={id:cfg,filename:cfg,loaded:true,exports:{BASE_URL:'http://127.0.0.1:8000',AUTH_MODE:'local'}}
let definition,component,reply,now=10000,delay=0,plays=0,stops=0,route='',requestCount=0,uploadCount=0,lastUpload,failRequest=false
let holdRequest=false,heldRequest,timerId=0
const timers=new Map()
global.setTimeout=(fn,ms)=>{const id=++timerId;timers.set(id,{fn,ms});return id}
global.clearTimeout=id=>timers.delete(id)
const storage=new Map(),seeks=[]
Date.now=()=>now
global.Page=x=>definition=x
global.Component=x=>component=x
global.wx={
  getStorageSync:k=>storage.get(k),setStorageSync:(k,v)=>storage.set(k,v),
  createInnerAudioContext:()=>({play(){plays++},stop(){stops++},destroy(){}}),
  createVideoContext:()=>({seek(t){seeks.push(t)},play(){plays++},pause(){stops++}}),
  pageScrollTo(){},setKeepScreenOn(){},
  navigateTo:o=>route=o.url,redirectTo:o=>route=o.url,
  request(o){requestCount++;now+=delay;if(holdRequest)heldRequest=o;else if(failRequest)o.fail({errMsg:'request:fail timeout'});else o.success({statusCode:200,data:reply});return {abort(){}}},
  uploadFile(o){uploadCount++;lastUpload=o;o.success({statusCode:200,data:reply});return {abort(){},onProgressUpdate(){}}}
}
function mount(file){delete require.cache[require.resolve(path.join(root,file))];require(path.join(root,file))
  const p={...definition,data:structuredClone(definition.data)}
  p.setData=(v,done)=>{Object.assign(p.data,v);if(done)done()};return p}
async function run(){
  const live=mount('pages/live/live.js');live.onLoad({id:'bench_press'})
  live.setData({running:true,sid:'live-test',ready:true});live.startedAt=1000;live.listener={stop(){}}
  const frame={width:64,height:64,data:new ArrayBuffer(64*64*4)}
  const response=()=>({detected:true,repetitions:1,phase:'动作进行中',hint:'已识别姿态',view:'正向',
    form:{status:'attention',message:'请按提示调整',angle:100,issues:[{code:'arms',title:'双臂同步需复核',text:'请检查双臂同步'}]},
    cue:{code:'arms',text:'请检查双臂同步'}})
  reply=response();await live.frame(frame)
  assert.equal(live.data.formTitle,'双臂同步需复核');assert.equal(live.data.cue,'请检查双臂同步');assert.equal(plays,1)
  now+=200;reply={detected:false,repetitions:1,phase:'等待入镜',hint:'被遮挡',form:{status:'unobservable',angle:null,issues:[],message:'暂缓纠正'}}
  await live.frame(frame);assert.equal(live.data.cue,'');assert.equal(live.data.angleText,'');assert.ok(stops)
  now+=200;delay=1600;reply=response();await live.frame(frame)
  assert.ok(live.data.formTitle.includes('延迟'));assert.equal(live.data.cue,'');assert.equal(plays,1)
  now+=200;delay=0;failRequest=true;await live.frame(frame)
  assert.equal(live.data.cue,'');assert.equal(live.data.form,null);assert.ok(live.data.formTitle.includes('暂缓'))
  failRequest=false;now+=200;reply=response();await live.frame(frame)
  const expiry=live.freshTimer
  now+=200;holdRequest=true;const pendingFrame=live.frame(frame)
  assert.equal(live.freshTimer,expiry,'a new request cannot extend the life of previous advice')
  now+=1600;timers.get(expiry).fn()
  assert.equal(live.data.form,null);assert.equal(live.data.cue,'')
  heldRequest.success({statusCode:200,data:response()});await pendingFrame
  assert.ok(live.data.formTitle.includes('延迟'))
  holdRequest=false;let finishes=0;live.finish=()=>{finishes++}
  live.setData({plan:{target:1}})
  now+=200;reply=response();reply.form.attempts_assessed=0;await live.frame(frame)
  assert.equal(finishes,0,'a count without an observed complete return cannot end the set')
  now+=200;reply.form.attempts_assessed=1;await live.frame(frame)
  assert.equal(finishes,1)
  now+=200;await live.frame(frame);assert.equal(finishes,1,'end-of-set trigger must be single fire')
  live.pause();assert.equal(live.data.form,null);live.onUnload()
  const upload=mount('pages/upload/upload.js');upload.onLoad({id:'squat',mode:'local'})
  assert.equal(upload.data.items.length,5);assert.equal(upload.data.exercise.maxVideoSeconds,90)
  const report={complete_attempts:1,review_attempts:1,uncertain_attempts:0,attempts:[{index:1,start_seconds:1,end_seconds:3,checks:[],issues:[]}],notice:'规则试用版'}
  reply={detected:true,session_id:'review-test',coaching:report,quality:{findings:[]},exercise:'squat',analysis_mode:'local'}
  upload.setData({file:{path:'local.mp4',type:'video',duration:5}})
  await upload.analyze();assert.equal(uploadCount,1);assert.ok(lastUpload.url.endsWith('/api/analyze/video-review'));assert.equal(lastUpload.name,'video')
  upload.playSegment({detail:{start:1,end:3}});assert.equal(seeks.length,0)
  upload.videoReady();assert.deepEqual(seeks,[.6]);upload.playbackUpdate({detail:{currentTime:3.4}});assert.equal(upload.segmentEnd,null)
  await upload.save();assert.equal(storage.get('fitguide.lastReview').coaching.complete_attempts,1);assert.ok(route.includes('review'))
  upload.onLoad({id:'overhead_press'});assert.equal(upload.data.mode,'cloud');assert.equal(upload.data.items.length,3)
  upload.setData({file:{path:'short.mp4',type:'video',duration:8}});await upload.analyze();assert.ok(lastUpload.url.endsWith('/api/analyze/video'))
  const previous=upload.data.mode;upload.setData({busy:true});upload.switchMode({currentTarget:{dataset:{mode:'local'}}});assert.equal(upload.data.mode,previous)
  require(path.join(root,'components/coaching-report/coaching-report.js'))
  const cmp={data:{},setData(v){Object.assign(this.data,v)},triggerEvent(name,detail){this.event={name,detail}}}
  component.observers.report.call(cmp,report);assert.equal(cmp.data.view.attempts[0].time,'00:01 – 00:03')
  component.methods.play.call(cmp,{currentTarget:{dataset:{start:1,end:3}}});assert.deepEqual(cmp.event,{name:'replay',detail:{start:1,end:3}})
  const xml=fs.readFileSync(path.join(root,'components/coaching-report/coaching-report.wxml'),'utf8')
  assert.ok(xml.includes('wx:for-item="attempt"'));assert.ok(xml.includes('bindtap="play"'))
  console.log('Live corrections, invisible/stale suppression, audio, original upload + local review, replay and save: OK')
}
run().catch(e=>{console.error(e);process.exitCode=1})
