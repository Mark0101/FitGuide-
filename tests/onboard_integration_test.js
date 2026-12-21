const assert=require('node:assert/strict')
const path=require('node:path')
const root=path.resolve(__dirname,'../miniprogram')
const storage=new Map(), requests=[]
let definition, route, resolvePlan, rejectPlan
global.Page=value=>{definition=value}
global.getCurrentPages=()=>[]
global.wx={getStorageSync:k=>storage.get(k),setStorageSync:(k,v)=>storage.set(k,structuredClone(v)),removeStorageSync:k=>storage.delete(k),redirectTo:o=>{route=o.url},reLaunch:o=>{route=o.url},navigateTo:o=>{route=o.url}}
const model=require(path.join(root,'utils/plan_model'))
const onboard=require(path.join(root,'lib/onboarding'))
const features=require(path.join(root,'lib/features'))
const api=path.join(root,'lib/api.js')
require.cache[api]={id:api,filename:api,loaded:true,exports:{call:(url,options)=>{
  requests.push({url,options})
  return new Promise((resolve,reject)=>{resolvePlan=resolve;rejectPlan=reject})
}}}
function page(name){
  require(path.join(root,'pages/'+name+'/'+name+'.js'))
  const instance={...definition,data:structuredClone(definition.data)}
  instance.setData=changes=>Object.assign(instance.data,changes)
  return instance
}
function input(p,field,value){p.edit({currentTarget:{dataset:{field}},detail:{value}})}
async function test(){
  assert.equal(onboard.entry(),'/pages/level/level')
  const p=page('onboard')
  input(p,'name','Demo');input(p,'age','20');input(p,'height','170');input(p,'weight','65')
  input(p,'age','16')
  assert.equal(p.data.height,'');assert.equal(p.data.weight,'')
  p.submit()
  await new Promise(r=>setTimeout(r,240))
  assert.deepEqual(storage.get('fitguide.profile.v1'),{version:1,name:'Demo',age:16})
  assert.equal(storage.has('fitguide.planDraft.v1'),false)
  assert.equal(route,'/pages/home/home?entrance=signup')
  const youth=model.buildPlan('ignored','ignored',16)
  for(const k of ['bmi','bmi_class','target','plan'])assert.equal(youth[k],null)
  for(const age of [NaN,Infinity,17.5,9,101,''])assert.throws(()=>model.buildPlan(170,65,age))
  const adult=model.buildPlan(170,65,20)
  onboard.save(adult)
  assert.equal(onboard.entry(),'/pages/level/level')
  assert.equal(onboard.afterLevel(),'/pages/home/home?entrance=level')
  assert.ok(onboard.draft().exercises.length)
  assert.ok(onboard.draft().exercises.every(id=>require(path.join(root,'lib/catalog')).items.some(x=>x.id===id)))
  const plan=page('plan')
  const loading=plan.onLoad()
  resolvePlan({name:'server plan',exercises:['pull_up'],target_repetitions:2,sets:1,rest_seconds:30})
  await loading
  assert.equal(plan.data.name,'推荐训练草稿')
  assert.equal(plan.data.saved,false)
  assert.equal(plan.data.draftApplied,true)
  assert.equal(storage.has('fitguide.planDraft.v1'),false)
  assert.equal(requests.length,1)
  assert.equal(requests[0].options,undefined) // No PUT or training start before confirmation.
  onboard.save(adult)
  const offline=page('plan'), task=offline.onLoad()
  rejectPlan(new Error('offline'));await task
  assert.equal(offline.data.name,'推荐训练草稿');assert.equal(offline.data.busy,false)
  storage.set('fitguide.planDraft.v1',{...plan.data,exercises:['missing']})
  assert.equal(onboard.draft(),null)
  features.onboarding=false
  storage.delete('fitguide.profile.v1')
  assert.equal(onboard.entry(),'/pages/home/home')
  assert.equal(onboard.draft(),null)
  features.onboarding=true
  assert.equal(onboard.afterLevel(),'/pages/onboard/onboard')
  console.log('Onboarding age gate, storage, mapped draft, delayed server load, offline fallback and feature switch: OK')
}
test().catch(e=>{console.error(e);process.exitCode=1})
