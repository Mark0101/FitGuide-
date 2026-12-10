const key='fitguide.activeRoutine'
const readiness=require('./readiness')
function get(){return wx.getStorageSync(key) || null}
function step(run){
  if(!run || run.index>=run.exercises.length*run.sets)return null
  return {runId:run.id,index:run.index,exercise:run.exercises[Math.floor(run.index/run.sets)],
    group:run.index%run.sets+1,sets:run.sets,target:run.target_repetitions,readyAt:run.readyAt,
    readinessLabel:run.readinessLabel||'',readinessNote:run.readinessNote||''}
}
function begin(plan,level='normal'){
  const session=readiness.derive(plan,level)
  if(!session)return null
  const run={...session,id:Date.now().toString(36)+Math.random().toString(36).slice(2,8),index:0,readyAt:0}
  wx.setStorageSync(key,run)
  return step(run)
}
function advance(current,summary){
  const run=get(), active=step(run)
  if(!active || !current || active.runId!==current.runId || active.index!==current.index ||
      active.exercise!==summary.exercise || !summary.valid_frames ||
      (summary.coaching && !(summary.coaching.assessed_attempts===undefined?summary.coaching.complete_attempts:summary.coaching.assessed_attempts)))return null
  run.index++
  run.readyAt=Date.now()+run.rest_seconds*1000
  wx.setStorageSync(key,run)
  return {finished:!step(run),runId:run.id,nextIndex:run.index,group:active.group,sets:active.sets,target:active.target}
}
function skipRest(){
  const run=get()
  if(!step(run))return
  run.readyAt=0
  wx.setStorageSync(key,run)
}
function url(s){return '/pages/live/live?id='+s.exercise+'&run='+s.runId+'&step='+s.index}
function end(){wx.removeStorageSync(key)}
module.exports={get,step,begin,advance,skipRest,url,end}
