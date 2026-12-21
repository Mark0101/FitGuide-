const key='fitguide.activeRoutine'
function get(){return wx.getStorageSync(key) || null}
function step(run){
  if(!run || run.index>=run.exercises.length*run.sets)return null
  return {runId:run.id,index:run.index,exercise:run.exercises[Math.floor(run.index/run.sets)],
    group:run.index%run.sets+1,sets:run.sets,target:run.target_repetitions,readyAt:run.readyAt}
}
function begin(plan){
  const run={...plan,id:Date.now().toString(36)+Math.random().toString(36).slice(2,8),index:0,readyAt:0}
  wx.setStorageSync(key,run)
  return step(run)
}
function advance(current,summary){
  const run=get(), active=step(run)
  if(!active || !current || active.runId!==current.runId || active.index!==current.index ||
      active.exercise!==summary.exercise || !summary.valid_frames)return null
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
function guideUrl(s){return '/pages/detail/detail?id='+s.exercise+'&run='+s.runId+'&step='+s.index}
module.exports={get,step,begin,advance,skipRest,url,guideUrl,end}
