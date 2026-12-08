const features = require('./features')
const {items} = require('./catalog')
const profileKey='fitguide.profile.v1', draftKey='fitguide.planDraft.v1'
function saved(){const p=wx.getStorageSync(profileKey);return !!(p && p.version===1 && Number.isInteger(p.age) && p.age>=10 && p.age<=100)}
function entry(){return features.onboarding && !saved()?'/pages/onboard/onboard':'/pages/equipment/equipment'}
function save(result){
  wx.setStorageSync(profileKey,{version:1,age:result.profile.age,...(result.profile.age>=18?{height_cm:result.profile.height_cm,weight_kg:result.profile.weight_kg}:{})})
  // Suggestions never start a session or overwrite the saved server plan automatically.
  if(result.plan){
    const names=new Map(items.map(x=>[x.name,x.id]))
    const exercises=(result.exercises||[]).map(x=>names.get(x.name)).filter(Boolean)
    wx.setStorageSync(draftKey,{name:'推荐训练草稿',exercises,target_repetitions:result.plan.reps[0],sets:result.plan.sets_per_exercise,rest_seconds:result.plan.rest_seconds})
  }else wx.removeStorageSync(draftKey)
}
function draft(){
  if(!features.onboarding)return null
  const p=wx.getStorageSync(draftKey)
  if(!p)return null
  const valid=typeof p.name==='string' && Array.isArray(p.exercises) && p.exercises.every(id=>items.some(x=>x.id===id)) &&
    Number.isInteger(p.target_repetitions) && p.target_repetitions>=1 && p.target_repetitions<=50 &&
    Number.isInteger(p.sets) && p.sets>=1 && p.sets<=12 && Number.isInteger(p.rest_seconds) && p.rest_seconds>=0 && p.rest_seconds<=600
  if(!valid){consumed();return null}
  return {name:p.name,exercises:p.exercises,target_repetitions:p.target_repetitions,sets:p.sets,rest_seconds:p.rest_seconds}
}
function consumed(){wx.removeStorageSync(draftKey)}
module.exports={saved,entry,save,draft,consumed}
