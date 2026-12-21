const features=require('./features'),{items}=require('./catalog'),model=require('../utils/plan_model')
const profileKey='fitguide.profile.v1',draftKey='fitguide.planDraft.v1',levelKey='fitguide.trainingLevel.v1'
const levels=[{name:'Noob',color:'#b1cd50',ink:'#253c00'},{name:'Pro',color:'#ffc13e',ink:'#4e2f00'},{name:'Master',color:'#fd6958',ink:'#561806'}]
function profile(){return wx.getStorageSync(profileKey)||{}}
function saved(){const p=profile();return !!(p.version===1 && typeof p.name==='string' && p.name.trim() && Number.isInteger(p.age) && p.age>=10 && p.age<=100 && (p.age<18 || p.height_cm>=100 && p.height_cm<=250 && p.weight_kg>=30 && p.weight_kg<=300))}
function level(){const n=Number(wx.getStorageSync(levelKey));return Number.isInteger(n)&&n>=0&&n<=2?n:0}
function setLevel(n){if(Number.isInteger(n)&&n>=0&&n<=2)wx.setStorageSync(levelKey,n)}
function entry(){return features.onboarding?'/pages/level/level':'/pages/home/home'}
function afterLevel(){return saved()?'/pages/home/home?entrance=level':'/pages/onboard/onboard'}
function save(result,name){const old=profile();wx.setStorageSync(profileKey,{version:1,name:(name===undefined?old.name||'':name).trim(),age:result.profile.age,...(result.profile.age>=18?{height_cm:result.profile.height_cm,weight_kg:result.profile.weight_kg}:{})});if(result.plan){const names=new Map(items.map(x=>[x.name,x.id]));wx.setStorageSync(draftKey,{name:'推荐训练草稿',exercises:(result.exercises||[]).map(x=>names.get(x.name)).filter(Boolean),target_repetitions:result.plan.reps[0],sets:result.plan.sets_per_exercise,rest_seconds:result.plan.rest_seconds})}else wx.removeStorageSync(draftKey)}
function recommendation(){if(!features.onboarding)return null;const p=profile();if(!saved()||p.age<18)return null;const r=model.buildPlan(p.height_cm,p.weight_kg,p.age);const cap=[2,3,3][level()];return {target_repetitions:r.plan.reps[0],sets:Math.min(r.plan.sets_per_exercise,cap),rest_seconds:r.plan.rest_seconds,notice:'依据资料与等级生成的可修改草稿。'}}
function draft(){if(!features.onboarding)return null;const p=wx.getStorageSync(draftKey);if(!p)return null;const valid=typeof p.name==='string'&&Array.isArray(p.exercises)&&p.exercises.every(id=>items.some(x=>x.id===id))&&Number.isInteger(p.target_repetitions)&&p.target_repetitions>=1&&p.target_repetitions<=50&&Number.isInteger(p.sets)&&p.sets>=1&&p.sets<=12&&Number.isInteger(p.rest_seconds)&&p.rest_seconds>=0&&p.rest_seconds<=600;if(!valid){consumed();return null}return {...p,exercises:p.exercises.slice()}}
function consumed(){wx.removeStorageSync(draftKey)}
module.exports={saved,entry,afterLevel,save,draft,consumed,profile,levels,level,setLevel,recommendation}
