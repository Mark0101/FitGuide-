// Session-only adjustments. The saved plan is passed in and remains untouched.
const choices=[
  {id:'normal',label:'状态良好'},
  {id:'easy',label:'今天轻一点'},
  {id:'brief',label:'时间有限'}
]
function derive(plan,level='normal') {
  const selected=choices.find(x=>x.id===level)||choices[0]
  const original=Number(plan.sets),exercises=Array.isArray(plan.exercises)?plan.exercises.slice():[]
  if(!Number.isInteger(original)||original<1||original>12||!exercises.length)return null
  const sets=selected.id==='easy'?Math.max(1,Math.ceil(original*2/3)):selected.id==='brief'?1:original
  const note=selected.id==='easy'?'本次减少组数，按舒适节奏练习。':selected.id==='brief'?'每个动作练一组，按原顺序完成。':'按已保存的计划练习。'
  return {...plan,exercises,sets,readiness:selected.id,readinessLabel:selected.label,
    readinessNote:note,sessionNote:exercises.length+' 个动作 · 每个 '+sets+' 组 · 共 '+exercises.length*sets+' 组。'+note}
}
module.exports={choices,derive}
