const tabs = [
  {page:'home',text:'开始训练',icon:'training'},
  {page:'upload',text:'视频评价',icon:'video'},
  {page:'logs',text:'健身历史',icon:'history'},
  {page:'profile',text:'个人信息',icon:'profile'}
]
function recordView(record) {
  const {find}=require('./catalog'), exercise=find(record.exercise)
  const date=new Date(record.created_at*1000), valid=!Number.isNaN(date.getTime())
  return {...record,title:record.exercise_name||exercise.name,art:exercise.art,
    theme:record.quality?'lilac':exercise.theme,
    date:valid?(date.getMonth()+1)+'月'+date.getDate()+'日':'训练记录',
    time:valid?String(date.getHours()).padStart(2,'0')+':'+String(date.getMinutes()).padStart(2,'0'):'',
    kind:record.source==='video'?(record.quality?'视频评价':'视频分析'):'实时训练',
    coverage:Math.round((record.pose_coverage||0)*100),tips:record.feedback_summary||[]}
}
module.exports={tabs,recordView}
