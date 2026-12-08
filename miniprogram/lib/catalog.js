const items = [
  {id:'squat', name:'深蹲', area:'下肢', mark:'01', color:'blue', equipment:['杠铃','深蹲架'], angle:'斜侧面 · 髋、膝、踝入镜',
   cues:['站稳，先找到起始姿势','屈髋屈膝，控制下蹲','平稳站起，回到起始位'],
   source:'CrossFit', url:'https://www.crossfit.com/essentials/the-back-squat', joint:'膝关节'},
  {id:'deadlift', name:'硬拉', area:'后侧链', mark:'02', color:'mint', equipment:['杠铃'], angle:'斜侧面 · 肩、髋、膝入镜',
   cues:['杠铃靠近身体，从地面起始','同步伸髋伸膝，平稳拉起','站稳后控制还原'],
   source:'CrossFit', url:'https://www.crossfit.com/essentials/the-deadlift', joint:'髋关节'},
  {id:'bench_press', name:'卧推', area:'胸肩', mark:'03', color:'rose', equipment:['杠铃','卧推凳'], angle:'斜侧面 · 肩、肘、腕入镜',
   cues:['躺稳，让手臂处于起始位','控制下放，留意两侧手臂','同步推起，回到起始位'],
   source:'CrossFit', url:'https://www.crossfit.com/essentials/the-bench-press', joint:'肘关节'},
  {id:'dumbbell_lateral_raise', name:'哑铃侧平举', area:'肩部', mark:'04', color:'lilac', equipment:['哑铃'], angle:'正面或斜前方 · 双肩、肘、髋入镜',
   cues:['站稳，让手臂自然垂于体侧','双臂向两侧抬起，保持控制','缓慢放回体侧'],
   source:'Catalyst Athletics', url:'https://www.catalystathletics.com/exercise/825/Dumbbell-Lateral-Raise/', joint:'肩关节'},
  {id:'pull_up', name:'引体向上', area:'背部', mark:'05', color:'sand', equipment:['单杠'], angle:'正面或斜侧面 · 肩、肘、腕入镜',
   cues:['从稳定悬垂开始','弯肘拉起，尽量减少摆动','控制下降，回到起始位'],
   source:'CrossFit', url:'https://www.crossfit.com/essentials/the-strict-pull-up', joint:'肘关节'}
]
const art=['squat','barbell','bench','dumbbell','pullup']
const themes=['lime','paper','lilac','paper','lime']
const english=['SQUAT','DEADLIFT','BENCH PRESS','LATERAL RAISE','PULL UP']
items.forEach((item,index) => {item.equipmentText = item.equipment.join(' · ');item.art='/assets/ui/'+art[index]+'.png';item.theme=themes[index];item.english=english[index]})
const qualityItems = [Object.assign({}, items[0], {name:'杠铃深蹲'}),
  {id:'barbell_row', name:'杠铃划船', equipment:['杠铃'], equipmentText:'杠铃',art:'/assets/ui/barbell.png',theme:'lilac',mark:'02',english:'BARBELL ROW',angle:'侧面或斜侧面 · 躯干入镜'},
  {id:'overhead_press',name:'肩上推举',equipment:['杠铃'],equipmentText:'杠铃',art:'/assets/ui/barbell.png',theme:'paper',mark:'03',english:'OVERHEAD PRESS',angle:'侧面或斜侧面 · 肘、髋、膝入镜',focus:'肘部位置 · 膝部借力',videoOnly:true}]
qualityItems[0].focus='下蹲深度 · 膝部内移与前移'
qualityItems[1].focus='躯干角度 · 下背部姿态'
qualityItems.forEach(item=>{item.maxVideoSeconds=item.id==='barbell_row'?90:10;item.mediaHint=item.id==='squat'?'图片仅看下蹲深度；10 秒以内的视频可检查三项错误。':item.id==='overhead_press'?'上传 10 秒以内、包含完整动作的短视频，分别检查两项错误。':'图片或 90 秒以内的视频，检查躯干角度与下背部姿态。'})
function find(id) { return items.find(x => x.id === id) || qualityItems.find(x => x.id === id) || items[0] }
function matches(selected) { return items.filter(x => x.equipment.every(e => selected.indexOf(e) >= 0)) }
module.exports = {items, qualityItems, find, matches}
