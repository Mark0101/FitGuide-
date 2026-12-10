const {find}=require('../../lib/catalog')
const routine=require('../../lib/routine')
// Issue codes come from backend/form_specs/*.json; the summary only carries
// the code, so the readable label lives here.
const FORM_LABELS={depth:'下蹲深度',torso:'躯干前倾',lockout:'站立锁定',knee_travel:'膝盖前移',
  heel:'脚跟离地',symmetry:'左右对称',valgus:'膝盖内扣'}
Page({data:{summary:null,coverage:0,tips:[],title:'',plan:null,formIssues:[],formReps:[]},onLoad(o){
  this.origin=o.origin
  const s=wx.getStorageSync('fitguide.lastReview')
  if(s){
    const form=s.form||null
    this.setData({summary:s,coverage:Math.round((s.pose_coverage || 0)*100),tips:s.feedback_summary || [],
      plan:s.planReview || null,title:s.exercise_name||find(s.exercise).name,
      formIssues:form?Object.entries(form.issue_counts||{}).map(([code,count])=>({code,count,label:FORM_LABELS[code]||code})).sort((a,b)=>b.count-a.count):[],
      formReps:form?(form.reps||[]).map(r=>({index:r.index,score:r.score,seconds:r.duration,issues:(r.issues||[]).map(c=>FORM_LABELS[c]||c)})):[]})
  }
},
  again(){
    const {summary,plan}=this.data
    if(!summary)return
    if(summary.coaching&&!summary.quality&&!plan){wx.redirectTo({url:'/pages/live/live?id='+summary.exercise});return}
    if(summary.quality){wx.redirectTo({url:'/pages/upload/upload?id='+summary.exercise+(summary.analysis_mode==='local'?'&mode=local':'')});return}
    if(plan && plan.finished){this.logs();return}
    const run=routine.get(), next=routine.step(run)
    if(next && plan && plan.runId===next.runId && plan.nextIndex===next.index){
      wx.redirectTo({url:routine.url(next)})
    }else{
      const page=this.origin==='live'?'live':'detail'
      wx.redirectTo({url:'/pages/'+page+'/'+page+'?id='+summary.exercise})
    }
  },
  logs(){wx.reLaunch({url:'/pages/logs/logs'})}
})
