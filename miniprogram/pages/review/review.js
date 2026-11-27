const {find}=require('../../lib/catalog')
const routine=require('../../lib/routine')
Page({data:{summary:null,coverage:0,tips:[],title:'',plan:null},onLoad(o){
  this.origin=o.origin
  const s=wx.getStorageSync('fitguide.lastReview')
  if(s)this.setData({summary:s,coverage:Math.round((s.pose_coverage || 0)*100),tips:s.feedback_summary || [],
    plan:s.planReview || null,title:s.exercise_name||find(s.exercise).name})
},
  again(){
    const {summary,plan}=this.data
    if(!summary)return
    if(summary.quality){wx.redirectTo({url:'/pages/upload/upload?id='+summary.exercise});return}
    if(plan && plan.finished){this.logs();return}
    const run=routine.get(), next=routine.step(run)
    if(next && plan && plan.runId===next.runId && plan.nextIndex===next.index){
      wx.redirectTo({url:routine.url(next)})
    }else{
      const page=this.origin==='live'?'live':'detail'
      wx.redirectTo({url:'/pages/'+page+'/'+page+'?id='+summary.exercise})
    }
  },
  logs(){wx.switchTab({url:'/pages/logs/logs'})}
})
