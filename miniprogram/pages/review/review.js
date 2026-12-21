const flow=require('../../lib/flow')
const {find}=require('../../lib/catalog')
const routine=require('../../lib/routine')
Page({data:{summary:null,coverage:0,tips:[],title:'',plan:null},onShow(){flow.show(this)},onLoad(o){flow.enter(this);
  this.origin=o.origin
  const s=wx.getStorageSync('fitguide.lastReview')
  if(s)this.setData({summary:s,coverage:Math.round((s.pose_coverage || 0)*100),tips:s.feedback_summary || [],
    plan:s.planReview || null,title:s.exercise_name||find(s.exercise).name})
},
  again(){
    const {summary,plan}=this.data
    if(!summary)return
    if(summary.quality){flow.go('/pages/upload/upload?id='+summary.exercise,{replace:true});return}
    if(plan && plan.finished){routine.end();flow.go('/pages/home/home',{home:true});return}
    const run=routine.get(), next=routine.step(run)
    if(next && plan && plan.runId===next.runId && plan.nextIndex===next.index){
      flow.go(routine.url(next),{replace:true})
    }else{
      const page=this.origin==='live'?'live':'detail'
      flow.go('/pages/'+page+'/'+page+'?id='+summary.exercise,{replace:true})
    }
  },
  logs(){flow.switchTab(2)}
})
