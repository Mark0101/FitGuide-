const {call,navigate}=require('../../lib/api')
const {find}=require('../../lib/catalog')
Page({data:{records:[],busy:false,error:''},onShow(){this.load()},
  async load(){
    if(this.data.busy)return
    this.setData({busy:true,error:''})
    try {
      const rows=await call('/api/sessions')
      this.setData({records:rows.map((r,i)=>Object.assign({},r,{key:r.session_id||String(i),title:r.exercise_name||find(r.exercise).name,
        date:new Date(r.created_at*1000).toLocaleString(),kind:r.source==='video'?'视频分析':'实时训练'}))})
    }catch(e){this.setData({error:e.message})}
    finally{this.setData({busy:false})}
  },
  open(e){const r=this.data.records[e.currentTarget.dataset.index];wx.setStorageSync('fitguide.lastReview',r);navigate('review')},
  plan(){navigate('plan')}
})