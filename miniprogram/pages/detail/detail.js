const {find,items}=require('../../lib/catalog')
const {navigate}=require('../../lib/api')
const routine=require('../../lib/routine'),flow=require('../../lib/flow')
Page({
  data:{item:null,playing:false,trainable:true},
  onReady(){flow.ready(this)},
  onLoad(o){flow.enter(this);const s=routine.step(routine.get());this.plan=s&&s.exercise===o.id&&s.runId===o.run&&s.index===Number(o.step)?s:null;this.setData({item:find(o.id),trainable:items.some(x=>x.id===o.id)})},
  onShow(){flow.show(this)},
  toggle(){this.setData({playing:!this.data.playing})},
  copy(){if(this.data.item.url)wx.setClipboardData({data:this.data.item.url})},
  live(){flow.go(this.plan?routine.url(this.plan)+'&auto=1':'/pages/live/live?id='+this.data.item.id+'&auto=1',{replace:!!this.plan})},
  upload(){navigate('upload',this.data.item.id)}
})
