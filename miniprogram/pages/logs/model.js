const flow=require('../../lib/flow')
const {call,navigate}=require('../../lib/api'),{recordView}=require('../../lib/ui'),demo=require('../../lib/demo-records')
module.exports = {
  data:{records:[],recordIndex:0,selectedRecord:null,busy:false,error:'',mounted:false,faceOpen:false,expanded:false,dragging:false,frame:'',motionMs:0,scrollTop:0,top:70},
  onLoad(){flow.enter(this);const i=wx.getWindowInfo?wx.getWindowInfo():{statusBarHeight:24};this.info=i;this.setData({top:(i.statusBarHeight||24)+54})},
  onShow(){
    flow.show(this)
    if(this.data.mounted)return
    this.motionBusy=false
    this.load()
  },
  decorate(rows){return rows.map((r,i)=>{const v=recordView(r),id=r.session_id||String(i);return {...v,id,key:id,name:v.title}})},
  async load(){
    if(this.data.busy)return
    this.setData({busy:true,error:''})
    try {
      const rows=await call('/api/sessions')
      if(this.destroyed)return
      const records=this.decorate(rows.concat(demo.records()))
      const previous=this.data.records[this.data.recordIndex]
      // Preserve a card being read, but put real sessions first on the initial load.
      const keep=previous && (this.loadedRecords || this.data.mounted || this.data.recordIndex>0)
      this.loadedRecords=true
      this.setData({records,recordIndex:keep?Math.max(0,records.findIndex(r=>r.id===previous.id)):0})
    } catch(e) {
      if(!this.destroyed)this.setData({error:e.message,records:this.data.records.length?this.data.records:this.decorate(demo.records())})
    } finally {
      if(!this.destroyed)this.setData({busy:false})
    }
  },
  change(e){if(!this.data.mounted)this.setData({recordIndex:e.detail.current})},rect(kind,p=0){const i=this.info||{},w=i.windowWidth||390,h=i.windowHeight||844,top=(i.statusBarHeight||24)+105;if(kind==='float')return {left:w*.0564,top,width:w*.8872,height:Math.min(h-top-64,w*1.318)};if(kind==='full')return {left:0,top:0,width:w,height:h};const a=this.rect('float'),b=this.rect('full');return Object.fromEntries(Object.keys(a).map(k=>[k,a[k]+(b[k]-a[k])*p]))},style(r){return 'left:'+r.left+'px;top:'+r.top+'px;width:'+r.width+'px;height:'+r.height+'px;'},open(e){if(this.data.mounted||this.motionBusy)return;const index=Number(e.currentTarget.dataset.index),record=this.data.records[index];if(!record)return;this.createSelectorQuery().select('.history-card.current').boundingClientRect(rect=>{if(this.destroyed||!rect)return;this.origin={left:rect.left,top:rect.top,width:rect.width,height:rect.height};this.motionBusy=true;this.setData({selectedRecord:record,mounted:true,faceOpen:false,expanded:false,frame:this.style(this.origin),motionMs:0,recordIndex:index,scrollTop:0});this.enterTimer=setTimeout(()=>{if(this.destroyed)return;this.setData({faceOpen:true,motionMs:720,frame:this.style(this.rect('float'))});this.releaseTimer=setTimeout(()=>{this.motionBusy=false},740)},24)}).exec()},expand(){if(!this.data.mounted||this.motionBusy)return;this.expansion=1;this.setData({expanded:true,motionMs:500,frame:this.style(this.rect('full'))})},close(){if(!this.data.mounted||this.motionBusy)return;const wasFull=this.data.expanded;this.motionBusy=true;this.drag=null;this.setData({dragging:false,motionMs:360,expanded:false,frame:this.style(this.rect('float'))});this.closeTimer=setTimeout(()=>{if(this.destroyed)return;this.setData({faceOpen:false,motionMs:620,frame:this.style(this.origin)});this.closeFinal=setTimeout(()=>{if(this.destroyed)return;this.setData({mounted:false,selectedRecord:null,faceOpen:false});this.motionBusy=false;this.expansion=0},640)},wasFull?360:0)},dismiss(){this.close()},touchStart(e){if(!this.data.mounted||this.motionBusy)return;this.drag={x:e.touches[0].clientX,y:e.touches[0].clientY,start:Date.now(),full:this.data.expanded,scroll:this.data.scrollTop,moved:false}},touchMove(e){const d=this.drag;if(!d)return;const dy=e.touches[0].clientY-d.y,dx=e.touches[0].clientX-d.x;if(Math.abs(dx)>Math.abs(dy)||Math.abs(dy)<10||d.full&&(d.scroll>2||dy<0))return;d.moved=true;d.dy=dy;const span=(this.info.windowHeight||844)*.44,p=Math.max(0,Math.min(1,(d.full?1:0)-dy/span));this.expansion=p;this.setData({dragging:true,motionMs:0,frame:this.style(this.rect('mix',p))})},touchEnd(){const d=this.drag;this.drag=null;if(!d||!d.moved)return;this.setData({dragging:false});if(d.full){if(d.dy>90)this.close();else this.expand()}else if(d.dy < -55)this.expand();else if(d.dy>95)this.close();else this.setData({motionMs:360,frame:this.style(this.rect('float'))})},touchCancel(){this.drag=null;this.setData({dragging:false,motionMs:300,frame:this.style(this.rect(this.data.expanded?'full':'float'))})},scroll(e){this.setData({scrollTop:e.detail.scrollTop})},again(){const record=this.data.selectedRecord;if(!record)return;this.motionBusy=true;if(record.quality)navigate('upload',record.exercise);else navigate('detail',record.exercise)},train(){flow.go('/pages/home/home',{home:true})},noop(){},onUnload(){this.destroyed=true;for(const t of ['enterTimer','releaseTimer','closeTimer','closeFinal'])clearTimeout(this[t])}}
