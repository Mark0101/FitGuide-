const {call} = require('../../lib/api')
const {find} = require('../../lib/catalog')
const {sizeFrame,privacy} = require('../../lib/camera')
const routine=require('../../lib/routine')
const overlay=require('../../lib/pose-overlay')
const activeClock=require('../../lib/active-clock')
const {clock}=require('../../lib/coaching')
// Only these corrections have a recorded clip. The spec-driven judge also
// raises posture / knee / heel / valgus, which stay on-screen text only.
const VOICE_CODES=['range','tempo','arms']
Page({
  data:{ item:null,camera:false,ready:false,generation:0,position:'back',rotation:0,voice:true,
    busy:false,running:false,sid:'',repetitions:0,phase:'等待开始',hint:'',cue:'',view:'',form:null,formTitle:'',angleText:'',latency:'',error:'',plan:null,rest:0,top:24,
    skeleton:true,mirrorSkeleton:false,phaseLabel:'',progress:0,trackingText:'',activeTime:'00:00',
    detail:null,detailIssues:[],detailHint:'',detailScore:null,detailLevel:'',repResult:null },
  onLoad(o) {
    const item=find(o.id)
    wx.setStorageSync('fitguide.lastExercise',item.id)
    const info=wx.getWindowInfo?wx.getWindowInfo():{statusBarHeight:24}
    this.setData({item,top:info.statusBarHeight||24,voice:wx.getStorageSync('fitguide.voice') !== false})
    this.audio = wx.createInnerAudioContext()
    const s=routine.step(routine.get())
    if(s && s.exercise===o.id && s.runId===o.run && s.index===Number(o.step)){
      this.setData({plan:s})
      this.tickRest()
    }
  },
  tickRest(){
    clearTimeout(this.restTimer)
    if(!this.data.plan || this.hidden || this.destroyed)return
    const rest=Math.max(0,Math.ceil((this.data.plan.readyAt-Date.now())/1000))
    this.setData({rest})
    if(rest)this.restTimer=setTimeout(()=>this.tickRest(),1000)
  },
  skipRest(){routine.skipRest();this.setData({'plan.readyAt':0});this.tickRest()},
  changeExercise(){if(!this.data.sid && !this.data.busy)wx.redirectTo({url:'/pages/train/train?id='+this.data.item.id})},
  openDemo(){if(!this.data.sid&&!this.data.busy)wx.navigateTo({url:'/pages/detail/detail?id='+this.data.item.id})},
  toggleRun(){if(this.data.running)this.pause();else this.start()},
  leaveCamera(){if(this.data.sid)this.finish();else{this.pause();this.setData({camera:false,ready:false})}},
  async enable() {
    if (this.enabling) return
    this.enabling=true
    this.setData({error:''})
    try {
      await privacy()
      await new Promise((resolve,reject)=>wx.authorize({scope:'scope.camera',success:resolve,fail:reject}))
      if (!this.destroyed && !this.hidden) this.mountCamera(this.data.position)
    } catch(e) {
      if (!this.destroyed) this.setData({error:'请同意隐私说明并开启相机权限，再试一次。'})
    } finally { this.enabling=false }
  },
  settings() { wx.openSetting({success:r=>{if(r.authSetting['scope.camera'] && !this.destroyed)this.setData({error:''})}}) },
  mountCamera(position){
    this.canvas=null;this.ctx=null
    this.setData({camera:true,ready:false,position,mirrorSkeleton:position==='front',generation:this.data.generation+1,error:''})
  },
  currentCamera(e){
    return this.data.camera && !this.hidden && !this.destroyed &&
      Number(e.currentTarget.dataset.generation)===this.data.generation
  },
  cameraReady(e){ if (this.currentCamera(e)) this.setData({ready:true,error:''},()=>this.initOverlay()) },
  initOverlay(){
    if(!wx.createSelectorQuery)return
    const generation=this.data.generation
    wx.createSelectorQuery().in(this).select('#pose-overlay').fields({node:true,size:true}).exec(result=>{
      const box=result&&result[0]
      if(!box||!box.node||!box.width||!box.height||this.destroyed||!this.data.camera||this.data.generation!==generation)return
      const info=wx.getWindowInfo?wx.getWindowInfo():{pixelRatio:1}
      const ratio=Math.min(3,info.pixelRatio||1),canvas=box.node
      canvas.width=Math.round(box.width*ratio);canvas.height=Math.round(box.height*ratio)
      this.canvas=canvas;this.ctx=canvas.getContext('2d');this.canvasBox=box
      this.ctx.scale(ratio,ratio)
    })
  },
  drawPose(pose,attention){
    if(!this.ctx||!this.canvasBox)return
    const {width,height}=this.canvasBox
    overlay.render(this.ctx,this.data.skeleton?pose:null,width,height,{mirror:this.data.mirrorSkeleton,attention})
  },
  clearFeedback(message=''){
    clearTimeout(this.freshTimer);clearTimeout(this.cueTimer);clearTimeout(this.repTimer)
    this.freshTimer=null
    this.drawPose(null)
    if(this.audio)this.audio.stop()
    if(!this.destroyed)this.setData({form:null,cue:'',angleText:'',phaseLabel:'',progress:0,trackingText:'',formTitle:message,
      detail:null,detailIssues:[],detailHint:'',detailScore:null,detailLevel:'',repResult:null})
  },
  toggleSkeleton(){this.setData({skeleton:!this.data.skeleton});this.drawPose(null)},
  toggleMirror(){this.setData({mirrorSkeleton:!this.data.mirrorSkeleton});this.drawPose(null)},
  tickActive(){
    clearTimeout(this.activeTimer)
    if(!this.data.running||this.destroyed||this.hidden)return
    this.setData({activeTime:clock(activeClock.seconds(this.trainingClock,Date.now()))})
    this.activeTimer=setTimeout(()=>this.tickActive(),1000)
  },
  onResize(){this.orientationRevision=(this.orientationRevision||0)+1;this.clearFeedback('画面尺寸变化，等待新画面');if(this.data.camera)this.initOverlay();this.resetFrame=true},
  cameraError(e){
    if (e && !this.currentCamera(e)) return
    this.pause()
    this.setData({camera:false,ready:false,error:'相机已停止。请检查相机权限，再重新打开。'})
  },
  cameraStop(e){ this.cameraError(e) },
  switchCamera(){
    if (this.data.running || this.data.busy) return
    this.setData({ready:false,camera:false,rotation:0},()=>{
      if(!this.destroyed && !this.hidden) this.mountCamera(this.data.position==='back'?'front':'back')
    })
  },
  rotate(){
    this.resetFrame=true
    this.orientationRevision=(this.orientationRevision || 0)+1
    this.clearFeedback()
    this.setData({rotation:(this.data.rotation+90)%360,hint:'',cue:'',view:'',form:null,formTitle:'',angleText:''})
  },
  async start(){
    if (!this.data.ready || this.data.busy || this.data.running || this.data.rest) return
    this.setData({busy:true,error:'',cue:''})
    try {
      if (!this.data.sid){
        const res=await call('/api/session/start',{method:'POST',data:{exercise:this.data.item.id}})
        if(this.destroyed)return
        this.setData({sid:res.session_id})
      }
      if (this.destroyed || this.hidden || !this.data.ready) return
      const ctx=wx.createCameraContext()
      if (!ctx.onCameraFrame) throw new Error('当前微信版本不支持连续取帧，请升级微信或使用上传分析')
      this.startedAt=this.startedAt || Date.now()
      this.lastSent=0; this.failures=0; this.resetFrame=true
      const listener=ctx.onCameraFrame(f=>{if(this.listener===listener)this.frame(f)})
      this.listener=listener
      this.setData({running:true,phase:'找到起始姿势'})
      this.trainingClock=activeClock.begin(this.trainingClock,Date.now());this.tickActive()
      listener.start({fail:()=>{if(this.listener===listener)this.cameraError()}})
      wx.setKeepScreenOn({keepScreenOn:true})
    } catch(e) { if(!this.destroyed)this.setData({error:e.message}) }
    finally { if(!this.destroyed)this.setData({busy:false}) }
  },
  async frame(frame){
    const now=Date.now()
    if (!this.data.running || this.pending || now-this.lastSent<145) return
    const f=sizeFrame(frame,384)
    if (!f) return
    this.lastSent=now
    const {sid,rotation}=this.data
    const revision=this.orientationRevision
    const listener=this.listener
    // Any overlay/advice belongs to a captured frame and must expire even if
    // the next request stalls. Never leave old corrections on a frozen feed.
    if(!this.freshTimer)this.freshTimer=setTimeout(()=>{
      if(this.data.running&&this.listener===listener)this.clearFeedback('等待新画面，暂缓实时纠正')
    },1500)
    const aspect = f.width > f.height ? 'landscape' : 'portrait'
    if(this.lastAspect && this.lastAspect!==aspect)this.resetFrame=true
    this.lastAspect=aspect
    const task=call('/api/session/'+sid+'/frame?width='+f.width+'&height='+f.height+'&ms='+Math.max(0,now-this.startedAt)+'&rotation='+rotation+'&reset='+Boolean(this.resetFrame),
      {method:'POST',data:f.data,header:{'content-type':'application/octet-stream'},timeout:4500})
    this.pending=task
    try {
      const r=await task
      if (!this.data.running || this.destroyed || this.listener!==listener || this.orientationRevision!==revision) return
      this.failures=0; this.resetFrame=false
      const lag=Date.now()-now, stale=lag>1500
      const form=stale?null:r.form||null
      const issue=form&&form.issues&&form.issues[0]
      const detail=stale?null:r.form_detail||null
      const detailIssues=detail&&detail.issues?detail.issues.slice(0,2).map(i=>({code:i.code,text:i.text})):[]
      // Two judges run per frame. The spec-driven one names the actual fault
      // (heel, knee valgus, depth), so it wins; only one correction may reach
      // the user at a time.
      const spoken=stale?null:r.form_cue||r.cue||null
      const attention=Boolean(issue)||detailIssues.length>0
      const cueText=stale||!r.detected?'':detailIssues.length?detailIssues[0].text:issue?issue.text:spoken?spoken.text:''
      clearTimeout(this.cueTimer)
      this.setData({repetitions:r.repetitions,phase:r.phase,hint:r.hint,view:r.view || '',error:'',
        form,formTitle:stale?'网络反馈延迟，暂缓实时纠正':issue?issue.title:form?form.message:'',
        phaseLabel:form?form.phase_label||'':'',progress:form&&Number.isFinite(form.progress)?Math.round(form.progress*100):0,
        trackingText:!stale&&r.tracking?r.tracking.message+' · '+Math.round(r.tracking.confidence*100)+'% 关键点置信度':'',
        angleText:form&&form.angle!==null?form.angle+'° · 当前关节角度':'',latency:(lag/1000).toFixed(1)+' 秒',
        detail,detailIssues,detailHint:detail?detail.pose_hint||'':'',
        detailScore:detail&&detail.score!==null&&detail.score!==undefined?detail.score:null,
        detailLevel:detail?detail.level||'':'',
        cue:cueText})
      if(detail&&detail.rep){
        clearTimeout(this.repTimer)
        this.setData({repResult:detail.rep})
        this.repTimer=setTimeout(()=>{if(!this.destroyed)this.setData({repResult:null})},3600)
      }
      this.drawPose(stale||!r.detected?null:r.pose,attention)
      clearTimeout(this.freshTimer)
      this.freshTimer=null
      if(!stale)this.freshTimer=setTimeout(()=>{
        if(this.data.running&&this.listener===listener)this.clearFeedback('等待新画面，暂缓实时纠正')
      },Math.max(0,1500-lag))
      if((stale||!r.detected)&&this.audio)this.audio.stop()
      if(spoken && !stale && r.detected && VOICE_CODES.includes(spoken.code) && this.data.voice && this.audio){
        this.audio.stop(); this.audio.src='/assets/voice/'+spoken.code+'.wav'; this.audio.play()
      }
      if(this.data.cue){
        this.cueTimer=setTimeout(()=>{if(!this.destroyed)this.setData({cue:''})},4200)
      }
      // A complete observable return is needed: deadlift's legacy counter
      // increments at lockout, before the lowering phase has been reviewed.
      if(!stale&&form&&this.data.plan&&form.attempts_assessed>=this.data.plan.target&&
          r.repetitions>=this.data.plan.target&&!this.targetReached){
        this.targetReached=true
        this.finish()
      }
    } catch(e){
      if (!e.aborted && this.data.running && this.listener===listener && !this.destroyed) {
        this.clearFeedback('连接不稳定，暂缓纠正')
      }
      if (!e.aborted && this.data.running && this.listener===listener && !this.destroyed && (e.status===404 || ++this.failures>=3)) {
        this.pause()
        if(e.status===404){
          this.startedAt=null
          this.setData({sid:'',repetitions:0,hint:'',view:'',error:e.message})
        }else this.setData({error:e.message+'。恢复连接后可继续。'})
      }
    } finally { if(this.pending===task)this.pending=null }
  },
  toggleVoice(){ const voice=!this.data.voice; wx.setStorageSync('fitguide.voice',voice); if(!voice && this.audio)this.audio.stop(); this.setData({voice}) },
  pause(){
    this.trainingClock=activeClock.pause(this.trainingClock,Date.now());clearTimeout(this.activeTimer)
    this.clearFeedback()
    if (this.listener) { const listener=this.listener; this.listener=null; listener.stop() }
    if (this.audio) this.audio.stop()
    if (this.data.running){
      this.setData({running:false,phase:'已暂停',cue:'',form:null,formTitle:'',angleText:'',latency:''})
      wx.setKeepScreenOn({keepScreenOn:false})
    }
  },
  async finish(){
    if(!this.data.sid || this.data.busy)return
    this.pause()
    this.setData({busy:true,error:''})
    try {
      if(this.pending) await this.pending.catch(()=>{})
      const summary=await call('/api/session/'+this.data.sid+'/finish',{method:'POST'})
      if(this.destroyed)return
      const p=this.data.plan
      const planReview=routine.advance(p,summary) ||
        (p ? {retry:true,runId:p.runId,nextIndex:p.index,group:p.group,sets:p.sets,target:p.target} : null)
      wx.setStorageSync('fitguide.lastReview',{...summary,planReview})
      this.setData({sid:'',repetitions:0,camera:false,ready:false,hint:'',view:'',cue:'',form:null,formTitle:'',angleText:'',phase:'等待开始'})
      this.startedAt=null
      this.trainingClock=null;this.setData({activeTime:'00:00'})
      if(!this.hidden)wx.redirectTo({url:'/pages/review/review?origin=live'})
    } catch(e) {this.targetReached=false;if(!this.destroyed)this.setData({error:e.message})}
    finally { if(!this.destroyed)this.setData({busy:false}) }
  },
  onShow(){this.hidden=false;this.tickRest()},
  onHide(){this.hidden=true;clearTimeout(this.restTimer);this.pause();this.setData({camera:false,ready:false})},
  onUnload(){
    this.destroyed=true
    this.pause()
    if(this.pending)this.pending.abort()
    if(this.audio)this.audio.destroy()
    clearTimeout(this.cueTimer)
    clearTimeout(this.repTimer)
    clearTimeout(this.restTimer)
  }
})
