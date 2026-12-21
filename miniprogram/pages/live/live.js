const flow=require('../../lib/flow')
const {call} = require('../../lib/api')
const {find} = require('../../lib/catalog')
const {sizeFrame,privacy} = require('../../lib/camera')
const routine=require('../../lib/routine')
const features=require('../../lib/features')
Page({
  data:{ item:null,camera:false,ready:false,generation:0,position:'back',rotation:0,voice:true,
    busy:false,running:false,sid:'',repetitions:0,coachingCount:false,phase:'等待开始',hint:'',cue:'',view:'',form:null,formText:'',error:'',plan:null,rest:0,top:24 },
  onLoad(o) {
    flow.enter(this)
    this.autoCamera=o.auto==='1'
    if(this.autoCamera)this.setData({opening:true})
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
  onReady(){if(this.autoCamera)this.enable()},
  tickRest(){
    clearTimeout(this.restTimer)
    if(!this.data.plan || this.hidden || this.destroyed)return
    const rest=Math.max(0,Math.ceil((this.data.plan.readyAt-Date.now())/1000))
    this.setData({rest})
    if(rest)this.restTimer=setTimeout(()=>this.tickRest(),1000)
    else this.startWhenReady()
  },
  skipRest(){routine.skipRest();this.setData({'plan.readyAt':0});this.tickRest()},
  changeExercise(){if(!this.data.sid && !this.data.busy)wx.redirectTo({url:'/pages/train/train?id='+this.data.item.id})},
  openDemo(){if(!this.data.sid&&!this.data.busy)wx.navigateTo({url:'/pages/detail/detail?id='+this.data.item.id})},
  toggleRun(){if(this.data.running)this.pause();else this.start()},
  leaveCamera(){
    if(this.data.sid && this.data.plan){
      wx.showModal({title:'结束本次训练？',content:'已经保存的训练记录会保留。',confirmText:'结束',success:r=>{if(r.confirm)this.finish({endPlan:true})}})
    }else if(this.data.sid)this.finish()
    else{this.pause();this.setData({camera:false,ready:false})}
  },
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
    } finally { this.enabling=false;if(!this.destroyed)this.setData({opening:false}) }
  },
  settings() { wx.openSetting({success:r=>{if(r.authSetting['scope.camera'] && !this.destroyed)this.setData({error:''})}}) },
  mountCamera(position){
    this.setData({camera:true,ready:false,position,generation:this.data.generation+1,error:''},()=>{
      if(this.data.motionPhase==='measuring')flow.ready(this)
    })
  },
  currentCamera(e){
    return this.data.camera && !this.hidden && !this.destroyed &&
      Number(e.currentTarget.dataset.generation)===this.data.generation
  },
  cameraReady(e){ if (this.currentCamera(e)) {this.setData({ready:true,error:''});this.startWhenReady()} },
  startWhenReady(){
    if(this.autoCamera && this.data.camera && this.data.ready && !this.data.rest && !this.hidden && !this.destroyed){
      this.autoCamera=false
      this.start()
    }
  },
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
    this.setData({rotation:(this.data.rotation+90)%360,hint:'',cue:'',view:'',form:null,formText:''})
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
      const form=r.form || null
      const coaching=features.realtimeCoaching ? r.coaching : null
      const coachingText=coaching ? (coaching.issues || []).slice(0,2).map(i=>i.text).join('；') || coaching.message : ''
      const cue=form && form.pose_hint ? null : r.cue
      if(form && form.pose_hint){clearTimeout(this.cueTimer);if(this.audio)this.audio.stop()}
      this.setData({repetitions:r.repetitions,coachingCount:!!r.coaching,phase:coaching ? coaching.message : r.phase,hint:r.hint,view:r.view || '',error:'',
        form,formText:form ? form.pose_hint || (form.issues || []).slice(0,2).map(i=>i.text).join('；') || coachingText || '请完成一次下蹲和站起，查看本轮反馈' : coachingText,
        ...(form && form.pose_hint ? {cue:''} : cue ? {cue:cue.text} : {})})
      if(cue && this.data.voice && this.audio){
        this.audio.stop()
        if(['tempo','arms','range'].includes(cue.code)){
          this.audio.src='/assets/voice/'+cue.code+'.m4a'; this.audio.play()
        }
      }
      if(this.data.plan && r.repetitions>=this.data.plan.target && !this.data.busy){
        // Finish after the in-flight frame settles, so finish() cannot await itself.
        this.targetTimer=setTimeout(()=>{if(!this.destroyed&&this.data.running)this.finish()},0)
      }
      if(cue){
        clearTimeout(this.cueTimer)
        this.cueTimer=setTimeout(()=>{if(!this.destroyed)this.setData({cue:''})},4200)
      }
    } catch(e){
      if (!e.aborted && this.data.running && this.listener===listener && !this.destroyed && (e.status===404 || ++this.failures>=3)) {
        this.pause()
        if(e.status===404){
          this.startedAt=null
          this.setData({sid:'',repetitions:0,hint:'',view:'',form:null,formText:'',error:e.message})
        }else this.setData({error:e.message+'。恢复连接后可继续。'})
      }
    } finally { if(this.pending===task)this.pending=null }
  },
  toggleVoice(){ const voice=!this.data.voice; wx.setStorageSync('fitguide.voice',voice); if(!voice && this.audio)this.audio.stop(); this.setData({voice}) },
  pause(){
    clearTimeout(this.cueTimer)
    if (this.listener) { const listener=this.listener; this.listener=null; listener.stop() }
    if (this.audio) this.audio.stop()
    if (this.data.running){
      this.setData({running:false,phase:'已暂停',cue:'',form:null,formText:''})
      wx.setKeepScreenOn({keepScreenOn:false})
    }
  },
  async finish(options={}){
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
      this.setData({sid:'',camera:false,ready:false,finishing:!this.hidden,phase:'本组完成'})
      this.startedAt=null
      if(!this.hidden){
        if(options.endPlan){routine.end();flow.go('/pages/home/home?entrance=finished',{home:true})}
        else if(planReview && !planReview.retry){
          if(planReview.finished){routine.end();flow.go('/pages/home/home?entrance=finished',{home:true})}
          else{const next=routine.step(routine.get());flow.go(next.exercise===p.exercise?routine.url(next)+'&auto=1':routine.guideUrl(next),{replace:true})}
        }else flow.go('/pages/review/review?origin=live',{replace:true})
      }
    } catch(e) {if(!this.destroyed)this.setData({error:e.message})}
    finally { if(!this.destroyed)this.setData({busy:false}) }
  },
  onShow(){flow.show(this);this.hidden=false;this.tickRest()},
  onHide(){this.hidden=true;clearTimeout(this.restTimer);this.pause();this.setData({camera:false,finishing:false,ready:false})},
  onUnload(){
    this.destroyed=true
    this.pause()
    if(this.pending)this.pending.abort()
    if(this.audio)this.audio.destroy()
    clearTimeout(this.cueTimer)
    clearTimeout(this.restTimer)
    clearTimeout(this.targetTimer)
  }
})
