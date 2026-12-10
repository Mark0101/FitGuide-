const {qualityItems:items,items:liveItems}=require('../../lib/catalog')
const localItems=liveItems.map(x=>({...x,maxVideoSeconds:90,videoOnly:true,focus:'活动幅度 · 下放节奏 · 可见的双臂同步',mediaHint:'上传 90 秒 / 40 MB 以内的完整动作视频，使用实时纠正的同一套本地规则，无需云端密钥。'}))
const {call,navigate}=require('../../lib/api')
const {privacy}=require('../../lib/camera')
Page({
  data:{items,mode:'cloud',rotation:0,index:0,exercise:items[0],detail:null,file:null,busy:false,progress:0,result:null,error:'',saved:false,selectionOpen:false,analysisMode:false},
  onLoad(o){
    const local=o.mode==='local'||(!!o.id&&!items.some(x=>x.id===o.id)&&localItems.some(x=>x.id===o.id))
    const list=local?localItems:items,index=Math.max(0,list.findIndex(x=>x.id===o.id))
    this.setData({items:list,mode:local?'local':'cloud',exercise:list[index],index,analysisMode:!!o.id&&list.some(x=>x.id===o.id),
      error:o.id&&!list.some(x=>x.id===o.id)?'此模式暂未支持所选动作，请重新选择。':''})
  },
  switchMode(e){
    const mode=e.currentTarget.dataset.mode
    if(this.data.busy||this.data.selectionOpen||!['local','cloud'].includes(mode)||mode===this.data.mode)return
    const list=mode==='local'?localItems:items,index=Math.max(0,list.findIndex(x=>x.id===this.data.exercise.id))
    this.setData({mode,items:list,index,exercise:list[index],file:null,result:null,saved:false,error:'',rotation:0,detail:null})
    this.stopPlayback()
  },
  pick(e){if(this.data.busy)return;const index=Number(e.detail.current===undefined?e.detail.value:e.detail.current);if(index===this.data.index || !this.data.items[index])return;this.setData({index,exercise:this.data.items[index],result:null,saved:false,error:''})},
  pickerState(e){this.setData({selectionOpen:!!e.detail.open})},
  chooseAction(e){if(this.data.busy)return;const index=this.data.items.findIndex(x=>x.id===e.detail.id);if(index<0)return;this.setData({index,exercise:this.data.items[index],result:null,saved:false,error:''});wx.navigateTo({url:'/pages/upload/upload?id='+this.data.items[index].id+(this.data.mode==='local'?'&mode=local':'')})},
  pickAnother(){
    const pages=getCurrentPages(),previous=pages[pages.length-2]
    const choose=()=>wx.redirectTo({url:'/pages/upload/upload'+(this.data.mode==='local'?'?mode=local':'')})
    if(previous && previous.route==='pages/upload/upload' && !previous.data.analysisMode && (previous.data.mode||'cloud')===this.data.mode)wx.navigateBack({fail:choose})
    else choose()
  },
  open(e){const id=e.detail && e.detail.id || e.currentTarget.dataset.id;if(!this.data.busy)this.setData({detail:this.data.items.find(x=>x.id===id)||this.data.exercise})},
  close(){this.setData({detail:null})},
  dismiss(){const sheet=this.selectComponent('#evaluation-sheet');if(sheet)sheet.close();else this.close()},
  async choose(){
    if(this.data.busy || this.choosing)return
    this.choosing=true
    try {
      await privacy()
      if(this.destroyed)return
      wx.chooseMedia({count:1,mediaType:this.data.exercise.videoOnly?['video']:['image','video'],sourceType:['album'],sizeType:['compressed'],
        success:r=>{
          if(this.destroyed || !r.tempFiles || !r.tempFiles.length)return
          const f=r.tempFiles[0], type=f.fileType || r.type
          if(!['image','video'].includes(type))
            return this.setData({file:null,result:null,error:'请选择一张照片或一段视频。'})
          if(type==='image' && this.data.exercise.videoOnly)
            return this.setData({file:null,result:null,error:this.data.mode==='local'?'本地逐次评价需要上传视频。':'肩上推举需要上传短视频。'})
          if(type==='image' && f.size>10*1024*1024)
            return this.setData({file:null,result:null,error:'请选择 10 MB 以内的图片。'})
          if(type==='video' && (f.size>40*1024*1024 || f.duration>this.data.exercise.maxVideoSeconds))
            return this.setData({file:null,result:null,error:'请选择 40 MB 以内、最长 '+this.data.exercise.maxVideoSeconds+' 秒的视频。'})
          this.playerReady=false;this.stopPlayback()
          this.setData({file:{path:f.tempFilePath,type,duration:f.duration||0},result:null,saved:false,error:''})
        },fail:r=>{if(!this.destroyed && !/cancel/.test(r.errMsg||''))this.setData({error:'无法打开相册，请检查微信的相册权限。'})},
        complete:()=>{this.choosing=false}})
    } catch(e){this.choosing=false;if(!this.destroyed)this.setData({error:'请先同意小程序的隐私说明，再选择媒体。'})}
  },
  async analyze(){
    if(!this.data.file || this.data.busy)return
    const {file,exercise}=this.data
    if(exercise.videoOnly && file.type!=='video')return this.setData({error:this.data.mode==='local'?'本地逐次评价需要上传视频。':'肩上推举需要上传短视频。'})
    if(file.type==='video' && file.duration>exercise.maxVideoSeconds)return this.setData({error:'该动作请上传 '+exercise.maxVideoSeconds+' 秒以内的视频。'})
    this.setData({busy:true,progress:0,error:'',result:null,saved:false})
    this.stopPlayback()
    const task=call(this.data.mode==='local'?'/api/analyze/video-review':'/api/analyze/'+file.type,{timeout:240000,
      upload:{filePath:file.path,name:file.type,formData:{exercise:exercise.id,rotation:String(this.data.rotation)}},
      onProgress:r=>{if(!this.destroyed)this.setData({progress:r.progress})}})
    this.task=task
    try {const result=await task;if(!this.destroyed)this.setData({result})}
    catch(e){if(!this.destroyed&&!e.aborted)this.setData({error:e.message})}
    finally {this.task=null;if(!this.destroyed)this.setData({busy:false})}
  },
  rotateVideo(){if(!this.data.busy){this.stopPlayback();this.setData({rotation:(this.data.rotation+90)%360,result:null,saved:false})}},
  videoReady(){this.playerReady=true;if(this.pendingSegment)this.playSegment({detail:this.pendingSegment})},
  playSegment(e){
    const {start,end}=e.detail||{}
    if(this.data.busy||!Number.isFinite(start)||!Number.isFinite(end)||start<0||end<start||!this.data.file||this.data.file.type!=='video')return
    if(!this.playerReady){this.pendingSegment={start,end};return}
    this.pendingSegment=null
    this.segmentEnd=end+.3
    const player=wx.createVideoContext('review-player',this)
    player.seek(Math.max(0,start-.4));player.play()
    if(wx.pageScrollTo)wx.pageScrollTo({selector:'#review-player',duration:240})
  },
  playbackUpdate(e){if(this.segmentEnd!==null&&this.segmentEnd!==undefined&&e.detail.currentTime>=this.segmentEnd)this.stopPlayback()},
  stopPlayback(){this.pendingSegment=null;this.segmentEnd=null;if(wx.createVideoContext)wx.createVideoContext('review-player',this).pause()},
  cancel(){if(this.task)this.task.abort()},
  async save(){
    const r=this.data.result
    if(!r || !r.detected || !r.session_id || this.data.busy || this.data.saved)return
    this.setData({busy:true,error:''})
    try {
      const record=await call('/api/session/'+r.session_id+'/finish',{method:'POST'})
      if(this.destroyed)return
      wx.setStorageSync('fitguide.lastReview',record)
      this.setData({saved:true})
      navigate('review')
    }catch(e){if(!this.destroyed)this.setData({error:e.message})}
    finally{if(!this.destroyed)this.setData({busy:false})}
  },
  onHide(){this.stopPlayback()},
  onUnload(){this.destroyed=true;this.stopPlayback();this.cancel()}
})
