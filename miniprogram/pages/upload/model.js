const flow=require('../../lib/flow')
const {qualityItems:items}=require('../../lib/catalog')
const {call,navigate}=require('../../lib/api')
const {privacy}=require('../../lib/camera')
module.exports = {
  data:{items,index:0,exercise:items[0],detail:null,file:null,busy:false,progress:0,result:null,error:'',saved:false,selectionOpen:false,analysisMode:false},
  onReady(){flow.ready(this)},
  onLoad(o){flow.enter(this);const index=Math.max(0,items.findIndex(x=>x.id===o.id));this.setData({exercise:items[index],index,analysisMode:!!o.id&&items.some(x=>x.id===o.id),
    error:o.id&&!items.some(x=>x.id===o.id)?'此动作暂未支持上传评价，请选择杠铃深蹲、杠铃划船或肩上推举。':''})},
  pick(e){if(this.data.busy)return;const index=Number(e.detail.current===undefined?e.detail.value:e.detail.current);if(index===this.data.index || !items[index])return;this.setData({index,exercise:items[index],result:null,saved:false,error:''})},
  pickerState(e){this.setData({selectionOpen:!!e.detail.open})},
  chooseAction(e){if(this.data.busy)return;const index=items.findIndex(x=>x.id===e.detail.id);if(index<0)return;this.setData({index,exercise:items[index],result:null,saved:false,error:''});flow.go('/pages/upload/upload?id='+items[index].id)},
  pickAnother(){
    const pages=getCurrentPages(),previous=pages[pages.length-2]
    const choose=()=>flow.go('/pages/upload/upload',{replace:true})
    if(previous && (previous.data.panel==='upload' || previous.route==='pages/upload/upload' && !previous.data.analysisMode))flow.back('/pages/upload/upload')
    else choose()
  },
  onShow(){flow.show(this)},
  chooseCurrent(){this.chooseAction({detail:{id:this.data.exercise.id}})},
  finding(e){const finding=this.data.result&&this.data.result.quality&&this.data.result.quality.findings[Number(e.currentTarget.dataset.index)];if(finding)this.setData({finding})},
  closeFinding(){this.setData({finding:null})},
  open(e){const id=e.detail && e.detail.id || e.currentTarget.dataset.id;if(!this.data.busy)this.setData({detail:items.find(x=>x.id===id)||this.data.exercise})},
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
            return this.setData({file:null,result:null,error:'肩上推举需要上传短视频。'})
          if(type==='image' && f.size>10*1024*1024)
            return this.setData({file:null,result:null,error:'请选择 10 MB 以内的图片。'})
          if(type==='video' && (f.size>40*1024*1024 || f.duration>this.data.exercise.maxVideoSeconds))
            return this.setData({file:null,result:null,error:'请选择 40 MB 以内、最长 '+this.data.exercise.maxVideoSeconds+' 秒的视频。'})
          this.setData({file:{path:f.tempFilePath,type,duration:f.duration||0},result:null,saved:false,error:''})
        },fail:r=>{if(!this.destroyed && !/cancel/.test(r.errMsg||''))this.setData({error:'无法打开相册，请检查微信的相册权限。'})},
        complete:()=>{this.choosing=false}})
    } catch(e){this.choosing=false;if(!this.destroyed)this.setData({error:'请先同意小程序的隐私说明，再选择媒体。'})}
  },
  async analyze(){
    if(!this.data.file || this.data.busy)return
    const {file,exercise}=this.data
    if(exercise.videoOnly && file.type!=='video')return this.setData({error:'肩上推举需要上传短视频。'})
    if(file.type==='video' && file.duration>exercise.maxVideoSeconds)return this.setData({error:'该动作请上传 '+exercise.maxVideoSeconds+' 秒以内的视频。'})
    this.setData({busy:true,progress:0,error:'',result:null,saved:false})
    const task=call('/api/analyze/'+file.type,{timeout:240000,
      upload:{filePath:file.path,name:file.type,formData:{exercise:exercise.id}},
      onProgress:r=>{if(!this.destroyed)this.setData({progress:r.progress})}})
    this.task=task
    try {const result=await task;if(!this.destroyed)this.setData({result},()=>{
      if(result.quality && wx.pageScrollTo)wx.pageScrollTo({selector:'#feedback',offsetTop:-100,duration:480})
    })}
    catch(e){if(!this.destroyed&&!e.aborted)this.setData({error:e.message})}
    finally {this.task=null;if(!this.destroyed)this.setData({busy:false})}
  },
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
  onUnload(){this.destroyed=true;this.cancel()}
}
