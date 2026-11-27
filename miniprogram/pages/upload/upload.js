const {qualityItems:items}=require('../../lib/catalog')
const {call,navigate}=require('../../lib/api')
const {privacy}=require('../../lib/camera')
Page({
  data:{items,index:0,exercise:items[0],file:null,busy:false,progress:0,result:null,error:'',saved:false},
  onLoad(o){const index=Math.max(0,items.findIndex(x=>x.id===o.id));this.setData({exercise:items[index],index,
    error:o.id&&!items.some(x=>x.id===o.id)?'此动作暂未支持上传评价，请选择杠铃深蹲或杠铃划船。':''})},
  pick(e){const index=Number(e.detail.value);this.setData({index,exercise:items[index],result:null,saved:false,error:''})},
  async choose(){
    if(this.data.busy || this.choosing)return
    this.choosing=true
    try {
      await privacy()
      if(this.destroyed)return
      wx.chooseMedia({count:1,mediaType:['image','video'],sourceType:['album'],sizeType:['compressed'],
        success:r=>{
          if(this.destroyed || !r.tempFiles || !r.tempFiles.length)return
          const f=r.tempFiles[0], type=f.fileType || r.type
          if(!['image','video'].includes(type))
            return this.setData({file:null,result:null,error:'请选择一张照片或一段视频。'})
          if(type==='image' && f.size>10*1024*1024)
            return this.setData({file:null,result:null,error:'请选择 10 MB 以内的图片。'})
          if(type==='video' && (f.size>40*1024*1024 || f.duration>90))
            return this.setData({file:null,result:null,error:'请选择 40 MB 以内、最长 90 秒的视频。'})
          this.setData({file:{path:f.tempFilePath,type},result:null,saved:false,error:''})
        },fail:r=>{if(!this.destroyed && !/cancel/.test(r.errMsg||''))this.setData({error:'无法打开相册，请检查微信的相册权限。'})},
        complete:()=>{this.choosing=false}})
    } catch(e){this.choosing=false;if(!this.destroyed)this.setData({error:'请先同意小程序的隐私说明，再选择媒体。'})}
  },
  async analyze(){
    if(!this.data.file || this.data.busy)return
    const {file,exercise}=this.data
    this.setData({busy:true,progress:0,error:'',result:null,saved:false})
    const task=call('/api/analyze/'+file.type,{timeout:180000,
      upload:{filePath:file.path,name:file.type,formData:{exercise:exercise.id}},
      onProgress:r=>{if(!this.destroyed)this.setData({progress:r.progress})}})
    this.task=task
    try {const result=await task;if(!this.destroyed)this.setData({result})}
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
})
