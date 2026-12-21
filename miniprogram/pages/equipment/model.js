const flow=require('../../lib/flow')
const {call,navigate}=require('../../lib/api')
const {privacy}=require('../../lib/camera')
const {matches}=require('../../lib/catalog')
const {labels,storeSelection,boxStyle}=require('../../lib/equipment')
const artwork={'杠铃':'barbell','深蹲架':'squat','卧推凳':'bench','哑铃':'dumbbell','单杠':'pullup'}
const names=['BARBELL','SQUAT RACK','BENCH','DUMBBELL','PULL-UP BAR']
const icons=Object.fromEntries(labels.map(name=>[name,'/assets/ui/'+artwork[name]+'.png']))
function choices(selected){return labels.map((name,index)=>({id:name,name,active:selected.includes(name),art:icons[name],kicker:'0'+(index+1)+' / '+names[index],theme:'paper'}))}
module.exports = {
  data:{icons,status:null,checking:false,statusError:'',file:null,busy:false,progress:0,result:null,
    resultMode:false,pending:[],flowLeaving:false,error:'',selected:[],selectedText:'尚未选择',choices:choices([]),recommended:[],expanded:false,selectionOpen:false,fromPlan:false},
  onReady(){flow.ready(this)},
  onLoad(options){flow.enter(this);this.setData({fromPlan:options.source==='plan'});this.check()},
  async check(){
    if(this.data.checking || this.destroyed)return
    this.setData({checking:true,statusError:''})
    try{
      const status=await call('/api/equipment/status',{timeout:6000})
      if(!this.destroyed)this.setData({status})
    }catch(error){
      if(!this.destroyed)this.setData({status:null,statusError:error.status===404 ? '分析服务版本较旧，请联系管理员升级。' : error.message})
    }finally{if(!this.destroyed)this.setData({checking:false})}
  },
  async choose(event){
    if(this.data.busy || this.choosing || this.returning || this._flowLeaving)return
    this.choosing=true
    try{
      await privacy()
      if(this.destroyed)return
      const source=event.currentTarget.dataset.source==='camera'?'camera':'album'
      wx.chooseMedia({count:1,mediaType:['image'],sourceType:[source],sizeType:['compressed'],camera:'back',
        success:result=>{
          if(this.destroyed || !result.tempFiles || !result.tempFiles.length)return
          const file=result.tempFiles[0]
          clearTimeout(this.photoTimer)
          if(file.size>10*1024*1024){this.setData({error:'图片超过 10 MB，请压缩后再选择。'});return}
          // Invalidate image dimensions and detector results whenever the photo changes.
          this.setData({flowFrom:'',returnPhoto:null,file:{path:file.tempFilePath,ratio:75,ready:false},result:null,
            resultMode:true,pending:[],expanded:false,error:'',progress:0},()=>this.recognizeFile())
        },
        fail:error=>{if(!this.destroyed && !/cancel/.test(error.errMsg||''))this.setData({error:'无法打开相机或相册。请在手机「设置→应用→微信→权限」中允许相机和存储/照片，或点右上角···在小程序设置里开启权限后重试。'})},
        complete:()=>{this.choosing=false}})
    }catch(error){this.choosing=false;if(!this.destroyed)this.setData({error:'请先同意隐私说明，再拍照或选择图片。'})}
  },
  imageReady(event){
    if(!this.data.file)return
    const {width,height}=event.detail
    if(!width || !height)return
    const info=wx.getWindowInfo ? wx.getWindowInfo() : wx.getSystemInfoSync()
    const w=Math.min(info.windowWidth*658/750,info.windowHeight*.365*width/height)
    this.setData({'file.ratio':height/width*100,'file.ready':true,'file.frame':'width:'+w+'px;height:'+w*height/width+'px;'})
  },
  imageError(){this.setData({file:null,result:null,error:'图片无法预览，请重新选择。'})},
  async detect(){
    if(!this.data.file || !this.data.status || !this.data.status.configured || this.data.busy)return
    const file=this.data.file,version=this.recognitionVersion||0
    this.setData({busy:true,error:'',result:null,progress:0})
    const task=call('/api/equipment/detect',{timeout:35000,
      upload:{filePath:file.path,name:'image'},
      onProgress:p=>{if(!this.destroyed)this.setData({progress:p.progress})}})
    this.task=task
    try{
      const response=await task
      if(this.destroyed || version!==(this.recognitionVersion||0))return
      const detected=(response.detections || []).map((item,index)=>({...item,id:'box'+index,
        percent:Math.round(item.confidence*100),style:boxStyle(item.box)}))
      const selected=labels.filter(name=>(response.equipment || []).includes(name))
      const result={...response,detections:detected,other_labels:response.other_labels || []}
      this.setData({result,pending:selected,resultMode:true})
    }catch(error){if(!this.destroyed && version===(this.recognitionVersion||0) && !error.aborted)this.setData({error:error.message})}
    finally{if(this.task===task)this.task=null;if(!this.destroyed && version===(this.recognitionVersion||0))this.setData({busy:false})}
  },
  select(selected){this.setData({selected,selectedText:selected.join(' + ')||'尚未选择',choices:choices(selected),recommended:matches(selected)})},
  pickerState(event){this.setData({selectionOpen:!!(event.detail && event.detail.open)})},
  chooseEquipment(event){
    if(this.data.busy)return
    const selected=event.detail && event.detail.selected
    if(!Array.isArray(selected))return
    this.select(labels.filter(name=>selected.includes(name)))
    this.setData({expanded:true,selectionOpen:false})
  },
  recommend(){if(this.data.selected.length)this.setData({expanded:true})},
  train(event){if(!this.data.busy)navigate('live',event.currentTarget.dataset.id)},
  toggle(event){
    if(this.data.busy)return
    const name=event.currentTarget.dataset.name
    if(!labels.includes(name))return
    const selected=this.data.selected
    this.select(selected.includes(name)?selected.filter(x=>x!==name):selected.concat(name))
  },
  cancel(){if(this.task)this.task.abort()},
  use(){
    if(!this.data.selected.length || this.data.busy || this.leaving)return
    this.leaving=true
    storeSelection(this.data.selected)
    const fail=()=>{if(!this.destroyed)this.leaving=false}
    if(this.data.fromPlan)wx.navigateBack({delta:1,fail})
    else flow.go('/pages/plan/plan')
  },
  onShow(){this.leaving=false;flow.show(this)},
  async recognizeFile(){if(!this.data.status)await this.check();if(this.destroyed || !this.data.file || !this.data.resultMode)return;if(!this.data.status || !this.data.status.configured){this.setData({error:this.data.statusError || '器械识别服务暂不可用，可返回通过卡片选择。'});return}this.detect()},
  confirmResult(){
    if(this.data.busy || !this.data.pending.length || this.returning)return
    this.returnResult(true)
  },
  cancelResult(){
    if(this.returning)return
    this.recognitionVersion=(this.recognitionVersion||0)+1
    this.cancel()
    this.returnResult(false)
  },
  returnResult(confirmed){
    const {selected,pending,file}=this.data
    const close=rect=>{
      if(this.destroyed || !this.returning)return
      this.returning=false
      clearTimeout(this.returnTimer)
      if(confirmed)this.select(Array.from(new Set(selected.concat(pending))))
      const returnPhoto=rect && file ? {
        path:file.path, confirmed,
        frame:'left:'+rect.left+'px;top:'+rect.top+'px;width:'+rect.width+'px;height:'+rect.height+'px;'
      } : null
      this.setData({flowFrom:'photo',returnPhoto,busy:false,resultMode:false,pending:[],result:null,file:null,error:''},()=>{
        if(!returnPhoto || this.destroyed)return
        const end=target=>{
          if(this.destroyed || !this.data.returnPhoto)return
          this.setData({'returnPhoto.flight':flow.offset(target,rect),'returnPhoto.moving':true})
        }
        if(confirmed){
          this.createSelectorQuery().selectAll('.selected-chip').boundingClientRect(rows=>{
            end(rows && (rows.find(r=>r.dataset.gear===pending[0]) || rows[0]))
          }).exec()
        }else this.createSelectorQuery().select('.gear-hero').boundingClientRect(end).exec()
        this.photoTimer=setTimeout(()=>{if(!this.destroyed)this.setData({returnPhoto:null})},800)
      })
    }
    this.returning=true
    if(!file || !this.createSelectorQuery)return close(null)
    this.returnTimer=setTimeout(()=>close(null),160)
    this.createSelectorQuery().select('.photo-card').boundingClientRect(close).exec()
  },
  back(){if(this.data.resultMode)this.cancelResult();else flow.back()},
  settings(){navigate('settings')},
  onUnload(){this.destroyed=true;clearTimeout(this.photoTimer);clearTimeout(this.returnTimer);this.cancel()}
}
