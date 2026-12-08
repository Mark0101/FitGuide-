const {call,navigate}=require('../../lib/api')
const {privacy}=require('../../lib/camera')
const {matches}=require('../../lib/catalog')
const {labels,storeSelection,boxStyle}=require('../../lib/equipment')
const artwork={'杠铃':'barbell','深蹲架':'squat','卧推凳':'bench','哑铃':'dumbbell','单杠':'pullup'}
function choices(selected){return labels.map((name,index)=>({id:name,name,active:selected.includes(name),art:'/assets/ui/'+artwork[name]+'.png',theme:index%2?'paper':'lilac'}))}
Page({
  data:{status:null,checking:false,statusError:'',file:null,busy:false,progress:0,result:null,
    error:'',selected:[],selectedText:'尚未选择',choices:choices([]),recommended:[],expanded:false,selectionOpen:false,fromPlan:false},
  onLoad(options){this.setData({fromPlan:options.source==='plan'});this.check()},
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
    if(this.data.busy || this.choosing)return
    this.choosing=true
    try{
      await privacy()
      if(this.destroyed)return
      const source=event.currentTarget.dataset.source==='camera'?'camera':'album'
      wx.chooseMedia({count:1,mediaType:['image'],sourceType:[source],sizeType:['compressed'],camera:'back',
        success:result=>{
          if(this.destroyed || !result.tempFiles || !result.tempFiles.length)return
          const file=result.tempFiles[0]
          if(file.size>10*1024*1024){this.setData({error:'图片超过 10 MB，请压缩后再选择。'});return}
          // Invalidate image dimensions and detector results whenever the photo changes.
          this.setData({file:{path:file.tempFilePath,ratio:75,ready:false},result:null,
            selected:[],selectedText:'尚未选择',choices:choices([]),recommended:[],expanded:false,error:'',progress:0})
        },
        fail:error=>{if(!this.destroyed && !/cancel/.test(error.errMsg||''))this.setData({error:'无法打开相机或相册。请在手机「设置→应用→微信→权限」中允许相机和存储/照片，或点右上角···在小程序设置里开启权限后重试。'})},
        complete:()=>{this.choosing=false}})
    }catch(error){this.choosing=false;if(!this.destroyed)this.setData({error:'请先同意隐私说明，再拍照或选择图片。'})}
  },
  imageReady(event){
    if(!this.data.file)return
    const {width,height}=event.detail
    if(!width || !height)return
    this.setData({'file.ratio':height/width*100,'file.ready':true})
  },
  imageError(){this.setData({file:null,result:null,error:'图片无法预览，请重新选择。'})},
  async detect(){
    if(!this.data.file || !this.data.status || !this.data.status.configured || this.data.busy)return
    const file=this.data.file
    this.setData({busy:true,error:'',result:null,progress:0})
    const task=call('/api/equipment/detect',{timeout:35000,
      upload:{filePath:file.path,name:'image'},
      onProgress:p=>{if(!this.destroyed)this.setData({progress:p.progress})}})
    this.task=task
    try{
      const response=await task
      if(this.destroyed)return
      const detected=(response.detections || []).map((item,index)=>({...item,id:'box'+index,
        percent:Math.round(item.confidence*100),style:boxStyle(item.box)}))
      const selected=labels.filter(name=>(response.equipment || []).includes(name))
      const result={...response,detections:detected,other_labels:response.other_labels || []}
      this.setData({result})
      this.select(selected)
    }catch(error){if(!this.destroyed && !error.aborted)this.setData({error:error.message})}
    finally{if(this.task===task)this.task=null;if(!this.destroyed)this.setData({busy:false})}
  },
  select(selected){this.setData({selected,selectedText:selected.join(' + ')||'尚未选择',choices:choices(selected),recommended:matches(selected)})},
  pickerState(event){this.setData({selectionOpen:!!(event.detail && event.detail.open)})},
  chooseEquipment(event){
    if(this.data.busy)return
    const selected=event.detail && event.detail.selected
    if(!Array.isArray(selected))return
    this.select(labels.filter(name=>selected.includes(name)))
    this.setData({expanded:true,selectionOpen:false},()=>{
      if(!this.destroyed && wx.pageScrollTo)wx.pageScrollTo({selector:'#recommended-actions',duration:260})
    })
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
    else wx.redirectTo({url:'/pages/plan/plan',fail})
  },
  settings(){navigate('settings')},
  onUnload(){this.destroyed=true;this.cancel()}
})
