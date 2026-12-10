const {items,matches}=require('../../lib/catalog')
const {call}=require('../../lib/api')
const {privacy}=require('../../lib/camera')
const routine=require('../../lib/routine')
const handoff=require('../../lib/equipment')
const readiness=require('../../lib/readiness')
const labels={barbell:'杠铃',rack:'深蹲架',bench:'卧推凳',dumbbell:'哑铃',pullup:'单杠'}
const list=['杠铃','深蹲架','卧推凳','哑铃','单杠']
function decorate(list,selected){return list.map(x=>typeof x==='string'?{id:x,name:x,active:selected.includes(x)}:Object.assign({},x,{active:selected.includes(x.id)}))}
Page({
  data:{equipment:decorate(list,[]),equipmentSelected:[],filtered:false,items:decorate(items,[]),selected:[],
    name:'我的训练计划',target_repetitions:8,sets:3,rest_seconds:60,busy:false,error:'',saved:false,active:null,
    readiness:'normal',readinessChoices:readiness.choices,sessionNote:''},
  onShow(){
    this.setData({active:routine.step(routine.get())})
    const incoming=handoff.takeSelection()
    if(incoming && incoming.length){
      this.equipmentApplied=true
      const next=Array.from(new Set(this.data.equipmentSelected.concat(incoming)))
      this.setData({equipmentSelected:next,equipment:decorate(list,next)})
      this.suggest()
    }
  },
  async onLoad(){
    this.setData({busy:true})
    try {
      const p=await call('/api/plan'), selected=p.exercises||[]
      this.setData({name:p.name,...(this.equipmentApplied ? {} : {selected,items:decorate(items,selected),saved:!!selected.length}),
        target_repetitions:p.target_repetitions,sets:p.sets,rest_seconds:p.rest_seconds})
    }catch(e){this.setData({error:e.message})}
    finally{this.setData({busy:false});this.previewSession()}
  },
  toggleEq(e){
    const id=e.currentTarget.dataset.id, selected=this.data.equipmentSelected
    const next=selected.includes(id)?selected.filter(x=>x!==id):selected.concat(id)
    this.setData({equipmentSelected:next,equipment:decorate(list,next),saved:false})
  },
  recognize(){if(!this.data.busy)wx.navigateTo({url:'/pages/equipment/equipment?source=plan'})},
  async scan(){
    if(this.data.busy || this.scanning)return
    this.scanning=true
    try {
      await privacy()
      wx.scanCode({onlyFromCamera:true,scanType:['qrCode'],success:r=>{
        const m=/^FITGUIDE:GEAR:(barbell|rack|bench|dumbbell|pullup)$/.exec((r.result||'').trim())
        if(!m)return this.setData({error:'没有识别到 FitGuide 器械标签，可手动选择。'})
        const name=labels[m[1]], next=Array.from(new Set(this.data.equipmentSelected.concat(name)))
        this.setData({equipmentSelected:next,equipment:decorate(list,next),saved:false,error:''})
        wx.showToast({title:'已添加'+name,icon:'none'})
      },fail:r=>{if(!/cancel/.test(r.errMsg||''))this.setData({error:'扫码不可用，可以手动选择器械。'})},
      complete:()=>{this.scanning=false}})
    }catch(e){this.scanning=false;this.setData({error:'请先同意隐私说明，也可以手动选择器械。'})}
  },
  suggest(){
    const candidates=matches(this.data.equipmentSelected)
    const selected=candidates.map(x=>x.id)
    this.setData({selected,items:decorate(items,selected),filtered:true,saved:false,error:''})
    this.previewSession()
  },
  toggle(e){
    const id=e.currentTarget.dataset.id, selected=this.data.selected
    const next=selected.includes(id)?selected.filter(x=>x!==id):selected.concat(id)
    this.setData({selected:next,items:decorate(items,next),filtered:false,saved:false})
    this.previewSession()
  },
  edit(e){this.setData({[e.currentTarget.dataset.key]:e.detail.value,saved:false});this.previewSession()},
  chooseReadiness(e){
    const level=e.currentTarget.dataset.id
    if(!this.data.busy && readiness.choices.some(x=>x.id===level)){this.setData({readiness:level});this.previewSession()}
  },
  previewSession(){
    const p=readiness.derive({sets:Number(this.data.sets),exercises:this.data.selected},this.data.readiness)
    this.setData({sessionNote:p?p.sessionNote:'选择动作并保存计划后，可预览本次安排。'})
  },
  async save(){
    const d=this.data
    if(d.busy)return
    if(!d.selected.length)return this.setData({error:'请至少选择一个训练动作。'})
    this.setData({busy:true,error:''})
    try {
      await call('/api/plan',{method:'PUT',data:{name:d.name.trim(),exercises:d.selected,
        target_repetitions:Number(d.target_repetitions),sets:Number(d.sets),rest_seconds:Number(d.rest_seconds)}})
      this.setData({saved:true})
    }catch(e){this.setData({error:e.message})}
    finally{this.setData({busy:false})}
  },
  train(){
    const d=this.data
    if(!d.saved || !d.selected.length)return
    const s=routine.begin({exercises:d.selected,sets:Number(d.sets),target_repetitions:Number(d.target_repetitions),rest_seconds:Number(d.rest_seconds)},d.readiness)
    if(s)wx.navigateTo({url:routine.url(s)})
  },
  resume(){const s=routine.step(routine.get());if(s)wx.navigateTo({url:routine.url(s)})},
  end(){wx.showModal({title:'结束当前计划？',content:'已保存的训练记录会保留。',confirmText:'结束',
    success:r=>{if(r.confirm){routine.end();this.setData({active:null})}}})}
})
