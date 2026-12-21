const flow=require('../../lib/flow')
const {items,matches}=require('../../lib/catalog')
const {call}=require('../../lib/api')
const {privacy}=require('../../lib/camera')
const routine=require('../../lib/routine')
const handoff=require('../../lib/equipment')
const onboarding=require('../../lib/onboarding')
const labels={barbell:'杠铃',rack:'深蹲架',bench:'卧推凳',dumbbell:'哑铃',pullup:'单杠'}
const list=['杠铃','深蹲架','卧推凳','哑铃','单杠']
function decorate(list,selected){return list.map(x=>typeof x==='string'?{id:x,name:x,active:selected.includes(x)}:Object.assign({},x,{active:selected.includes(x.id)}))}
Page({
  data:{equipment:decorate(list,[]),equipmentSelected:[],filtered:false,items:decorate(items,[]),selected:[],
    name:'我的训练计划',target_repetitions:8,sets:3,rest_seconds:60,busy:false,error:'',saved:false,active:null,checks:{target_repetitions:true,sets:true,rest_seconds:true}},
  onShow(){
    flow.show(this)
    this.setData({active:routine.step(routine.get())})
    const incoming=handoff.takeSelection()
    if(incoming && incoming.length){
      this.equipmentApplied=true
      const next=incoming.slice()
      this.setData({equipmentSelected:next,equipment:decorate(list,next)})
      this.suggest()
    }
  },
  applyDraft(){
    const p=onboarding.draft()
    if(!p)return
    const selected=this.equipmentApplied?matches(this.data.equipmentSelected).map(x=>x.id):p.exercises;this.setData({...p,selected,items:decorate(items,selected),saved:false,draftApplied:true,error:''})
    onboarding.consumed()
  },
  profile(){if(!this.data.busy)wx.navigateTo({url:'/pages/profile/profile'})},
  onReady(){flow.ready(this)},
  async onLoad(){
    flow.enter(this)
    const recommended=onboarding.recommendation()
    const defaults=recommended?{target_repetitions:recommended.target_repetitions,sets:recommended.sets,rest_seconds:recommended.rest_seconds}:null
    this.setData({busy:true,...defaults})
    try {
      const p=await call('/api/plan'), selected=p.exercises||[]
      if(this.destroyed)return
      this.setData({name:p.name,...(this.equipmentApplied ? {} : {selected,items:decorate(items,selected),saved:!!selected.length}),
        ...(defaults || {target_repetitions:p.target_repetitions,sets:p.sets,rest_seconds:p.rest_seconds})})
    }catch(e){if(!this.destroyed)this.setData({error:e.message})}
    finally{if(!this.destroyed){this.setData({busy:false});this.applyDraft();if(defaults)this.setData(defaults)}}
  },
  toggleEq(e){
    const id=e.currentTarget.dataset.id, selected=this.data.equipmentSelected
    if(selected.includes(id)&&selected.length===1)return wx.showToast({title:'至少保留一个动作',icon:'none'});const next=selected.includes(id)?selected.filter(x=>x!==id):selected.concat(id)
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
  },
  toggle(e){
    const id=e.currentTarget.dataset.id, selected=this.data.selected
    if(selected.includes(id) && selected.length===1)return wx.showToast({title:'至少保留一个动作',icon:'none'})
    const next=selected.includes(id)?selected.filter(x=>x!==id):selected.concat(id)
    this.setData({selected:next,items:decorate(items,next),filtered:false,saved:false})
  },
  edit(e){const key=e.currentTarget.dataset.key;this.setData({[key]:e.detail.value,['checks.'+key]:false,saved:false,error:''})},focus(e){this.setData({['checks.'+e.currentTarget.dataset.key]:false})},blur(e){const key=e.currentTarget.dataset.key;this.setData({['checks.'+key]:this.validField(key,this.data[key])})},validField(key,value){const limits={target_repetitions:[1,50],sets:[1,12],rest_seconds:[0,600]},n=Number(value),range=limits[key];return String(value).trim()!==''&&Number.isInteger(n)&&n>=range[0]&&n<=range[1]},async confirm(){if(this.data.busy)return;await this.save();if(this.data.saved)this.train()},back(){flow.back('/pages/equipment/equipment')},
  async save(){
    const d=this.data
    if(d.busy)return
    if(!d.selected.length)return this.setData({error:'请至少选择一个训练动作。'});if(!['target_repetitions','sets','rest_seconds'].every(k=>this.validField(k,d[k])))return this.setData({error:'每组次数需为1–50，组数1–12，休息0–600秒，请填写整数。'})
    this.setData({busy:true,error:''})
    try {
      await call('/api/plan',{method:'PUT',data:{name:d.name.trim(),exercises:d.selected,
        target_repetitions:Number(d.target_repetitions),sets:Number(d.sets),rest_seconds:Number(d.rest_seconds)}})
      if(this.destroyed)return
      this.setData({saved:true})
    }catch(e){if(!this.destroyed)this.setData({error:e.message})}
    finally{if(!this.destroyed)this.setData({busy:false})}
  },
  train(){
    const d=this.data
    if(this.destroyed || !d.saved || !d.selected.length)return
    const s=routine.begin({exercises:d.selected,sets:Number(d.sets),target_repetitions:Number(d.target_repetitions),rest_seconds:Number(d.rest_seconds)})
    flow.go(routine.guideUrl(s))
  },
  onUnload(){this.destroyed=true},
  resume(){const s=routine.step(routine.get());if(s)wx.navigateTo({url:routine.url(s)})},
  end(){wx.showModal({title:'结束当前计划？',content:'已保存的训练记录会保留。',confirmText:'结束',
    success:r=>{if(r.confirm){routine.end();this.setData({active:null})}}})}
})
