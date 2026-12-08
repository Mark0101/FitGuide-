const model=require('../../utils/plan_model')
const onboard=require('../../lib/onboarding')
Page({
 data:{age:'',height:'',weight:'',adult:false,youth:false,error:''},
 edit(e){const field=e.currentTarget.dataset.field;if(!['age','height','weight'].includes(field))return
  const patch={[field]:e.detail.value,error:''}
  if(field==='age'){const a=Number(e.detail.value);patch.adult=Number.isInteger(a)&&a>=18&&a<=100;patch.youth=Number.isInteger(a)&&a>=10&&a<18;if(!patch.adult){patch.height='';patch.weight=''}}
  this.setData(patch)
 },
 submit(){try{
  if(!this.data.age || (this.data.adult && (!this.data.height || !this.data.weight)))throw new Error('请填写所需资料，或选择暂时跳过')
  const result=model.buildPlan(this.data.height,this.data.weight,this.data.age)
  onboard.save(result)
  wx.redirectTo({url:result.plan?'/pages/plan/plan':'/pages/equipment/equipment'})
 }catch(e){this.setData({error:e.message||'请检查输入'})}},
 skip(){wx.redirectTo({url:'/pages/equipment/equipment'})}
})
