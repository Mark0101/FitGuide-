const {call,navigate}=require('../../lib/api')
const {recordView}=require('../../lib/ui')
Page({
  data:{records:[],recordIndex:0,selectionOpen:false,selectedRecord:null,busy:false,error:''},
  onShow(){if(!this.data.selectionOpen)this.load()},
  async load(){
    if(this.data.busy)return
    this.setData({busy:true,error:''})
    try{
      const rows=await call('/api/sessions')
      const current=this.data.records[this.data.recordIndex]
      const records=rows.map((r,i)=>{
        const view=recordView(r),id=r.session_id||String(i)
        return {...view,id,key:id,name:view.title}
      })
      const recordIndex=Math.max(0,current?records.findIndex(record=>record.id===current.id):0)
      if(!this.destroyed)this.setData({records,recordIndex})
    }catch(e){if(!this.destroyed)this.setData({error:e.message})}
    finally{if(!this.destroyed)this.setData({busy:false})}
  },
  pickerState(e){this.setData({selectionOpen:!!e.detail.open})},
  chooseRecord(e){
    const index=Number(e.detail.current)
    if(!Number.isInteger(index) || !this.data.records[index])return
    this.setData({recordIndex:index})
    this.open({currentTarget:{dataset:{index}}})
  },
  open(e){const record=this.data.records[Number(e.currentTarget.dataset.index)];if(record)this.setData({selectedRecord:record})},
  close(){this.setData({selectedRecord:null})},
  dismiss(){const sheet=this.selectComponent('#history-sheet');if(sheet)sheet.close();else this.close()},
  again(){
    const record=this.data.selectedRecord
    if(!record)return
    wx.setStorageSync('fitguide.lastReview',record)
    this.close()
    if(record.quality)wx.navigateTo({url:'/pages/upload/upload?id='+record.exercise+(record.analysis_mode==='local'?'&mode=local':'')})
    else navigate('live',record.exercise)
  },
  train(){navigate('train')},
  plan(){navigate('plan')},
  onUnload(){this.destroyed=true}
})
