const {items,find}=require('../../lib/catalog')
const {navigate}=require('../../lib/api')
Page({
  data:{items,index:0,exercise:items[0],detail:null,playing:false,selectionOpen:false},
  onLoad(o){const item=find(o.id||wx.getStorageSync('fitguide.lastExercise'));const index=Math.max(0,items.findIndex(x=>x.id===item.id));this.setData({index,exercise:items[index]})},
  pick(e){const index=e.detail.current;if(index===this.data.index || !items[index])return;this.setData({index,exercise:items[index],playing:false})},
  pickerState(e){this.setData({selectionOpen:!!e.detail.open})},
  chooseAction(e){const index=items.findIndex(x=>x.id===e.detail.id);if(index<0)return;this.setData({index,exercise:items[index],detail:null,playing:false});navigate('live',items[index].id)},
  open(e){const id=e.detail && e.detail.id || e.currentTarget.dataset.id;const item=items.find(x=>x.id===id)||this.data.exercise;this.setData({detail:item,playing:false})},
  close(){this.setData({detail:null,playing:false})},
  dismiss(){const sheet=this.selectComponent('#action-sheet');if(sheet)sheet.close();else this.close()},
  toggle(){this.setData({playing:!this.data.playing})},
  copy(){if(this.data.detail)wx.setClipboardData({data:this.data.detail.url})},
  start(){const item=this.data.detail||this.data.exercise;this.close();navigate('live',item.id)},
  plan(){navigate('plan')}
})
