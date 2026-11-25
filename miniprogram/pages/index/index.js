const {items,find} = require('../../lib/catalog')
const {navigate,call} = require('../../lib/api')
Page({
  data:{items, latest:'squat', latestName:items[0].name, connected:null},
  onShow(){
    const latest=find(wx.getStorageSync('fitguide.lastExercise'))
    this.setData({latest:latest.id,latestName:latest.name})
    call('/health',{timeout:2500}).then(x=>this.setData({connected:!!x.pose_engine_available})).catch(()=>this.setData({connected:false}))
  },
  detail(e){ navigate('detail',e.currentTarget.dataset.id || this.data.latest) },
  upload(){navigate('upload',this.data.latest)},
  equipment(){navigate('equipment')},
  plan(){navigate('plan')},
  settings(){navigate('settings')}
})
