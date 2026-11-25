const {find}=require('../../lib/catalog')
const {navigate}=require('../../lib/api')
Page({
  data:{item:null,playing:false},
  onLoad(o){this.setData({item:find(o.id)})},
  toggle(){this.setData({playing:!this.data.playing})},
  copy(){wx.setClipboardData({data:this.data.item.url})},
  live(){navigate('live',this.data.item.id)},
  upload(){navigate('upload',this.data.item.id)}
})
