const {find,items}=require('../../lib/catalog')
const {navigate}=require('../../lib/api')
Page({
  data:{item:null,playing:false,trainable:true},
  onLoad(o){this.setData({item:find(o.id),trainable:items.some(x=>x.id===o.id)})},
  toggle(){this.setData({playing:!this.data.playing})},
  copy(){if(this.data.item.url)wx.setClipboardData({data:this.data.item.url})},
  live(){navigate('live',this.data.item.id)},
  upload(){navigate('upload',this.data.item.id)}
})
