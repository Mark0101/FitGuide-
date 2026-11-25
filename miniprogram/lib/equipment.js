const labels=['杠铃','深蹲架','卧推凳','哑铃','单杠']
const key='fitguide.pendingEquipment.v3'
function storeSelection(selected){
  wx.setStorageSync(key,{labels:labels.filter(x=>selected.includes(x)),created:Date.now()})
}
function takeSelection(){
  const value=wx.getStorageSync(key)
  if(!value)return null
  wx.removeStorageSync(key)
  if(!Array.isArray(value.labels) || !Number.isFinite(value.created) || Date.now()-value.created>10*60*1000)return null
  return labels.filter(x=>value.labels.includes(x))
}
function boxStyle(box){
  if(!box)return ''
  return 'left:'+(box.x*100)+'%;top:'+(box.y*100)+'%;width:'+(box.width*100)+'%;height:'+(box.height*100)+'%;'
}
module.exports={labels,storeSelection,takeSelection,boxStyle}
