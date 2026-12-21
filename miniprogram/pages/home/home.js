const flow = require('../../lib/flow')
const routine = require('../../lib/routine')
const {tabs} = require('../../lib/ui')

// Equipment is one step deeper than Start, but belongs to the same tab.
const panels = ['home','equipment',...tabs.slice(1).map(item=>item.page)]
function scene(panel) {
  const position = panels.indexOf(panel)
  return {panel,position,tab:Math.max(0,position-1),pushed:false,locked:false}
}

Page({
  data:{...scene('home'),slots:{},moving:false,warm:false,entrance:false,active:null},
  onLoad(options={}) {
    flow.enter(this)
    const tab = tabs[Number(options.tab)] || tabs[0]
    this.setData({...scene(tab.page),entrance:!!options.entrance})
  },
  onReady() {
    flow.ready(this)
    // Build the inactive views outside the initial paint and outside the tap handler.
    wx.nextTick(()=>{if (!this.destroyed) this.setData({warm:true})})
  },
  onShow() {
    flow.show(this)
    this.setData({active:routine.step(routine.get())})
    if (this.pendingTab) {
      this.openPanel(this.pendingTab)
      this.pendingTab = null
    }
  },
  onHide() {
    // A hidden WebView can cancel transitionend. Keep only the chosen scene.
    if (this.data.moving) this.setData({moving:false,slots:{}})
  },
  onUnload() {this.destroyed=true},
  currentPanel() {
    return this.data.panel==='home' ? this : this.selectComponent('#'+this.data.panel)
  },
  navState({detail}) {
    if (detail.name!==this.data.panel) return
    if (detail.pushed!==this.data.pushed || detail.locked!==this.data.locked)
      this.setData({pushed:detail.pushed,locked:detail.locked})
  },
  switchTab({detail}) {
    const tab=tabs[detail.index]
    if (tab) this.openPanel(tab.page)
  },
  openPanel(name) {
    if (this._flowLeaving || this.data.locked || this.data.pushed ||
        this.data.panel===name || !panels.includes(name)) return
    // Move one strip. Never reposition a view that's still on screen. A second
    // tap can reverse the strip or extend it, without waiting for the first.
    const {panel,position,moving}=this.data
    const slots=moving ? {...this.data.slots} : {[panel]:0}
    if (slots[name]===undefined) {
      const used=Object.values(slots)
      slots[name]=panels.indexOf(name)>position ? Math.max(...used)+1 : Math.min(...used)-1
    }
    this.setData({...scene(name),slots,moving:true,warm:true,entrance:false,flowFrom:'',motionPhase:''})
  },
  settle(event) {
    if (event.target.id!=='track' || !this.data.moving) return
    // Rebase both offsets together, restoring viewport-fixed sheets and controls.
    this.setData({slots:{},moving:false})
  },
  start() {
    if (this.data.panel!=='home' || this._flowLeaving) return
    if (!this.data.active) return this.openPanel('equipment')
    wx.showActionSheet({itemList:['继续当前训练','重新选择器械'],success:r=>{
      if (r.tapIndex===0) return flow.go(routine.guideUrl(this.data.active))
      routine.end()
      this.setData({active:null})
      const gear=this.selectComponent('#equipment')
      if (gear) gear.select([])
      this.openPanel('equipment')
    }})
  }
})
