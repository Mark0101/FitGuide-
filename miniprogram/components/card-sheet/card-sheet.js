const DURATION=220
const DRAG_FRAME=32
const DISMISS_DISTANCE=80

Component({
  properties:{open:{type:Boolean,value:false,observer(value){this.syncOpen(value)}}},
  data:{mounted:false,shown:false,dragging:false,dragY:0},
  lifetimes:{
    attached(){this.isDetached=false;if(this.data.open && !this.data.mounted)this.syncOpen(true)},
    detached(){this.isDetached=true;this.motionVersion=(this.motionVersion||0)+1;this.clearTimers();this.gesture=null}
  },
  methods:{
    noop(){},
    clearTimers(){
      for(const name of ['enterTimer','closeTimer','dragTimer']){clearTimeout(this[name]);this[name]=null}
    },
    isCurrent(version){return !this.isDetached && version===this.motionVersion},
    syncOpen(open){
      if(this.isDetached)return
      this.clearTimers()
      const version=this.motionVersion=(this.motionVersion||0)+1
      this.closing=false;this.closeSent=false;this.gesture=null
      if(!open){this.setData({mounted:false,shown:false,dragging:false,dragY:0});return}
      this.setData({mounted:true,shown:false,dragging:false,dragY:0},()=>{
        if(!this.isCurrent(version))return
        this.enterTimer=setTimeout(()=>{
          this.enterTimer=null
          if(!this.isCurrent(version) || !this.data.open)return
          this.shownAt=Date.now()
          this.setData({shown:true})
        },20)
      })
    },
    close(){
      if(this.isDetached || this.closing || !this.data.mounted)return
      this.clearTimers()
      const version=this.motionVersion=(this.motionVersion||0)+1
      this.closing=true;this.gesture=null
      this.setData({shown:false,dragging:false,dragY:0},()=>{
        if(!this.isCurrent(version))return
        // Keep the parent's slot content until the exit transition has finished.
        this.closeTimer=setTimeout(()=>{
          this.closeTimer=null
          if(!this.isCurrent(version))return
          this.setData({mounted:false},()=>{
            if(!this.isCurrent(version) || this.closeSent)return
            this.closeSent=true;this.closing=false
            this.triggerEvent('close')
          })
        },DURATION)
      })
    },
    touchStart(e){
      const touch=e.touches && e.touches[0]
      if(!touch || this.isDetached || this.closing || !this.data.shown || Date.now()-this.shownAt<DURATION)return
      clearTimeout(this.dragTimer);this.dragTimer=null
      this.gesture={startY:touch.clientY,offset:0}
      this.lastDragAt=Date.now()-DRAG_FRAME
      this.setData({dragging:true})
    },
    applyDrag(){
      if(!this.gesture || this.closing || !this.data.shown)return
      this.lastDragAt=Date.now()
      this.setData({dragY:this.gesture.offset})
    },
    touchMove(e){
      const touch=e.touches && e.touches[0]
      if(!touch || !this.gesture || this.closing)return
      this.gesture.offset=Math.max(0,Math.min(360,touch.clientY-this.gesture.startY))
      const elapsed=Date.now()-this.lastDragAt
      if(elapsed>=DRAG_FRAME){clearTimeout(this.dragTimer);this.dragTimer=null;this.applyDrag();return}
      if(!this.dragTimer){
        const version=this.motionVersion
        this.dragTimer=setTimeout(()=>{
          this.dragTimer=null
          if(this.isCurrent(version))this.applyDrag()
        },DRAG_FRAME-elapsed)
      }
    },
    touchEnd(e){
      if(!this.gesture || this.closing)return
      const touch=e.changedTouches && e.changedTouches[0]
      const offset=touch?Math.max(0,touch.clientY-this.gesture.startY):this.gesture.offset
      clearTimeout(this.dragTimer);this.dragTimer=null;this.gesture=null
      if(offset>=DISMISS_DISTANCE)this.close()
      else this.setData({dragging:false,dragY:0})
    },
    touchCancel(){
      clearTimeout(this.dragTimer);this.dragTimer=null;this.gesture=null
      if(this.data.mounted && !this.closing)this.setData({dragging:false,dragY:0})
    }
  }
})
