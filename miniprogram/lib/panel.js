// Reuse each standalone page's handlers in the persistent home view.
// Mount the view once, but only start requests when its tab is visible.
module.exports = function panel(name, definition) {
  const {data, onLoad, onShow, onUnload, onReady, ...methods} = definition
  function activate() {
    if (!this.attachedPanel || !this.data.visible) return
    if (!this.loadedPanel) {
      this.loadedPanel = true
      if (onLoad) onLoad.call(this, {})
    }
    if (onShow) onShow.call(this)
  }
  return {
    options: {styleIsolation:'apply-shared'},
    properties: {visible:Boolean},
    data,
    methods,
    lifetimes: {
      attached() {
        this.panelName = name
        this.attachedPanel = true
        activate.call(this)
      },
      detached() {
        this.attachedPanel = false
        if (onUnload) onUnload.call(this)
      }
    },
    pageLifetimes: {show:activate},
    observers: {
      visible:activate,
      'visible,selectionOpen,resultMode,mounted,busy,detail,finding'(visible, picking, result, mounted, busy, detail, finding) {
        if (!this.attachedPanel || !visible) return
        this.triggerEvent('navstate', {
          name,
          pushed:!!(picking || result || mounted || detail || finding),
          locked:!!busy && name !== 'logs'
        })
      }
    }
  }
}
