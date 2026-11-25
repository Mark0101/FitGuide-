App({
  onLaunch() {
    if (!wx.onNeedPrivacyAuthorization) return
    wx.onNeedPrivacyAuthorization(resolve => {
      const pages = getCurrentPages()
      const page = pages[pages.length-1]
      const dialog = page && page.selectComponent('#privacy')
      if (dialog) dialog.open(resolve)
      else resolve({event:'disagree'})
    })
  }
})
