App({
  onLaunch() {
    /* fitguide-onboard-hook:begin */
    // 首次进入引导：还没填过身高/体重/年龄，先去资料页
    try {
      if (!wx.getStorageSync('fitguide_plan')) {
        setTimeout(() => wx.reLaunch({ url: '/pages/onboard/onboard' }), 0)
      }
    } catch (e) {}
    /* fitguide-onboard-hook:end */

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
