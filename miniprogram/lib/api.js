const { BASE_URL, AUTH_MODE } = require('../config')
const key = 'fitguide.connection.v2'
const cloud = AUTH_MODE === 'wechat'
let token = ''
let authenticating = null
function connection() { return cloud ? { url: BASE_URL, token: '' } : (wx.getStorageSync(key) || { url: BASE_URL, token: '' }) }
function setConnection(value) { if (!cloud) wx.setStorageSync(key, value) }
function message(body, status) {
  return (body && typeof body.detail === 'string') ? body.detail :
    (status === 422 ? '请检查填写的内容' : '分析服务暂时不可用，请稍后重试')
}
function cancelled() {
  return Object.assign(new Error('请求已取消'), { aborted: true })
}
function wechatToken(stale) {
  if (!/^https:\/\/[^/]+/i.test(BASE_URL)) return Promise.reject(new Error('云端服务地址必须使用 HTTPS'))
  if (stale && token === stale) token = ''
  if (token) return Promise.resolve(token)
  if (authenticating) return authenticating
  authenticating = new Promise((resolve, reject) => {
    wx.login({
      success(login) {
        if (!login || !login.code) return reject(new Error('微信登录失败，请重试'))
        wx.request({
          url: BASE_URL + '/api/auth/wechat', method: 'POST', timeout: 12000,
          header: { 'content-type': 'application/json' }, data: { code: login.code },
          success(res) {
            if (res.statusCode >= 200 && res.statusCode < 300 && res.data && typeof res.data.token === 'string' && res.data.token)
              resolve(res.data.token)
            else reject(new Error(message(res.data, res.statusCode)))
          },
          fail() { reject(new Error('微信登录连接失败，请稍后重试')) }
        })
      },
      fail() { reject(new Error('微信登录失败，请重试')) }
    })
  }).then(value => { token = value; authenticating = null; return value },
    error => { authenticating = null; throw error })
  return authenticating
}
function call(path, options) {
  options = options || {}
  const cfg = cloud ? connection() : (options.connection || connection())
  let task
  let aborted = false
  function send(accessToken) {
    return new Promise((resolve, reject) => {
      const callbacks = {
        url: cfg.url + path, timeout: options.timeout || 12000,
        header: Object.assign({}, options.header || {}, {'X-FitGuide-Key': accessToken}),
        success(res) {
          let body = res.data
          if (options.upload && typeof body === 'string') {
            try { body = JSON.parse(body) } catch (e) { body = null }
          }
          if (res.statusCode >= 200 && res.statusCode < 300 && body !== null) resolve(body)
          else reject(Object.assign(new Error(message(body, res.statusCode)), { status: res.statusCode }))
        },
        fail(e) {
          const err = new Error('连接中断，请检查分析服务和手机网络')
          err.aborted = /abort/.test(e.errMsg || '')
          reject(err)
        }
      }
      task = options.upload
        ? wx.uploadFile(Object.assign({}, options.upload, callbacks,
          { header: Object.assign({}, options.upload.header || {}, callbacks.header) }))
        : wx.request(Object.assign(callbacks, { method: options.method || 'GET', data: options.data }))
      if (task && options.onProgress && task.onProgressUpdate) task.onProgressUpdate(options.onProgress)
      if (aborted && task) task.abort()
    })
  }
  const promise = cloud ? (async () => {
    for (let attempt = 0, stale = ''; attempt < 2; attempt++) {
      if (aborted) throw cancelled()
      let accessToken
      try { accessToken = await wechatToken(stale) }
      catch (error) { if (aborted) throw cancelled(); throw error }
      if (aborted) throw cancelled()
      try { return await send(accessToken) }
      catch (error) {
        if (aborted) throw cancelled()
        if (error.status !== 401 || attempt) throw error
        stale = accessToken
      }
    }
  })() : send(cfg.token || '')
  promise.abort = () => { aborted = true; if (task) task.abort() }
  return promise
}
function navigate(page, id) {
  wx.navigateTo({url: '/pages/' + page + '/' + page + (id ? '?id=' + encodeURIComponent(id) : '')})
}
module.exports = { call, connection, setConnection, navigate }
