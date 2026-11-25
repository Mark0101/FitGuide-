const assert = require('node:assert/strict')
const path = require('node:path')

const configFile = path.resolve(__dirname, '../miniprogram/config.js')
const apiFile = path.resolve(__dirname, '../miniprogram/lib/api.js')
function loadApi(mode, wx, baseUrl) {
  const previous = require.cache[configFile]
  require.cache[configFile] = { id: configFile, filename: configFile, loaded: true,
    exports: { BASE_URL: baseUrl || (mode === 'wechat' ? 'https://fitguide.example.com' : 'http://127.0.0.1:8000'), AUTH_MODE: mode } }
  delete require.cache[apiFile]
  global.wx = wx
  const api = require(apiFile)
  if (previous) require.cache[configFile] = previous
  else delete require.cache[configFile]
  return api
}

async function test() {
  const storage = new Map([['fitguide.connection.v2', { url: 'http://old-computer:8000', token: 'old-secret' }]])
  let loginCount = 0
  const resourceRequests = []
  let upload, progressHandler
  const wx = {
    getStorageSync: key => storage.get(key),
    setStorageSync: (key, value) => storage.set(key, value),
    login: opts => opts.success({ code: 'code-' + ++loginCount }),
    request(opts) {
      if (opts.url.endsWith('/api/auth/wechat')) {
        assert.equal(opts.method, 'POST')
        assert.deepEqual(opts.data, { code: 'code-' + loginCount })
        opts.success({ statusCode: 200, data: { token: 'token-' + loginCount } })
      } else {
        resourceRequests.push(opts)
        opts.success({ statusCode: resourceRequests.length === 1 ? 401 : 200, data: { ok: true } })
      }
      return { abort: () => opts.fail({ errMsg: 'request:fail abort' }) }
    },
    uploadFile(opts) {
      upload = opts
      return { onProgressUpdate: fn => { progressHandler = fn },
        abort: () => opts.fail({ errMsg: 'uploadFile:fail abort' }) }
    }
  }
  const cloud = loadApi('wechat', wx)
  assert.deepEqual(cloud.connection(), { url: 'https://fitguide.example.com', token: '' })
  cloud.setConnection({ url: 'http://ignored', token: 'ignored' })
  assert.equal(storage.get('fitguide.connection.v2').token, 'old-secret')
  assert.deepEqual(await cloud.call('/health'), { ok: true })
  assert.equal(loginCount, 2)
  assert.equal(resourceRequests.length, 2)
  assert.ok(resourceRequests.every(request => request.url === 'https://fitguide.example.com/health'))
  assert.deepEqual(resourceRequests.map(request => request.header['X-FitGuide-Key']), ['token-1', 'token-2'])

  const progress = []
  const uploaded = cloud.call('/api/equipment/detect', {
    upload: { filePath: 'photo.jpg', name: 'image', url: 'https://wrong.example.com',
      header: { 'X-FitGuide-Key': 'wrong-token', 'X-Upload': 'yes' } },
    onProgress: value => progress.push(value.progress)
  })
  await new Promise(setImmediate)
  assert.equal(upload.url, 'https://fitguide.example.com/api/equipment/detect')
  assert.equal(upload.header['X-FitGuide-Key'], 'token-2')
  assert.equal(upload.header['X-Upload'], 'yes')
  progressHandler({ progress: 70 })
  upload.success({ statusCode: 200, data: '{"detected":true}' })
  assert.deepEqual(await uploaded, { detected: true })
  assert.deepEqual(progress, [70])

  const cancelled = cloud.call('/api/equipment/detect', { upload: { filePath: 'photo.jpg', name: 'image' } })
  await new Promise(setImmediate)
  cancelled.abort()
  await assert.rejects(cancelled, error => error.aborted === true)

  const localRequests = []
  const local = loadApi('local', {
    getStorageSync: key => storage.get(key),
    setStorageSync: (key, value) => storage.set(key, value),
    request(opts) {
      localRequests.push(opts)
      opts.success({ statusCode: 200, data: { ok: true } })
      return { abort() {} }
    }
  })
  assert.deepEqual(await local.call('/health'), { ok: true })
  assert.equal(localRequests[0].url, 'http://old-computer:8000/health')
  assert.equal(localRequests[0].header['X-FitGuide-Key'], 'old-secret')
  local.setConnection({ url: 'http://new-computer:8000', token: 'new-secret' })
  assert.equal(local.connection().token, 'new-secret')
  const insecure = loadApi('wechat', { login() { throw new Error('should not login') } }, 'http://fitguide.example.com')
  await assert.rejects(insecure.call('/health'), /HTTPS/)
  console.log('Mini Program local and WeChat auth, retry, upload progress, abort: OK')
}

test().catch(error => { console.error(error); process.exitCode = 1 })
