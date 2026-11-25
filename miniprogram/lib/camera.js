function sizeFrame(frame, limit) {
  const w = frame.width, h = frame.height
  if (!w || !h || !frame.data || frame.data.byteLength !== w*h*4) return null
  const ratio = Math.min(1, limit / Math.max(w,h))
  const width = Math.round(w*ratio), height = Math.round(h*ratio)
  if (Math.min(width,height)<64) return null
  if (width === w && height === h) return {width,height,data:frame.data}
  const src = new Uint8Array(frame.data), output = new Uint8Array(width*height*4)
  for (let y=0; y<height; y++) {
    const row = Math.min(h-1,Math.floor((y+.5)*h/height))*w
    for (let x=0, j=y*width*4; x<width; x++,j+=4) {
      const i=(row+Math.min(w-1,Math.floor((x+.5)*w/width)))*4
      output[j]=src[i]; output[j+1]=src[i+1]; output[j+2]=src[i+2]; output[j+3]=255
    }
  }
  return {width,height,data:output.buffer}
}
function privacy() {
  if (!wx.requirePrivacyAuthorize) return Promise.resolve()
  return new Promise((resolve,reject)=>{
    wx.requirePrivacyAuthorize({
      success: resolve,
      fail: reject
    })
  })
}
module.exports={sizeFrame,privacy}
