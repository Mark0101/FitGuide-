const api=require('../../lib/api')
const cloud=require('../../config').AUTH_MODE==='wechat'
Page({
  data:{url:'',token:'',cloud,busy:false,feedback:'',ok:false,equipment:null},
  onLoad(){require('../../lib/flow').enter(this);this.setData(api.connection())},
  change(e){this.setData({[e.currentTarget.dataset.key]:e.detail.value,feedback:''})},
  async connect(){
    if(this.data.busy)return
    const url=this.data.url.trim().replace(/\/+$/,'')
    if(!cloud && !/^https?:\/\/[a-z\d.-]+(?::\d{1,5})?$/i.test(url))
      return this.setData({feedback:'请输入完整服务地址，例如 http://192.168.1.20:8000',ok:false})
    this.setData({busy:true,feedback:''})
    const cfg={url,token:this.data.token.trim()}
    try {
      const result=await api.call('/health',cloud ? {timeout:5500} : {connection:cfg,timeout:5500})
      if(!result.version)throw new Error('服务版本信息不完整，请检查服务端。')
      if(!cloud)api.setConnection(cfg)
      this.setData({ok:true,feedback:result.quality_model ? result.quality_model.message : '连接成功。',equipment:result.equipment_model || null})
    } catch(e){this.setData({ok:false,feedback:e.message,equipment:null})}
    finally{this.setData({busy:false})}
  }
})
