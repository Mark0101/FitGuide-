// Transfer only geometry between native pages. All interpolation runs on the view layer.
let handoff = null
const topPage = () => typeof getCurrentPages === 'function' && getCurrentPages().slice(-1)[0]
const name = route => (route || '').split('?')[0].split('/').pop()
const {tabs} = require('./ui')
const paths = {
  'home-equipment': ['.start-button', '.camera-pill'],
  'equipment-plan': ['.continue-pill', '.form-submit', '.selected-chip', '.action-capsule'],
  'plan-detail': ['.form-submit', '.movement-detail .primary', '.action-capsule', '.movement-detail'],
  'level-home': ['.level-submit', '.start-button'],
  'onboard-home': ['.form-submit', '.start-button'],
  'detail-live': ['.movement-detail','.live-summary'],
  'live-detail': ['.live-summary','.movement-detail'],
  'live-home': ['.live-summary', '.start-button'],
  'upload-upload': ['.evaluation-stack', '.evaluation-action']
}

function measure(page, selectors, done) {
  let called = false
  const finish = rects => {
    if (called) return
    called = true
    clearTimeout(timer)
    done(rects || [])
  }
  const timer = setTimeout(finish, 180)
  try {
    const q = page.createSelectorQuery()
    q.select(selectors[0]).boundingClientRect()
    if (selectors[1]) q.selectAll(selectors[1]).boundingClientRect()
    q.exec(finish)
  } catch (_) { finish() }
}

// A tab tap from a native child (for example video analysis) should reveal
// the existing home view. Direct links may have no home view below them.
function switchTab(index, origin=-1) {
  const tab=tabs[index], page=topPage()
  if (!tab || (page && page._flowLeaving)) return
  const stack=page && getCurrentPages(), root=stack && stack[0]
  if (page && page.openPanel) return page.openPanel(tab.page)
  const launch=()=>go('/pages/home/home?tab='+index,{home:true,tabFrom:origin})
  if (!root || !root.openPanel || root.data.pushed || root.data.locked) return launch()
  page._flowLeaving=true
  root.pendingTab=tab.page
  wx.navigateBack({delta:stack.length-1,fail(){
    root.pendingTab=null
    page._flowLeaving=false
    if (topPage()===page) launch()
  }})
}

function go(url, {replace=false, home=false, tabFrom=-1}={}) {
  const page = topPage(), to = name(url)
  if (home && page && page.openPanel && !url.includes('?')) return page.openPanel(to)
  const source = page && page.currentPanel ? page.currentPanel() || page : page
  const from = source && (source.panelName || name(source.route))
  const path = tabFrom<0 && !(from==='upload' && source.data.analysisMode) && paths[from+'-'+to]
  const native = !!(page && page.route && page.createSelectorQuery)
  if (native && page._flowLeaving) return
  const send = rects => {
    if (native && (topPage() !== page || page.destroyed)) return
    const fail = () => {
      handoff = null
      if (native && !page.destroyed) {
        source.leaving = false
        if (from==='live') page.setData({finishing:false,camera:false})
        show(page)
      }
      if (wx.showToast) wx.showToast({title:'页面打开失败，请重试',icon:'none'})
    }
    if (native) handoff = {from,to,tabFrom,rects,path,at:Date.now()}
    const options = {url,fail,animationType:'none',animationDuration:0}
    // A root-to-root tab switch doesn't need to destroy and rebuild the whole stack.
    if (native && home && getCurrentPages().length===1) wx.redirectTo(options)
    else if (home) wx.reLaunch(options)
    else if (replace) wx.redirectTo(options)
    else wx.navigateTo(options)
  }
  if (!native) return send([])
  if (page.beforeLeave) page.beforeLeave()
  page._flowLeaving = true
  // Keep the source fully painted until WeChat presents the native destination.
  // Only onboarding has a dedicated outgoing wipe, with a matching destination.
  if (from==='index' || (to==='home' && (from==='level' || from==='onboard'))) {
    page.setData({flowLeaving:true,flowOut:to})
  }
  if (path) measure(source,[path[0],path[2]],send)
  else send([])
}

// Transform from the measured source centre to the destination's natural layout.
function offset(a,b) {
  if (!a || !b || !a.width || !a.height || !b.width || !b.height) return ''
  const dx=a.left-b.left+(a.width-b.width)/2, dy=a.top-b.top+(a.height-b.height)/2
  return '--dx:'+dx+'px;--dy:'+dy+'px;--sx:'+a.width/b.width+';--sy:'+a.height/b.height+';'
}
function holdStyle(rect) {
  if (!rect || !rect.width) return ''
  return 'left:'+rect.left+'px;top:'+rect.top+'px;width:'+rect.width+'px;height:'+rect.height+'px;'
}
function enter(page) {
  if (page.panelName) return
  const h=handoff
  handoff=null
  if (!h || h.to!==name(page.route) || Date.now()-h.at>4000) return
  page._handoff=h
  page.setData({flowFrom:h.tabFrom>=0?'tab':h.from,navFrom:h.tabFrom,
    anchorStyle:h.path?holdStyle(h.rects[0]):'',motionPhase:h.path?'measuring':'arrive'})
}
function ready(page) {
  const h=page._handoff
  if (!h || !h.path) return
  measure(page,[h.path[1],h.path[3]],([button,targets=[]])=>{
    if (page.destroyed || page._handoff!==h || page._flowLeaving) return
    const [origin,sources=[]]=h.rects
    const data={motionPhase:'arrive',buttonFlight:offset(origin,button)}
    const visible=(sources||[]).filter(r=>r.width>0 && r.height>0)
    if (h.to==='plan') {
      const moves=page.data.items.filter(item=>item.active)
      const flights={},destinations=(targets||[]).filter(r=>r.width>0)
      destinations.forEach((r,i)=>{
        const move=moves[i]
        if (!move) return
        // Prefer a specific piece of equipment over a bar shared by several exercises.
        const matches=visible.filter(s=>s.dataset && move.equipment.includes(s.dataset.gear))
        const source=matches.find(r=>r.dataset.gear!=='杠铃')||matches[0]||visible[0]
        flights[move.id]=offset(source,r)+'animation-delay:'+(265+i*70)+'ms;'
      })
      data.chipFlights=flights
    } else if (h.to==='detail') data.panelFlight=h.from==='live'?data.buttonFlight:offset(visible[0],targets && targets[0])
    page.setData(data)
  })
}
function show(page) {
  if (!page._flowLeaving && !page.data.flowLeaving) return
  page._flowLeaving=false
  page._handoff=null
  page.setData({flowLeaving:false,flowOut:'',flowFrom:page.openPanel?'':'back',motionPhase:'arrive',navFrom:-1})
}
function back(fallback='/pages/home/home') {
  const page=topPage()
  if (page && page.openPanel && page.data.panel!=='home') return page.openPanel('home')
  const pop=()=>wx.navigateBack({delta:1,animationType:'none',animationDuration:0,fail:()=>{
    if (page && page.setData) show(page)
    wx.reLaunch({url:fallback})
  }})
  if (!page || !page.route || !page.createSelectorQuery) return pop()
  if (page._flowLeaving) return
  page._flowLeaving=true
  pop()
}
module.exports={go,back,switchTab,enter,ready,show,offset}
