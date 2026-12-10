// Pure projection is kept separate from the mini-program Canvas adapter.
const edges=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],
  [23,25],[25,27],[24,26],[26,28],[27,31],[28,32]]
const chains={knee:[24,26,28],hip:[12,24,26],elbow:[12,14,16],shoulder:[24,12,14]}
function project(pose,width,height,mirror=false) {
  if(!pose||!Array.isArray(pose.landmarks)||!(pose.width>0&&pose.height>0&&width>0&&height>0))return []
  const rotation=Number(pose.rotation)||0
  const sourceWidth=rotation%180?pose.height:pose.width,sourceHeight=rotation%180?pose.width:pose.height
  const scale=Math.max(width/sourceWidth,height/sourceHeight)
  const dx=(sourceWidth*scale-width)/2,dy=(sourceHeight*scale-height)/2
  return pose.landmarks.map(p=>{
    if(!p||!Number.isFinite(p[0])||!Number.isFinite(p[1])||!Number.isFinite(p[2])||p[2]<.65||p[0]<0||p[0]>1||p[1]<0||p[1]>1)return null
    let [x,y]=p
    if(rotation===90)[x,y]=[y,1-x]
    else if(rotation===180)[x,y]=[1-x,1-y]
    else if(rotation===270)[x,y]=[1-y,x]
    if(mirror)x=1-x
    return {x:x*sourceWidth*scale-dx,y:y*sourceHeight*scale-dy}
  })
}
function render(ctx,pose,width,height,{mirror=false,attention=false}={}) {
  ctx.clearRect(0,0,width,height)
  const points=project(pose,width,height,mirror)
  const offset=pose&&pose.side==='left'?-1:0
  const monitored=(chains[pose&&pose.joint]||[]).map(i=>i+offset)
  ctx.lineCap='round'
  edges.forEach(([a,b])=>{
    if(!points[a]||!points[b])return
    const focus=monitored.includes(a)&&monitored.includes(b)
    ctx.strokeStyle=focus?(attention?'#ffbc85':'#c9ffdd'):'rgba(255,255,255,0.55)'
    ctx.lineWidth=focus?4:2
    ctx.beginPath();ctx.moveTo(points[a].x,points[a].y);ctx.lineTo(points[b].x,points[b].y);ctx.stroke()
  })
  const ids=new Set(edges.reduce((all,pair)=>all.concat(pair),[]))
  points.forEach((p,i)=>{
    if(!p||!ids.has(i))return
    ctx.fillStyle=monitored.includes(i)?(attention?'#ffbc85':'#c9ffdd'):'#ffffff'
    ctx.beginPath();ctx.arc(p.x,p.y,monitored.includes(i)?5:3,0,Math.PI*2);ctx.fill()
  })
}
module.exports={project,render}
