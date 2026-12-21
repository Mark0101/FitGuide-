const clamp=(n,lo=0,hi=1)=>Math.max(lo,Math.min(hi,n)),mix=(a,b,p)=>a+(b-a)*p,soft=x=>{x=clamp(x);return x*x*(3-2*x)},part=(v,a,b)=>soft((v-a)/(b-a)),lerp=(a,b,t)=>a.map((v,i)=>mix(v,b[i],t)),rgb=(c,a=1)=>'rgba('+c.map(Math.round).join(',')+','+a+')'
let shapes={};const attr=(id,k,v)=>{(shapes[id]||(shapes[id]={}))[k]=v},path=(id,d)=>attr(id,'d',d)
function pill(cx,cy,w,h,angle){
 const r=Math.min(w,h)/2,k=.55228475*r,l=-w/2,t=-h/2,u=w/2,b=h/2
 const d=[l+r,t, l+r,t,u-r,t,u-r,t, u-r+k,t,u,t+r-k,u,t+r,
   u,t+r,u,b-r,u,b-r, u,b-r+k,u-r+k,b,u-r,b, u-r,b,l+r,b,l+r,b,
   l+r-k,b,l,b-r+k,l,b-r, l,b-r,l,t+r,l,t+r, l,t+r-k,l+r-k,t,l+r,t]
 const co=Math.cos(angle),si=Math.sin(angle)
 for(let i=0;i<d.length;i+=2){const x=d[i],y=d[i+1]; d[i]=cx+co*x-si*y;d[i+1]=cy+si*x+co*y}
 return d
}
const lens=[100,130, 155,131,241,141,304,147, 321,148,329,153,327,168,
 325,185,312,210,297,228, 278,252,252,264,218,265, 209,266,200,266,190,265,
 143,262,113,243,94,199, 90,190,88,184,86,175, 76,168,73,130,100,130]
function curve(v){return 'M'+v[0]+' '+v[1]+'C'+v.slice(2).join(' ')+'Z'}
// Upper and lower smile contours meet the smirk, then the open mouth.
const grin=[301,315, 319,342,361,342,380,315, 391,299,416,315,405,333, 377,378,304,378,275,332, 264,315,289,299,301,315]
const smirk=[295,313, 348,326,417,313,453,265, 466,248,491,265,479,285, 433,342,356,363,284,345, 264,339,275,307,295,313]
const laugh=[277,283, 310,283,371,282,403,282, 415,282,417,289,416,300, 408,407,271,407,263,299, 262,289,267,283,277,283]
function faceAt(p,kick=0){
 const a=clamp(p), b=clamp(p-1),early=part(b,0,.46),inflate=part(b,.32,.83)
 const angle=-.865*Math.sin(Math.PI*part(b,0,.76)),jolt=1+.043*kick
 for(let i=0;i<2;i++){
   const d=i?1:-1
   const cx=mix(i?473:205,i?468:204,a)-d*15*early
   const w=(mix(234,i?188:200,a)-46*early)*jolt
   const h=(mix(236,68,a)+20*early)*(1-.034*kick)
   // Mirror only the target contour by drawing both in left-hand coordinates.
   const id=i?'rightLens':'leftLens'
   const eye=pill(i?680-cx:cx,182+4*early,w,h,angle)
   path(id,curve(lerp(eye,lens,inflate)))
   attr(id,'transform',i?'translate(680 0) scale(-1 1)':'')
 }
 const link=part(b,.59,.83)
 path('bridge','M295 164Q340 142 385 164L385 194Q340 166 295 194Z')
 attr('bridge','transform','translate(340 173) scale(1 '+link+') translate(-340 -173)')
 const rise=part(b,.40,.78),s=rise*(1+kick*.06),y=(1-rise)*92-6*kick
 path('browL','M180 71L267 111');path('browR','M420 110L519 68')
 attr('browL','transform','translate(223 '+(y+91)+') scale('+s+') translate(-223 -91)')
 attr('browR','transform','translate(469 '+(y+89)+') scale('+s+') translate(-469 -89)')
 const shine=part(b,.695,.99),spark=part(a,.63,.95)*(1-part(b,.04,.37)),blink=part(b,.69,.99)
 for(let i=0;i<2;i++){
   const x=(i?485:201)+mix(-100,0,shine)+5*kick
   const beam=i?'beamR':'beamL'
   path(beam,'M'+(x+21)+' 151l25 -1 -62 96 -25 -1Z')
   attr(beam,'fill',rgb([255,145,128],shine))
 }
 const u=part(b,.25,.8),mouth=b?lerp(smirk,laugh,u):lerp(grin,smirk,a)
 const rot=73*Math.sin(Math.PI*a)**2+4*Math.sin(Math.PI*b)
 const dip=16*Math.sin(Math.PI*b)**2
 path('mouth',curve(mouth));attr('mouth','transform','translate(340 '+(338+dip)+') rotate('+rot+') scale('+(1+.04*kick)+') translate(-340 -338)')
 const scale=(spark+blink)*(1+.115*kick+.13*Math.sin(Math.PI*(spark+blink)))
 attr('glint','transform','translate('+(blink?583:570)+' '+(blink?290:82)+') rotate('+(-55*(1-spark-blink)+kick*9)+') scale('+scale+')')
 path('miniMouth','M-9 0 Q0 '+mix(12,7,a)+' 9 '+(-a*5+b*5))
 attr('miniMouth','transform','rotate('+(rot-a*5+b*5)+')')
}

function trace(c,d){const t=d.match(/[a-zA-Z]|-?(?:\d*\.)?\d+(?:e[-+]?\d+)?/g)||[];let i=0,cmd='',x=0,y=0,sx=0,sy=0;c.beginPath();while(i<t.length){if(/[a-z]/i.test(t[i]))cmd=t[i++];const lower=cmd.toLowerCase(),rel=cmd===lower,ox=rel?x:0,oy=rel?y:0;if(lower==='z'){c.closePath();x=sx;y=sy;cmd='';continue}const count={m:2,l:2,c:6,q:4,h:1,v:1}[lower];if(!count)break;const n=t.slice(i,i+count).map(Number);i+=count;if(lower==='m'){x=ox+n[0];y=oy+n[1];c.moveTo(x,y);sx=x;sy=y;cmd=rel?'l':'L'}else if(lower==='l'){x=ox+n[0];y=oy+n[1];c.lineTo(x,y)}else if(lower==='c'){c.bezierCurveTo(ox+n[0],oy+n[1],ox+n[2],oy+n[3],ox+n[4],oy+n[5]);x=ox+n[4];y=oy+n[5]}else if(lower==='q'){c.quadraticCurveTo(ox+n[0],oy+n[1],ox+n[2],oy+n[3]);x=ox+n[2];y=oy+n[3]}else if(lower==='h'){x=ox+n[0];c.lineTo(x,y)}else{y=oy+n[0];c.lineTo(x,y)}}}
function transform(c,s){const re=/(translate|scale|rotate)\(([^)]+)\)/g;let m;while((m=re.exec(s||''))){const n=m[2].trim().split(/[ ,]+/).map(Number);if(m[1]==='translate')c.translate(n[0],n[1]||0);else if(m[1]==='scale')c.scale(n[0],n[1]===undefined?n[0]:n[1]);else c.rotate(n[0]*Math.PI/180)}}
function draw(c,pos,ink,kick=0){shapes={glint:{d:'M-2 -54Q0 -60 2 -54C8 -13 13 -9 51 -2Q56 0 51 2C12 9 8 14 2 54Q0 60 -2 54C-8 14 -12 9 -51 2Q-56 0 -51 -2C-12 -9 -8 -14 -2 -54'}};faceAt(pos,kick);c.clearRect(0,0,680,480);for(const id of ['browL','browR','bridge','leftLens','rightLens','beamL','beamR','mouth','glint']){const s=shapes[id];c.save();if(id.indexOf('beam')===0){const eye=shapes[id==='beamL'?'leftLens':'rightLens'];c.save();transform(c,eye.transform);trace(c,eye.d);c.restore();c.clip()}transform(c,s.transform);trace(c,s.d);if(id.indexOf('brow')===0){c.strokeStyle=ink;c.lineWidth=30;c.lineCap='round';c.stroke()}else{c.fillStyle=s.fill||ink;c.fill()}c.restore()}}
module.exports={draw}
