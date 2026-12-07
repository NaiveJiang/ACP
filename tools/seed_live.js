// All world poses below are in metres; source clips arrive quantized in mm.
const el=id=>document.getElementById(id);
const canvas=el('scene'), ctx=canvas.getContext('2d');
let setup, loading, idle, pose, prev, current, queue=[], active, revision=0;
let responseTiming=null;
let pendingBridge=null, goalYaw=0, live=false, last=0, accumulator=0, frameCount=0;
const nameOf=a=>({idle:'站定',sidestep_left:'向左侧移',sidestep_right:'向右侧移',walk_forward:'向前走',walk_backward:'后退',run_forward:'向前跑',turn_left:'左转',turn_right:'右转',reversal:'折返',bridge:'动作衔接'})[a]||a;
const wrap=x=>Math.atan2(Math.sin(x),Math.cos(x));
const isTravel=a=>['walk_forward','walk_backward','run_forward','sidestep_left','sidestep_right'].includes(a);
const gait=a=>a==='run_forward'?'run':isTravel(a)?'walk':null;
let left,right;
function yaw(p){return Math.atan2(p[right+2]-p[left+2],p[left]-p[right])}
function decode(m){return {...m,frames:m.frames.map(row=>Float64Array.from(row,x=>x/1000))}}
function features(p,v){const y=yaw(p),s=Math.sin(y),c=Math.cos(y),f=[];
 for(const j of setup.landmarks){const k=j*3,x=p[k]-p[0],z=p[k+2]-p[2],vx=(p[k]-v[k])*30,vz=(p[k+2]-v[k+2])*30;
 f.push(c*x-s*z,p[k+1]-p[1],s*x+c*z,.13*(c*vx-s*vz),.13*(p[k+1]-v[k+1])*30,.13*(s*vx+c*vz))}
 return f}
function diff(a,b){let x=0;for(let i=0;i<a.length;i++)x+=(a[i]-b[i])**2;return x/a.length}
function incoming(m,i=0){return features(m.frames[i+1],m.frames[i])}
function setClip(m,from=0,correct=null){
 const base=m.frames[from], angle=yaw(pose)-yaw(base), endYaw=yaw(m.frames.at(-1))+angle;
 current={m,i:from,from,base,origin:pose.slice(),angle,error:correct==null?0:wrap(correct-endYaw),delta:null};
}
let seamVersion=0, matching=false;
async function nextStage(interrupt=false){
 const version=++seamVersion;
 active=queue.shift()||{stage:{action:'idle'},motion:idle};
 const {stage,motion}=active;
 active.remaining=stage.duration_s==null?(queue.length&&isTravel(stage.action)?motion.frames.length:Infinity):Math.max(1,Math.round(stage.duration_s*30));
 goalYaw=yaw(pose);
 if(stage.action.startsWith('turn_'))goalYaw+=(stage.action==='turn_left'?1:-1)*stage.angle_deg*Math.PI/180;
 const a=features(pose,prev),b=incoming(motion);
 let bridge=null;
 if(current){
   matching=true;
   try{
     const result=await api('/api/live/bridge',{method:'POST',headers:{'Content-Type':'application/json'},
       body:JSON.stringify({entry:a,exit:b,interrupt})});
     if(version!==seamVersion)return;
     if(result.match)bridge=decode(result.match);
   }catch(error){
     if(version!==seamVersion)return;
     el('liveState').textContent='全库衔接检索失败：'+error.message;
     current=null;pendingBridge=null;matching=false;responseTiming=null;
     return;
   }
 }
 matching=false;
 pendingBridge=bridge?motion:null;
 if(bridge)setClip(bridge);else startMain();
 el('liveState').textContent=nameOf(stage.action)+' · '+motion.name+(stage.selected_window?.measured_speed_mps!=null?' · 片段均速 '+stage.selected_window.measured_speed_mps+' m/s':'')+(bridge?' · 衔接：'+bridge.name:' · 直接接入');
}
function startMain(){
 const a=active.stage.action;
 setClip(active.motion,0,isTravel(a)||a.startsWith('turn_')?goalYaw:null);
}
function sample(){
 const c=current, row=c.m.frames[c.i], age=c.i-c.from, n=c.m.frames.length-c.from;
 const t=age/Math.max(1,n-1),ang=c.angle+c.error*t,co=Math.cos(ang),si=Math.sin(ang);
 const q=new Float64Array(row.length);
 for(let k=0;k<row.length;k+=3){
 const x=row[k]-c.base[0],z=row[k+2]-c.base[2];
 q[k]=c.origin[0]+co*x+si*z;q[k+1]=row[k+1];q[k+2]=c.origin[2]-si*x+co*z}
 if(!c.delta)c.delta=q.map((x,k)=>c.origin[k]-x);
 const u=Math.min(1,age/6), w=1-u*u*(3-2*u);
 for(let k=0;k<q.length;k++)q[k]+=w*c.delta[k];
 prev=pose;pose=q;c.i++;frameCount++;
 if(responseTiming && age>=1 && !responseTiming.moved)responseTiming.moved=true;
}
function tick(){
 if(!current||matching)return;
 const bridge=Boolean(pendingBridge);
 sample();
 if(!bridge&&Number.isFinite(active.remaining)&&--active.remaining<=0){nextStage();return}
 if(current.i<current.m.frames.length)return;
 if(bridge){pendingBridge=null;startMain();return}
 const a=active.stage.action;
 if(isTravel(a)){
 const m=active.motion, f=features(pose,prev);
 let best=Infinity,entry=0;
 for(let i=0;i<Math.max(1,Math.floor(m.frames.length/2));i++){
 const loss=diff(f,incoming(m,i));if(loss<best){best=loss;entry=i}}
 setClip(m,entry,goalYaw);
 }else if(a==='idle'&&(!queue.length||Number.isFinite(active.remaining))){
 // Hold the last standing pose. Timed holds still advance the command clock.
 current.i--;prev=pose;
 }else nextStage();
}
function draw(){if(!pose)return;
 const w=canvas.width,h=canvas.height;
 ctx.fillStyle='#edf2f6';ctx.fillRect(0,0,w,h);
 function proj(x,y,z){x-=pose[0];z-=pose[2];return [w*.50+145*(.8*x+.6*z),h*.86-145*(y+.22*z-.165*x)]}
 function line(a,b,color,width){ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()}
 const x=Math.floor(pose[0]),z=Math.floor(pose[2]);
 for(let n=-9;n<=9;n++){line(proj(x+n,0,z-9),proj(x+n,0,z+9),'#b7c9ce',1);line(proj(x-9,0,z+n),proj(x+9,0,z+n),'#b7c9ce',1)}
 function pt(j){return proj(pose[3*j],pose[3*j+1],pose[3*j+2])}
 for(let j=1;j<setup.parents.length;j++){const parent=setup.parents[j];if(parent>=0)line(pt(parent),pt(j),setup.names[j].startsWith('Left')?'#ce7827':'#245275',7)}
 const a=pt(setup.names.indexOf('Head')),b=pt(setup.names.indexOf('HeadEnd'));
 ctx.fillStyle='#245275';ctx.beginPath();ctx.arc((a[0]+b[0])/2,(a[1]+b[1])/2,11,0,2*Math.PI);ctx.fill();
 if(responseTiming?.moved){
 const ms=Math.round(performance.now()-responseTiming.start);
 canvas.dataset.responseMs=ms;
 responseTiming.reply.lastChild.textContent=responseTiming.label+' · 开始响应 '+ms+' ms';
 responseTiming=null;
 }
 canvas.dataset.action=pendingBridge?'bridge':active.stage.action;canvas.dataset.frame=frameCount;
}
function animate(time){if(live&&setup){accumulator+=Math.min(150,time-last||0);
 while(accumulator>=1000/30){tick();accumulator-=1000/30}draw()} last=time;requestAnimationFrame(animate)}
requestAnimationFrame(animate);
function message(who,text){const p=document.createElement('p'),s=document.createElement('strong');s.textContent=who;p.append(s,document.createTextNode(text));el('chatLog').append(p);el('chatLog').scrollTop=el('chatLog').scrollHeight;return p}
async function init(){
 el('liveState').textContent='正在载入实时动作库…';
 const data=await api('/api/live/setup');setup=data;
 left=data.names.indexOf('LeftLeg')*3;right=data.names.indexOf('RightLeg')*3;
 idle=decode(data.rest);pose=idle.frames[0].slice();prev=pose;
 nextStage();el('sendChat').disabled=false;
}
function prepare(){if(!loading)loading=init().catch(e=>{loading=null;el('liveState').textContent=e.message})}
function mode(value){
 live=value;el('batchPanel').hidden=value;el('livePanel').hidden=!value;
 el('liveTab').setAttribute('aria-pressed',value);el('batchTab').setAttribute('aria-pressed',!value);
 if(value){el('player').pause();prepare();el('chatText').focus()}
}
setTimeout(prepare,0);
el('batchTab').onclick=()=>mode(false);el('liveTab').onclick=()=>mode(true);
el('chatForm').onsubmit=async e=>{
 e.preventDefault();const text=el('chatText').value.trim();if(!text||!setup)return;
 const sent=performance.now();const id=++revision;message('你',text);el('chatText').value='';
 const reply=message('动作检索','正在匹配…');
 try{const plan=await api('/api/live/plan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,gait:gait(active.stage.action)})});
 if(id!==revision){reply.lastChild.textContent='已被后续指令替换';return}
 queue=plan.map(x=>({...x,motion:decode(x.motion)}));nextStage(true);
 const label=plan.map(x=>nameOf(x.stage.action)).join(' → ');
 responseTiming={start:sent,reply,label,moved:false};
 reply.lastChild.textContent=label;
 }catch(error){reply.lastChild.textContent=error.message}
};
el('chatText').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();el('chatForm').requestSubmit()}};
