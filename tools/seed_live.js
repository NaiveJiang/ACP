// All world poses below are in metres; source clips arrive quantized in mm.
const el=id=>document.getElementById(id);
const canvas=el('scene'), ctx=canvas.getContext('2d');
let setup, loading, idle, pose, prev, current, queue=[], active, revision=0;
let responseTiming=null;
let pendingBridge=null, robotGoalYaw=0, goalYaw=0, live=false, last=0, accumulator=0, frameCount=0;
const nameOf=a=>({idle:'站定',sidestep_left:'向左侧移',sidestep_right:'向右侧移',walk_forward:'向前走',walk_backward:'后退',run_forward:'向前跑',turn_left:'左转',turn_right:'右转',reversal:'折返',bridge:'动作衔接'})[a]||a;
const wrap=x=>Math.atan2(Math.sin(x),Math.cos(x));
const isTravel=a=>['walk_forward','walk_backward','run_forward','sidestep_left','sidestep_right'].includes(a);
const gait=a=>a==='run_forward'?'run':isTravel(a)?'walk':null;
let left,right,robotPose,rendering=false,lastDrawn=-1;
function rootYaw(q){
 const [w,x,y,z]=q.slice(3,7);
 return Math.atan2(2*(w*z+x*y),1-2*(y*y+z*z));
}
function multiply([w,x,y,z],[a,b,c,d]){
 return [w*a-x*b-y*c-z*d,w*b+x*a+y*d-z*c,w*c-x*d+y*a+z*b,w*d+x*c-y*b+z*a];
}
function turnQuat(yaw){return [Math.cos(yaw/2),0,0,Math.sin(yaw/2)]}
function robotFrame(c,age,t,w){
 const row=c.m.robot[c.i], base=c.m.robot[c.from], origin=c.robotOrigin;
 const angle=c.robotAngle+c.robotError*t, co=Math.cos(angle), si=Math.sin(angle);
 const x=row[0]-base[0], y=row[1]-base[1], q=row.slice();
 q[0]=origin[0]+co*x-si*y;q[1]=origin[1]+si*x+co*y;
 q[2]+=w*(origin[2]-base[2]);
 for(let j=7;j<q.length;j++)q[j]+=w*(origin[j]-base[j]);
 let rot=multiply(turnQuat(angle),row.slice(3,7));
 const delta=c.rotationOffset.map((v,j)=>w*v+(j===0?1-w:0));
 rot=multiply(delta.map(v=>v/Math.hypot(...delta)),rot);
 q.splice(3,4,...rot);return q;
}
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
 const robotAngle=rootYaw(robotPose)-rootYaw(m.robot[from]);
 const first=multiply(turnQuat(robotAngle),m.robot[from].slice(3,7));
 let offset=multiply(robotPose.slice(3,7),first.map((v,i)=>i?-v:v));
 if(offset[0]<0)offset=offset.map(v=>-v);
 current={robotOrigin:robotPose.slice(),robotAngle,rotationOffset:offset,robotError:correct==null?0:wrap(robotGoalYaw-rootYaw(m.robot.at(-1))-robotAngle),m,i:from,from,base,origin:pose.slice(),angle,error:correct==null?0:wrap(correct-endYaw),delta:null};
}
let seamVersion=0, matching=false;
async function nextStage(interrupt=false){
 const version=++seamVersion;
 active=queue.shift()||{stage:{action:'idle'},motion:idle};
 const {stage,motion}=active;
 active.remaining=stage.duration_s==null?(queue.length&&isTravel(stage.action)?motion.frames.length:Infinity):Math.max(1,Math.round(stage.duration_s*30));
 goalYaw=yaw(pose);
 if(stage.action.startsWith('turn_'))goalYaw+=(stage.action==='turn_left'?1:-1)*stage.angle_deg*Math.PI/180;
 robotGoalYaw=rootYaw(robotPose)+wrap(goalYaw-yaw(pose));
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
 robotPose=robotFrame(c,age,t,w);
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
async function draw(){
 if(!robotPose||rendering||lastDrawn===frameCount)return;
 rendering=true;const renderedFrame=frameCount;
 try{
   const response=await fetch('/api/live/frame',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pose:robotPose})});
   if(!response.ok)throw Error('S17 帧渲染失败');
   const bitmap=await createImageBitmap(await response.blob());
   ctx.drawImage(bitmap,0,0,canvas.width,canvas.height);bitmap.close();
   lastDrawn=renderedFrame;
 }catch(error){el('liveState').textContent=error.message;return}
 finally{rendering=false}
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
 idle=decode(data.rest);robotPose=idle.robot[0].slice();pose=idle.frames[0].slice();prev=pose;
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
