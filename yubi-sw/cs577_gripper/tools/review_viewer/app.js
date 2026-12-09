"use strict";
const $ = id => document.getElementById(id);
const video = $("video"), colors = ["#6baaff", "#f6bd60", "#65d6b5", "#fb839c"];
const names = ["enc1 · grasp", "enc2 · vertical", "enc3 · 왼쪽", "enc4 · 오른쪽"];
let manifest = [], visible = [], data = null, selected = null, generation = 0, eventIndex = -1;
let plotDomain = [0, 1], lastDraw = 0, presentedTime = null;
let syncPresets = [], preview = null, correctionEnabled = true, previewStart = null;
let vrData = null;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
function lowerBound(a, x) { let l = 0, r = a.length; while(l < r) {const m = (l+r)>>1; if(a[m] < x) l=m+1; else r=m;} return l; }
function delay() { return (Number($("delay").value) || 0) / 1000; }
function vrDelay() {return matchesPreview() && correctionEnabled && vrData ? preview.vr_delay_ms/1000 : 0;}
function option(label, value) { const o=document.createElement("option");o.textContent=label;o.value=value;return o; }
function status(message, error=false) {$("status").textContent=message;$("status").classList.toggle("error",error);}
function storageKey() {return `cs577-review-delay:${selected.group}/${selected.episode}`;}
function readDelay() {try{return localStorage.getItem(storageKey()) || "0";}catch{return "0";}}
function saveDelay() {if(selected){try{localStorage.setItem(storageKey(),$("delay").value);}catch{}}draw();}
function matchesPreview() {return preview && selected && selected.group===preview.group && selected.episode===preview.episode;}
function updatePreviewControls() {
 const active=!!matchesPreview();$("previewControls").hidden=!active;
 for(const id of ["delay","delayMinus","delayPlus","resetDelay"])$(id).disabled=active;
 $("correctionOn").setAttribute("aria-pressed",String(correctionEnabled));
 $("correctionOff").setAttribute("aria-pressed",String(!correctionEnabled));
 if(active)$("previewState").textContent=correctionEnabled?`영상 대비 엔코더 ${preview.delay_ms} ms${vrData?` · VR ${preview.vr_delay_ms} ms`:" · VR 보정 자료 없음"} 보정 중`:"보정 전 · 영상, 엔코더, VR의 PC 수신 시각을 기준으로 표시합니다.";
 $("delayHelp").textContent=active?"미리보기는 화면에만 적용하며 저장된 수동값도 덮어쓰지 않습니다. 영상 기반 추정값이며, 1프레임은 약 33 ms입니다.":"미보정 상태는 0 ms입니다. 양수이면 같은 영상에 더 이른 엔코더 시점을 표시합니다. 수동 조정값은 이 브라우저에 에피소드별로 저장됩니다.";
}
function setCorrection(enabled) {
 if(!matchesPreview())return;
 correctionEnabled=enabled;$("delay").value=enabled?preview.delay_ms:0;
 updatePreviewControls();draw();
}
function startPreview(key) {
 const preset=syncPresets.find(p=>p.key===key);
 if(!preset || !manifest.some(r=>r.group===preset.group && r.episode===preset.episode))return;
 preview=preset;correctionEnabled=true;previewStart=preset.start_video_s;
 $("flagged").checked=false;$("group").value=preset.group;$("zoom").value="4";$("speed").value="0.5";
 history.replaceState(null,"",`#sync=${preset.key}`);chooseEpisodes(preset.episode);
}
function stopPreview() {
 preview=null;previewStart=null;history.replaceState(null,"",location.pathname+location.search);
 if(selected)$("delay").value=readDelay();updatePreviewControls();draw();
}
function frameIndex() {const t=presentedTime ?? video.currentTime;return clamp(Math.floor(t*data.fps+0.001),0,data.camera_time.length-1);}
function sensorTime() {return data.camera_time[frameIndex()]-delay();}
function seekVideo(time) {if(!data)return;presentedTime=null;video.currentTime=clamp(time,0,(data.camera_time.length-1)/data.fps);draw();}
function seekSensor(time) {
 if(!data)return false;
 const target=time+delay(), ct=data.camera_time;
 if(target<ct[0] || target>ct[ct.length-1]) {status("현재 지연값에서는 이 센서 시각에 대응하는 영상이 없습니다.",true);return false;}
 let i=lowerBound(ct,target);if(i>0 && target-ct[i-1]<ct[i]-target)i--;
 seekVideo((i+0.01)/data.fps);return true;
}
function chooseEpisodes(preferredEpisode) {
 visible=manifest.filter(x=>x.group===$("group").value && (!$("flagged").checked || x.events>0));
 $("episode").replaceChildren(...visible.map((x,i)=>option(`${String(i+1).padStart(2,"0")} · ${x.episode}  · ${x.duration.toFixed(1)}초${x.events?`  · 급변 ${x.events}회`:""}`,x.episode)));
 $("episode").disabled=!visible.length;
 if(typeof preferredEpisode==="string" && visible.some(r=>r.episode===preferredEpisode))$("episode").value=preferredEpisode;
 if(visible.length)loadEpisode();else{generation++;video.pause();video.removeAttribute("src");video.load();data=null;vrData=null;$("vrPanel").hidden=true;selected=null;preview=null;previewStart=null;updatePreviewControls();$("event").replaceChildren(option("급변 위치 선택",""));$("eventCount").textContent="0회";$("prevEpisode").disabled=true;$("nextEpisode").disabled=true;status("이 작업에는 조건에 맞는 에피소드가 없습니다.");clearPlots();}
}
async function loadEpisode() {
 const token=++generation;video.pause();data=null;vrData=null;$("vrPanel").hidden=true;presentedTime=null;clearPlots();
 selected=visible.find(x=>x.episode===$("episode").value);if(!selected)return;
 const item=selected, index=visible.indexOf(item);eventIndex=-1;
 $("prevEpisode").disabled=index===0;$("nextEpisode").disabled=index===visible.length-1;
 if(preview && !matchesPreview()){preview=null;previewStart=null;history.replaceState(null,"",location.pathname+location.search);}
 $("delay").value=matchesPreview()?(correctionEnabled?preview.delay_ms:0):readDelay();updatePreviewControls();status(`${item.group} / ${item.episode} 불러오는 중…`);
 const base=`${encodeURIComponent(item.group)}/${encodeURIComponent(item.episode)}`;
 try {
  const response=await fetch(`${base}/data.json`);if(!response.ok)throw Error(`데이터 HTTP ${response.status}`);
  const loaded=await response.json();if(token!==generation)return;
  const preset=syncPresets.find(p=>p.group===item.group && p.episode===item.episode);
  let loadedVR=null,vrWarning="";
  if(preset?.vr_file){try{const vrResponse=await fetch(preset.vr_file);if(!vrResponse.ok)throw Error(`HTTP ${vrResponse.status}`);loadedVR=await vrResponse.json();if(loadedVR.group!==item.group||loadedVR.episode!==item.episode)throw Error("에피소드 불일치");}catch(error){vrWarning=` · VR 보정 자료를 읽지 못했습니다: ${error.message}`;}}
  if(token!==generation)return;data=loaded;vrData=loadedVR;$("vrPanel").hidden=!vrData;updatePreviewControls();
  video.src=`${base}/video.mp4`;video.load();video.playbackRate=Number($("speed").value);
  $("seek").max=(data.camera_time.length-1)/data.fps;$("seek").value=0;
  $("event").replaceChildren(option("급변 위치 선택",""),...data.events.map((e,i)=>option(`${e.time.toFixed(3)} s · enc${e.channel+1} · ${e.delta>0?"+":""}${e.delta} / ${e.dt_ms} ms`,i)));
  $("eventCount").textContent=`${data.events.length}회`;$("prevEvent").disabled=$("nextEvent").disabled=!data.events.length;
  status(`${item.frames.toLocaleString()} 영상 프레임 · ${item.motor_samples.toLocaleString()} 엔코더 샘플 · ${matchesPreview()?"보정 전 / 후 버튼으로 같은 장면을 비교하세요.":"지연은 직접 맞춰주세요."}${vrWarning}`,!!vrWarning);
  draw();
 }catch(error){if(token===generation)status(`불러오기 실패: ${error.message}`,true);}
}
function clearPlots(){for(let j=0;j<4;j++){const c=$(`plot${j}`);c.getContext("2d").clearRect(0,0,c.width,c.height);$(`value${j}`).textContent="—";}}
for(let j=0;j<4;j++){
 const node=document.createElement("div");node.className="plot";
 node.innerHTML=`<div class="plotLabel"><b style="color:${colors[j]}">${names[j]}</b><span id="value${j}">—</span></div><canvas id="plot${j}" aria-label="${names[j]} 시간 그래프"></canvas>`;
 $("plots").append(node);
 $(`plot${j}`).addEventListener("click",e=>{const r=e.target.getBoundingClientRect();const f=clamp((e.clientX-r.left-62)/(r.width-80),0,1);seekSensor(plotDomain[0]+f*(plotDomain[1]-plotDomain[0]));});
}
function draw() {
 if(!data)return;
 const time=sensorTime(), times=data.motor_time, last=times.length-1;
 const outside=time<times[0] || time>times[last];
 const i=clamp(lowerBound(times,time),0,last), index=i>0 && time-times[i-1]<times[i]-time?i-1:i;
 const fullStart=Math.min(times[0],data.camera_time[0]-delay()),fullEnd=Math.max(times[last],data.camera_time.at(-1)-delay());
 let start=fullStart,end=fullEnd,windowSize=Number($("zoom").value);
 if(windowSize && end-start>windowSize){start=clamp(time-windowSize/2,fullStart,fullEnd-windowSize);end=start+windowSize;}
 plotDomain=[start,end];
 const from=Math.max(0,lowerBound(times,start)-1),to=Math.min(last,lowerBound(times,end));
 const relative=$("valueMode").value==="relative";
 for(let j=0;j<4;j++) {
  const canvas=$(`plot${j}`),w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
  const ctx=canvas.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const offset=relative?data.values[0][j]:0;
  let min=Infinity,max=-Infinity;
  for(let k=from;k<=to;k++){const v=data.values[k][j]-offset;min=Math.min(min,v);max=Math.max(max,v);}
  const padding=Math.max(10,(max-min)*.13);min-=padding;max+=padding;
  const left=62,right=w-18,top=7,bottom=h-23;
  const x=t=>left+(t-start)/(end-start)*(right-left),y=v=>bottom-(v-min)/(max-min)*(bottom-top);
  ctx.font="11px system-ui";ctx.lineWidth=1;
  for(let k=0;k<=2;k++){
   const v=min+(max-min)*k/2,yy=y(v);ctx.strokeStyle="#27384d";ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(right,yy);ctx.stroke();
   ctx.fillStyle="#90a6c1";ctx.textAlign="right";ctx.fillText(Math.round(v).toLocaleString(),left-7,yy+4);
  }
  for(let k=0;k<=4;k++){const t=start+(end-start)*k/4;ctx.textAlign="center";ctx.fillStyle="#90a6c1";ctx.fillText(t.toFixed(2),x(t),h-5);}
  ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
  ctx.strokeStyle=colors[j];ctx.lineWidth=1.15;ctx.beginPath();
  // Preserve extrema in each screen column, including very brief encoder jumps.
  const bucket=Math.max(1,Math.ceil((to-from+1)/(right-left)));
  for(let k=from;k<=to;k+=bucket){
   const stop=Math.min(to+1,k+bucket);let low=k,high=k;
   for(let m=k+1;m<stop;m++){if(data.values[m][j]<data.values[low][j])low=m;if(data.values[m][j]>data.values[high][j])high=m;}
   const ids=[k,Math.min(low,high),Math.max(low,high),stop-1];
   for(const m of ids)ctx.lineTo(x(times[m]),y(data.values[m][j]-offset));
  }
  ctx.stroke();
  ctx.strokeStyle="#fb839c55";ctx.setLineDash([3,3]);
  for(const e of data.events)if(e.channel===j && e.time>=start && e.time<=end){ctx.beginPath();ctx.moveTo(x(e.time),top);ctx.lineTo(x(e.time),bottom);ctx.stroke();}
  ctx.setLineDash([]);ctx.strokeStyle="#f3f7ff";ctx.lineWidth=1.3;ctx.beginPath();ctx.moveTo(x(time),top);ctx.lineTo(x(time),bottom);ctx.stroke();
  if(!outside){ctx.fillStyle=colors[j];ctx.beginPath();ctx.arc(x(time),y(data.values[index][j]-offset),3,0,2*Math.PI);ctx.fill();}
  ctx.restore();$(`value${j}`).textContent=outside?"기록 범위 밖":`${(data.values[index][j]-offset).toLocaleString()} count`;
 }
 $("sensorTime").textContent=`엔코더 시각 ${time.toFixed(3)} s${outside?" · 기록 범위 밖":""}`;$("sensorTime").classList.toggle("warning",outside);
 $("frameLabel").textContent=`프레임 ${frameIndex()+1} / ${data.camera_time.length}`;
 $("seek").value=video.currentTime;$("timeLabel").textContent=`영상 ${video.currentTime.toFixed(3)} / ${(data.camera_time.length/data.fps).toFixed(3)} s`;
 drawVR(time);
}
function drawVR(time) {
 if(!vrData)return;
 const canvas=$("vrPlot"),w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
 if(!w||!h)return;
 if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
 const ctx=canvas.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
 const [start,end]=plotDomain,left=62,right=w-18,top=16,bottom=h-26;
 const shift=vrDelay()-delay();
 const curves=[{times:vrData.vr_speed_time,values:vrData.vr_speed_deg_s,shift,color:"#6baaff"},...vrData.tag_speed.map((t,i)=>({times:t.time,values:t.speed_deg_s,shift:-delay(),color:i===0?"#f6bd60":"#65d6b5"}))];
 let max=1;
 for(const c of curves)for(let k=0;k<c.times.length;k++)if(c.times[k]+c.shift>=start&&c.times[k]+c.shift<=end)max=Math.max(max,c.values[k]);
 max*=1.12;const x=t=>left+(t-start)/(end-start)*(right-left),y=v=>bottom-v/max*(bottom-top);
 ctx.font="12px system-ui";ctx.lineWidth=1;
 for(let k=0;k<=3;k++){const v=max*k/3,yy=y(v);ctx.strokeStyle="#27384d";ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(right,yy);ctx.stroke();ctx.fillStyle="#90a6c1";ctx.textAlign="right";ctx.fillText(v.toFixed(0),left-8,yy+4);}
 for(let k=0;k<=5;k++){const t=start+(end-start)*k/5;ctx.textAlign="center";ctx.fillStyle="#90a6c1";ctx.fillText(t.toFixed(2),x(t),h-6);}
 ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
 for(const c of curves){ctx.strokeStyle=c.color;ctx.lineWidth=1.7;ctx.beginPath();let previous=null;for(let k=0;k<c.times.length;k++){const t=c.times[k]+c.shift;if(previous===null || t-previous>.1)ctx.moveTo(x(t),y(c.values[k]));else ctx.lineTo(x(t),y(c.values[k]));previous=t;}ctx.stroke();}
 ctx.strokeStyle="#f3f7ff";ctx.lineWidth=1.3;ctx.beginPath();ctx.moveTo(x(time),top);ctx.lineTo(x(time),bottom);ctx.stroke();ctx.restore();
 const vt=data.camera_time[frameIndex()]-vrDelay(),pt=vrData.pico_time;
 const outside=vt<pt[0]||vt>pt.at(-1);const i=clamp(lowerBound(pt,vt),0,pt.length-1),index=i>0&&vt-pt[i-1]<pt[i]-vt?i-1:i;
 $("vrCalibration").textContent=`영상–엔코더 ${Math.round(delay()*1000)} ms · 영상–VR ${Math.round(vrDelay()*1000)} ms · 고정판 태그 ${vrData.tags.join(", ")}${matchesPreview()?" · 화면에만 적용":" · VR 보정은 상단 미리보기에서 적용"}`;
 $("vrValues").textContent=outside?"VR 기록 범위 밖":`VR 시각 ${vt.toFixed(3)} s`;
 $("vrPose").textContent=outside?"대응하는 VR 샘플이 없습니다.":`본체 위치: x ${vrData.poses[index][0].toFixed(3)} · y ${vrData.poses[index][1].toFixed(3)} · z ${vrData.poses[index][2].toFixed(3)} m`;
}
$("vrPlot").addEventListener("click",e=>{if(!data)return;const r=e.target.getBoundingClientRect(),f=clamp((e.clientX-r.left-62)/(r.width-80),0,1);seekSensor(plotDomain[0]+f*(plotDomain[1]-plotDomain[0]));});
function jumpEvent(index){if(!data?.events.length)return;eventIndex=(index+data.events.length)%data.events.length;$("event").value=eventIndex;video.pause();seekSensor(data.events[eventIndex].time);}
async function togglePlay(){if(!data)return;if(video.paused){try{await video.play();}catch(e){status(`영상 재생 실패: ${e.message}`,true);}}else video.pause();}
$("group").onchange=chooseEpisodes;$("flagged").onchange=chooseEpisodes;$("episode").onchange=loadEpisode;
for(const [id,step] of [["prevEpisode",-1],["nextEpisode",1]])$(id).onclick=()=>{const i=visible.indexOf(selected)+step;if(i>=0&&i<visible.length){$("episode").value=visible[i].episode;loadEpisode();}};
$("play").onclick=togglePlay;
function stepFrame(step){if(!data)return;video.pause();seekVideo((frameIndex()+step+0.01)/data.fps);}
$("backFrame").onclick=()=>stepFrame(-1);$("nextFrame").onclick=()=>stepFrame(1);
$("speed").onchange=()=>{video.playbackRate=Number($("speed").value);};$("seek").oninput=()=>seekVideo(Number($("seek").value));
$("delay").oninput=()=>{const v=Number($("delay").value);if(Number.isFinite(v)&&v>=-2000&&v<=3000)saveDelay();};
for(const [id,step] of [["delayMinus",-10],["delayPlus",10]])$(id).onclick=()=>{$("delay").value=clamp((Number($("delay").value)||0)+step,-2000,3000);saveDelay();};
$("resetDelay").onclick=()=>{$("delay").value=0;saveDelay();};$("zoom").onchange=draw;$("valueMode").onchange=draw;
$("event").onchange=()=>{if($("event").value!=="")jumpEvent(Number($("event").value));};
$("nextEvent").onclick=()=>jumpEvent(eventIndex+1);$("prevEvent").onclick=()=>{if(data)jumpEvent(eventIndex<0?data.events.length-1:eventIndex-1);};
video.onplay=()=>{$("play").textContent="일시정지";};video.onpause=()=>{$("play").textContent="재생";};
video.onloadeddata=()=>{presentedTime=null;if(matchesPreview() && previewStart!==null){const t=previewStart;previewStart=null;seekVideo(t);}draw();};video.onseeked=()=>{presentedTime=null;draw();};
video.onerror=()=>{if(data)status("영상을 읽을 수 없습니다. 검토 파일과 브라우저의 H.264 지원을 확인하세요.",true);};
if(video.requestVideoFrameCallback){const tick=(_now,meta)=>{presentedTime=meta.mediaTime;draw();video.requestVideoFrameCallback(tick);};video.requestVideoFrameCallback(tick);}
else{const tick=now=>{if(!video.paused&&now-lastDraw>25){lastDraw=now;draw();}requestAnimationFrame(tick);};requestAnimationFrame(tick);}
new ResizeObserver(draw).observe($("plots"));
document.addEventListener("keydown",e=>{if(["INPUT","SELECT","TEXTAREA","BUTTON"].includes(document.activeElement.tagName))return;if(e.code==="Space"){e.preventDefault();togglePlay();}if(e.code==="ArrowLeft"||e.code==="ArrowRight"){e.preventDefault();stepFrame(e.code==="ArrowLeft"?-1:1);}});
$("previewBig").onclick=()=>startPreview("big");$("previewSmall").onclick=()=>startPreview("small");
$("correctionOn").onclick=()=>setCorrection(true);$("correctionOff").onclick=()=>setCorrection(false);$("exitPreview").onclick=stopPreview;
Promise.all(["manifest.json","sync_presets.json"].map(path=>fetch(path).then(r=>{if(!r.ok)throw Error(`${path}: HTTP ${r.status}`);return r.json();}))).then(([rows,presets])=>{
 syncPresets=presets;
 manifest=rows;$("total").textContent=`${rows.length}개 에피소드`;
 $("group").replaceChildren(...[...new Set(rows.map(r=>r.group))].map(g=>option(`${g} (${rows.filter(r=>r.group===g).length})`,g)));
 for(const [id,key] of [["previewBig","big"],["previewSmall","small"]])$(id).disabled=!syncPresets.some(p=>p.key===key&&rows.some(r=>r.group===p.group&&r.episode===p.episode));
 const key=new URLSearchParams(location.hash.slice(1)).get("sync");
 if(key && syncPresets.some(p=>p.key===key&&rows.some(r=>r.group===p.group&&r.episode===p.episode)))startPreview(key);else chooseEpisodes();
}).catch(e=>status(`목록을 읽을 수 없습니다: ${e.message}. 로컬 서버로 열어주세요.`,true));
