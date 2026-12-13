"use strict";
const $ = id => document.getElementById(id);
const audio = $("audio");
const paths = {
 upload:"M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5", library:"M3 5v14m5-14v14m5-14v14m4-14 4 14",
 back:"m15 6-6 6 6 6", next:"m9 6 6 6-6 6",
 shuffle:"M3 6h3c5 0 7 12 12 12h3m-3-3 3 3-3 3M3 18h3c2 0 3-2 4-3m4-6c1-2 2-3 4-3h3m-3-3 3 3-3 3",
 play:"M7 4v16l13-8Z", pause:"M6 5h4v14H6zM14 5h4v14h-4z",
 loop:"M4 10V7h16m-3-3 3 3-3 3M20 14v3H4m3 3-3-3 3-3",
 volume:"M3 9h4l5-4v14l-5-4H3zM16 9q3 3 0 6m3-9q6 6 0 12",
 mute:"M3 9h4l5-4v14l-5-4H3zM16 9l6 6m0-6-6 6",
 good:"M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M8 12l3 3 5-6",
 bad:"M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9l6 6m0-6-6 6"
};
const icon = (name,w=18) => '<svg aria-hidden="true" width="'+w+'" height="'+w+'" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" fill="'+(["play","pause"].includes(name)?"currentColor":"none")+'"><path d="'+paths[name]+'"/></svg>';
document.querySelectorAll("[data-icon]").forEach(n=> n.innerHTML=icon(n.dataset.icon));
let catalog, result, lastSample=140, mode=0, busy=false, anim;
const colors=["#8262be","#4372b0","#088373"];
function node(tag,txt,cls) {
 const n=document.createElement(tag);
 if(txt!==undefined)n.textContent=txt;
 if(cls)n.className=cls;
 return n;
}
function error(message) {
 $("error").hidden=!message;
 $("error").textContent=message;
}
function sampleOptions(index) {
 const category=catalog.samples[index][1];
 $("category").value=category;
 $("sample").replaceChildren();
 catalog.samples.forEach(([name,label],i)=>{
   if(label===category)$("sample").add(new Option(name,i));
 });
 $("sample").value=index;
}
function select(i){sampleOptions(i); load(i);}
$("category").onchange=()=>select(catalog.samples.findIndex(x=>x[1]===+$("category").value));
$("sample").onchange=()=>select(+$("sample").value);
function step(d){
 const list=$("sample");
 const available=Array.from(list.options).filter(o=>!o.disabled);
 const i=available.findIndex(o=>Number(o.value)===lastSample);
 select(+available[(i+d+available.length)%available.length].value);
}
$("prev").onclick=()=>step(-1);
$("next").onclick=()=>step(1);
$("shuffle").onclick=()=>select((lastSample+1+Math.floor(Math.random()*(catalog.samples.length-1)))%catalog.samples.length);
$("upload").onclick=()=>$("file").click();
$("file").onchange=e=>{
 const f=e.target.files[0]; e.target.value="";
 if(f)load(null,f);
};
window.ondragover=e=>{e.preventDefault();if(!busy)$("drop").hidden=false;};
window.ondragleave=e=>{if(!e.relatedTarget)$("drop").hidden=true;};
window.ondrop=e=>{
 e.preventDefault();$("drop").hidden=true;
 if(e.dataTransfer.files.length && !busy){page(false);load(null,e.dataTransfer.files[0]);}
};
function wait(active){
 busy=active;
 document.querySelectorAll(".toolbar button,.toolbar select,#upload").forEach(el=>el.disabled=active);
 $("loading").hidden=!active;
 $("grid").hidden=active||!result;
 $("status").textContent=active?"Analyzing…":"Local CPU";
 $("status").classList.toggle("ready",!active);
}
async function load(index,file) {
 if(busy||!catalog)return;
 if(file&&(!/\.wav$/i.test(file.name)||!file.size||file.size>32*1024**2)){
   error("Select a nonempty .wav file up to 32 MB.");return;
 }
 audio.pause();error("");wait(true);
 try {
   const res=await fetch(file?"/upload":"/sample/"+index,
     {method:"POST",headers:{"X-UrbanSound":"1"},body:file||null});
   const payload=await res.json();
   if(!res.ok)throw Error(payload.error);
   result=payload;
   if(!file)lastSample=index;
   $("origin").textContent=file?"Your recording":"UrbanSound8K  /  Fold 10";
   $("filename").textContent=file?file.name:catalog.samples[index][0];
   $("truth").textContent=file?"Unlabeled":"Ground truth · "+catalog.labels[result.truth];
   $("details").textContent=result.duration.toFixed(2)+" s   ·   "+(result.rate/1000)+" kHz   ·   "+
       (result.channels===1?"Mono":result.channels===2?"Stereo":result.channels+" channels");
   $("inputNote").textContent="Model input · 22.05 kHz mono · "+(result.duration<1?"Right-padded with silence to 1 s.":"First 1 s of audio.");
   if(file && catalog.samples.length){
     sampleOptions(lastSample);
     $("sample").add(new Option("Return to a test clip…","",false,true),0);
     $("sample").options[0].disabled=true;
   }
   if(result.silent)error("The model input is silent. Predictions may be unreliable.");
   showRows();bars();playback(0);spectrogram();
 }catch(err){
   if(catalog.samples.length)sampleOptions(lastSample);
   error(err.message || "Cannot reach the local server.");
 }finally{
   wait(false);requestAnimationFrame(waveform);
 }
}
function showRows(){
 $("rows").replaceChildren();
 let count=0;
 result.results.forEach(({index,ms},i)=>{
  const row=node("tr"), model=node("td"), dot=node("span","","dot");
  dot.style.setProperty("--dot",colors[i]); model.append(dot,catalog.models[i]);
  const correct=result.truth===index, state=result.truth===null?"":correct?"good":"bad";
  const pred=node("td"),label=node("span","","mark "+state);
  if(state){label.innerHTML=icon(state,15);label.title=correct?"Correct":"Incorrect";label.setAttribute("aria-label",label.title+": "+catalog.labels[index]);}
  label.append(catalog.labels[index]);pred.append(label);
  row.append(model,pred,node("td",ms.toFixed(2)+" ms"));$("rows").append(row);
  if(correct)count++;
 });
 $("matches").textContent=result.truth===null?"Live inference":count+" of 3 correct";
}
function bars(){
 const k=+$("network").value;
 $("bars").replaceChildren();
 $("bars").style.setProperty("--bar",colors[k]);
 result.results[k].probs.map((p,i)=>({p,i})).sort((a,b)=>b.p-a.p).forEach(({p,i})=>{
   const bar=node("div",undefined,"bar"),track=node("div",undefined,"track"),fill=node("div");
   fill.style.width=(100*p)+"%";track.append(fill);
   const value=p>0&&p<.0005?"<0.1%":(100*p).toFixed(1)+"%";
   bar.append(node("span",catalog.labels[i]),track,node("output",value));$("bars").append(bar);
 });
}
$("network").onchange=bars;
function spectrogram(){
 const c=$("mel"),m=result.mel;
 c.width=m[0].length;c.height=m.length;
 const ctx=c.getContext("2d"), peak=Math.max(...m.flat());
 const palette=[[19,15,52],[69,33,119],[136,46,136],[206,71,105],[249,132,71],[255,244,167]];
 m.forEach((row,y)=>row.forEach((v,x)=>{
   const t=Math.max(0,Math.min(5,(v-peak+80)/16)),i=Math.min(4,Math.floor(t));
   const rgb=palette[i].map((a,k)=>Math.round(a+(palette[i+1][k]-a)*(t-i)));
   ctx.fillStyle="rgb("+rgb.join(",")+")";ctx.fillRect(x,m.length-1-y,1,1);
 }));
}
function waveform(){
 const c=$("wave"),w=c.clientWidth,h=c.clientHeight,d=window.devicePixelRatio||1;
 if(!w||!result)return;
 c.width=w*d;c.height=h*d;
 const ctx=c.getContext("2d");ctx.scale(d,d);
 ctx.fillStyle="#30485f";
 for(let i=0;i<=8;i++)ctx.fillRect(w*i/8,0,1,h);
 ctx.fillRect(0,h/2,w,1);
 const samples=result.playback[mode].peaks,peak=Math.max(...samples,1e-7);
 const n=Math.floor(w/3);
 ctx.fillStyle="#64e1c6";
 for(let i=0;i<n;i++){
   const p=Math.max(...samples.slice(Math.floor(i*samples.length/n),Math.ceil((i+1)*samples.length/n)));
   const height=Math.max(2,p/peak*h*.96);ctx.fillRect(i*w/n,(h-height)/2,2,height);
 }
}
function position(){
 const duration=mode?result.duration:1;
 const p=Math.min(100,audio.currentTime/duration*100);
 $("time").textContent=audio.currentTime.toFixed(2)+" / "+duration.toFixed(2)+" s";
 $("cursor").style.left=p+"%";
 $("scrub").setAttribute("aria-valuenow",Math.round(p));
 if(!audio.paused)anim=requestAnimationFrame(position);
}
function playback(i){
 audio.pause();mode=i;
 $("snippet").classList.toggle("active",!mode);$("full").classList.toggle("active",!!mode);
 audio.src="data:audio/wav;base64,"+result.playback[i].wav;
 waveform();position();
}
$("snippet").onclick=()=>playback(0);
$("full").onclick=()=>playback(1);
$("play").onclick=()=>audio.paused?audio.play().catch(()=>error("Playback failed. Try another clip.")):audio.pause();
audio.onplay=()=>{$("play").innerHTML=icon("pause");$("play").ariaLabel="Pause";cancelAnimationFrame(anim);position();};
audio.onpause=()=>{$("play").innerHTML=icon("play");$("play").ariaLabel="Play";cancelAnimationFrame(anim);position();};
$("loop").onclick=()=>{audio.loop=!audio.loop;$("loop").setAttribute("aria-pressed",audio.loop);};
$("mute").onclick=()=>{if(!audio.volume){audio.volume=.75;audio.muted=false;}else audio.muted=!audio.muted;};
audio.onvolumechange=()=>{
 const off=audio.muted||audio.volume===0;
 $("mute").innerHTML=icon(off?"mute":"volume");$("mute").ariaLabel=off?"Unmute":"Mute";
 $("volume").value=off?0:audio.volume;
};
$("volume").oninput=e=>{audio.volume=+e.target.value;audio.muted=false;};
audio.volume=.75;
function seek(f){
 if(!Number.isFinite(audio.duration))return;
 audio.currentTime=audio.duration*Math.max(0,Math.min(1,f));
 if(audio.paused)position();
}
function drag(e){const r=$("scrub").getBoundingClientRect();seek((e.clientX-r.left)/r.width);}
$("scrub").onpointerdown=e=>{$("scrub").setPointerCapture(e.pointerId);drag(e);};
$("scrub").onpointermove=e=>{if($("scrub").hasPointerCapture(e.pointerId))drag(e);};
$("scrub").onkeydown=e=>{if(["ArrowLeft","ArrowRight"].includes(e.key))seek(audio.currentTime/audio.duration+(e.key==="ArrowLeft"?-.05:.05));};
new ResizeObserver(waveform).observe($("scrub"));
function page(show){
 audio.pause();$("work").hidden=show;$("benchmark").hidden=!show;
 $("lab").classList.toggle("active",!show);$("results").classList.toggle("active",show);
}
$("lab").onclick=$("return").onclick=()=>page(false);
$("results").onclick=()=>page(true);
async function init(){
 wait(true);
 try{
   catalog=await (await fetch("/catalog")).json();
   catalog.labels.forEach((label,i)=>$("category").add(new Option(label,i)));
   Object.keys(catalog.scores[catalog.models[0]]).forEach(key=>{
     const tr=node("tr");tr.append(node("td",key));
     catalog.models.forEach(name=>tr.append(node("td",(100*catalog.scores[name][key]).toFixed(2)+"%")));
     $("scores").append(tr);
   });
   lastSample=Math.max(0,catalog.samples.findIndex(([f])=>f==="14468-3-5-0.wav"));
   wait(false);
   if(catalog.samples.length)select(lastSample);
   else {
     const tools = document.querySelector(".toolbar");
     tools.replaceChildren(node("p","Drop a WAV here or choose Upload WAV to compare all three models."));
     document.querySelector(".heading p").textContent="Classify the first second of your recording on this computer.";
   }
 }catch(e){$("loading").textContent="Cannot load the catalog. Restart the local demo and refresh.";}
}
init();
