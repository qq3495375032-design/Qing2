'use strict';
const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
const paths={
 monitor:'M4 4h16q2 0 2 2v10H2V6q0-2 2-2M12 16v4m-5 0h10',
 plus:'M12 5v14M5 12h14',x:'M6 6l12 12M6 18 18 6',arrow:'m9 5 7 7-7 7',
 expand:'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5',up:'M12 20V4m-7 7 7-7 7 7',
 layers:'m2 8 10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',
 windows:'M8 8h13v12H8zM4 16H3V4h13v1M8 12h13',pause:'M6 5h4v14H6zM14 5h4v14h-4z',play:'M7 4v16l13-8z',
 settings:'M3 6h4m4 0h10M3 18h10m4 0h4M9 4a2 2 0 1 0 .01 0M15 16a2 2 0 1 0 .01 0M3 12h12m4 0h2M17 10a2 2 0 1 0 .01 0',
 message:'M5 4h14q2 0 2 2v10q0 2-2 2h-9l-6 3v-3q-1 0-1-2V6q0-2 2-2M7 9h10M7 13h6',
 scan:'M3 9V5q0-2 2-2h4m6 0h4q2 0 2 2v4M3 15v4q0 2 2 2h4m6 0h4q2 0 2-2v-4M5 12h14',
 eye:'M2 12Q12-4 22 12Q12 28 2 12M12 9a3 3 0 1 0 .01 0',
 history:'M3 11a9 9 0 1 1 2 7M3 5v6h5M12 7v5l4 2',
 erase:'m3 14 10-10q1-1 2 0l6 6-11 11H8l-5-5q-1-1 0-2M8 9l8 8M9 21h12',
 check:'M4 3h16q1 0 1 1v16q0 1-1 1H4q-1 0-1-1V4q0-1 1-1M7 12l3 3 7-7',
 square:'M4 3h16q1 0 1 1v16q0 1-1 1H4q-1 0-1-1V4q0-1 1-1',
 down:'m5 9 7 7 7-7',stop:'M5 5h14v14H5z'
};
const icon=k=>'<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="'+paths[k]+'"/></svg>';
$$('[data-i]').forEach(el=>el.innerHTML=icon(el.dataset.i));
const esc=v=>String(v??'').replace(/[&<>"']/g,s=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[s]));
const policyNames={'禁止':'仅本地','每次询问':'每次询问','会话内允许':'会话允许'};
const tiers={'-1':'仅观察','0':'瞬时记忆','5':'工作记忆 · 5 分钟','15':'工作记忆 · 15 分钟','30':'工作记忆 · 30 分钟'};
const opts=(obj,sel)=>Object.entries(obj).map(([k,v])=>'<option value="'+esc(k)+'" '+(String(sel)===k?'selected':'')+'>'+esc(v)+'</option>').join('');
const fmt=n=>Number(n).toLocaleString('zh-CN');
const clock=ms=>[Math.floor(ms/60000),Math.floor(ms/1000)%60].map(n=>String(n).padStart(2,'0')).join(':');
let state={rows:[]},drawer='',plan=null,mode='自动',purpose='自动',pending=null,frame='',turns=[],busyQuestion='',fold=false,link=null;
let submitting=false,reviewAgain=false,sentKnown='',toastId,stamp='',selectedEvent=0,lastFlow='',editId=0,activeModal='',testing=false;
const modes={'自动':'自动看图','当前':'仅当前图','历史':'查刚才','纯文字':'纯文字','高清':'局部高清'};
const focus=()=>state.rows.find(s=>s.label===state.focus);
const ident=s=>({label:s?.label,epoch:s?.epoch});
const todo=[];
function run(op,data={}){
 return new Promise(resolve=>{todo.push({op,data,resolve});drain()})
}
function drain(){
 if(pending||!todo.length)return;
 pending=todo.shift();
 window.chrome.webview.postMessage({op:pending.op,frame,known:plan?.number,drawer,zoom:activeModal==='live',...pending.data})
}
function feedback(msg=''){
 $('#feedback').textContent=msg;$('#feedback').hidden=!msg
}
function toast(msg){
 clearTimeout(toastId);$('#toast').textContent=msg;$('#toast').hidden=false;
 toastId=setTimeout(()=>$('#toast').hidden=true,3400)
}
function fail(msg){if(drawer)toast(msg);else feedback(msg)}
function invalidate(){
 editId++;sentKnown='';reviewAgain=false;
 if(plan||pending?.op==='preview'){plan=null;drawPlan();run('discardPlan')}
 feedback();controls()
}
function setMode(k,task='自动'){
 invalidate();mode=k;purpose=task;drawModes();controls();
 $('#q').placeholder=task!=='自动'?task+' · 输入问题…':mode==='纯文字'?'直接提问，不附画面…':'问 AVA 一个问题…'
}
function drawModes(){
 const shown=mode in modes?modes:{...modes,[mode]:mode};
 $('#modes').innerHTML=Object.entries(shown).map(([k,v])=>'<button data-mode="'+k+'" class="'+(k===mode&&purpose==='自动'?'selected':'')+'">'+v+'</button>').join('')+
 (purpose==='自动'?'':'<button class="selected" data-mode="自动">'+esc(purpose)+' ×</button>')
}
function controls(){
 const q=$('#q').value.trim();
 const pick=!plan&&(mode==='高清'||reviewAgain);
 $('#preview').disabled=!!state.busy||state.paused||submitting;
 $('#send').disabled=submitting||(!state.busy&&(state.paused||!q||!state.ticket||!!(plan&&(sentKnown!==plan.number||plan.q!==q))));
 $('#send').innerHTML=state.busy?'取消'+icon('stop'):pick?(mode==='高清'?'框选':'重新预览')+icon('scan'):state.online?(plan?'确认发送':'发送')+icon('up'):'本地查看'+icon('play');
 $('#send').title=state.busy?'取消请求':state.online?'回车发送本次问题与所选证据，可能计费。Alt + 回车仅预览。':'回车直接在本地查看，不联网。';
 $('#preview').title='可选，Alt + 回车检查本次内容';
}
function drawPlan(){
 controls();
 $('#evidence').hidden=!plan;
 if(!plan){$('#strip').replaceChildren();$('#fold').textContent='';return}
 let p=plan;
 let what=p.hits.length?p.hits.length+' 条记忆':p.items.length?p.items.length+' 张图 · '+(p.size/1024).toFixed(1)+' KiB':'纯文字';
 $('#fold').innerHTML=icon(fold?'arrow':'down')+what+(p.auto?' · 随答暂记':'')+(p.context?' · 附上轮':'')+(state.online?' · 预留 '+fmt(p.tokens)+' Token · 可能计费':' · 仅本地');
 $('#strip').hidden=fold||(!p.items.length&&!p.hits.length);
 $('#strip').innerHTML=p.items.map((x,i)=>'<div class="ev"><button data-img="'+i+'"><img src="'+x.src+'"><span>'+esc(x.label+' '+x.role)+'<br>'+esc(x.size)+'</span></button><button title="移除图片" data-cut="'+i+'">'+icon('x')+'</button></div>').join('')+
 p.hits.map(h=>'<div class="ev"><button class="violet" data-hit="'+h.id+'">'+esc(h.line.slice(0,24))+'</button><button title="移除记忆" data-omit="'+h.id+'">'+icon('x')+'</button></div>').join('');
 if(p.denied.length)feedback(p.denied.join(' · '));
}
function drawSources(s){
 const rows=s.rows, sel=rows.filter(x=>x.selected);
 $('#sourceCount').textContent=rows.length;
 const token=JSON.stringify([rows,s.focus]);
 if(token!==stamp){
 stamp=token;
 $('#sourceList').innerHTML=rows.length?rows.map(x=>'<div class="source '+(x.selected?'active':'')+'"><button class="label" data-toggle="'+x.label+'" title="'+esc(x.status+' · 点击加入或移出本次提问')+'">'+icon(x.selected?'check':'square')+
 '<span><b>'+esc(x.label+' · '+x.name)+'</b><small>'+esc(x.status+(x.demo?'':' · '+x.hwnd))+'</small></span></button><select title="更改外发策略会清除旧记录" class="policy '+(x.policy!=='禁止'?'allow':'')+'" data-policy="'+x.label+'">'+opts(policyNames,x.policy)+'</select>'+
 '<button data-manage="'+x.label+'" class="icon" title="查看或撤销">'+icon('arrow')+'</button></div>').join(''):
 '<div class="blank">'+icon('windows')+'<span>尚未添加窗口</span><small>只观察你主动选择的窗口</small></div>';
 $('#selection').innerHTML='<span>参与提问　'+sel.length+' / '+rows.length+'</span>'+(rows.length?'<button data-open="windows">管理来源</button>':'<button data-open="windows">添加窗口</button>');
 }
 const f=focus();
 $('#live').hidden=!s.frame;$('#noFrame').hidden=!!s.frame;$('#frameInfo').hidden=!s.frame;$('#expand').disabled=!s.frame;
 if(s.frame){
   let fr=s.frame;if(fr.src){$('#live').src=fr.src;frame=fr.id}
   $('#frameInfo').innerHTML='<b>'+esc(s.screen&&!f.demo?'授权全屏':f.label)+'</b><span>'+fr.width+'×'+fr.height+'</span><span>'+ (s.screen&&!f.demo?'合成':fr.buffered?'缓存 '+fr.buffered+' 帧':'仅当前')+'</span><span>'+esc(fr.updated)+'</span>'
 }else{frame='';$('#live').removeAttribute('src');$('#frameInfo').textContent='';$('#frameMsg').textContent=s.paused?'采集已暂停':f?.status||'选择窗口后显示画面'}
 let t=s.task;
 $('#summary').innerHTML='<div class="row"><span class="tag">'+(t?f.memory+' 分钟':f?.memory===0?'瞬时记忆':'未开启')+'</span><span class="ell">'+esc(t?.name||f?.label||'')+'</span><span class="space"></span><small>'+(t?t.count+' 条记录':'')+'</small></div><p>'+
 esc(t?(t.review?'任务待复核':t.fields.待办||t.fields.进度||t.fields.目标||(t.hints?.length?(t.hints[0].confirmed?'已确认 · ':'暂记 · ')+t.hints[0].topic+' · '+t.hints[0].value:t.summary.head)):f&&!f.safe?(f.localOption?'可在工作记忆中临时开启本机窗口记忆。':'仅当前画面 · 工作记忆中可切换来源。'):'在本次会话里接续任务与进度。')+'</p>';
 $('#welcome').textContent=s.paused?'观察已暂停':rows.length?'想了解画面里的什么？':'想一起看看什么？';
 $('#hint').textContent=s.paused?'恢复采集后可以继续提问。':rows.length?(s.online?'回车直接发送，Alt + 回车可先检查图片与记忆。':'当前仅在本机回放画面。启用真实模型后可获得解答。'):'选择一个窗口开始观察，或直接输入文字问题。';
}
function drawConversation(s,op){
 if(['reset','cancel','pause','local','config','openLocal','hint','disable','forget','tier','policy','note','confirmTask','grant','demo'].includes(op)){turns=[];busyQuestion=''}
 turns=turns.filter(t=>t.scope.every(([k,e])=>s.rows.some(x=>x.label===k&&x.epoch===e))&&
    (s.answer?.id===t.id || t.keep&&(s.busy||s.answer)));
 if(s.answer){
   let i=turns.findIndex(t=>t.id===s.answer.id);
   if(i<0)turns.push(s.answer);else turns[i]=s.answer;
   turns=turns.slice(-8)
 }
 if(!s.busy)busyQuestion='';
 let key=JSON.stringify([turns,s.busy,busyQuestion]);
 if(key===lastFlow)return;
 lastFlow=key;
 $('#intro').hidden=!!turns.length||s.busy;
 const bubble=q=>'<div class="message user">'+esc(q)+'</div>';
 $('#messages').innerHTML=turns.map(t=>{
   const meta=[t.model,t.sizes.join(' / '),t.usage,t.ms+' ms',t.stale?'依据已变化或过时':''].filter(Boolean).join('  ·  ');
   return bubble(t.q)+'<div class="message"><span class="meta" title="'+esc(meta)+'">'+esc(meta)+'</span>'+esc(t.body)+(t.noted?'<div><button data-open="memory" class="low violet">已暂记 · 查看或纠错</button></div>':'')+'</div>'
 }).join('')+(s.busy?bubble(busyQuestion)+'<div class="message">正在处理…</div>':'');
 $('#stream').scrollTop=$('#stream').scrollHeight
}
function render(s,op){
 const prev=state;
 if(prev.rows.some(x=>!s.rows.some(y=>x.label===y.label&&x.epoch===y.epoch))){
  feedback();$('#toast').hidden=true;busyQuestion='';
 }
 state=s;
 const active=s.rows.some(x=>x.ready);
 $('#status').classList.toggle('on',active&&!s.paused);
 $('#status').innerHTML='<i></i>'+(s.paused?'已暂停':!s.rows.length?'待观察':!active?'等待画面':s.rows.every(x=>x.demo)?'合成演示':'实时观察中');
 $('#online').classList.toggle('selected',s.online);$('#local').classList.toggle('selected',!s.online);
 $('#pause').disabled=!s.rows.length;$('#pause').setAttribute('aria-label',s.paused?'恢复采集':'暂停采集');$('#pause').title=s.paused?'恢复采集':'暂停采集';$('#pause').innerHTML=icon(s.paused?'play':'pause');
 $('#target').textContent=(s.online?s.model:'仅本地')+'  ·  '+(s.rows.filter(x=>x.selected).map(x=>x.label).join('、')||'未选来源');
 if(s.online)$('#target').textContent+='  ·  回车发送，可能计费';
 $('#target').title=s.url||'默认离线，不发送图片或文字';
 $('#quota').textContent='剩余 '+s.budget.calls+' 次 · '+fmt(s.budget.tokens)+' Token';
 drawSources(s);
 if(activeModal==='live'&&(!s.frame||prev.focus!==s.focus||prev.rows.some(x=>!s.rows.some(y=>y.label===x.label&&x.epoch===y.epoch))))dismiss();
 if(activeModal==='live'&&s.frame?.src&&$('#zoom'))$('#zoom').src=$('#live').src;
 if(activeModal==='plan'&&(!s.preview||plan?.number!==s.preview?.number))dismiss();
 if(!s.preview&&plan){
   if(!['send','direct','discardPlan','cancel','reset'].includes(op))reviewAgain=true;
   plan=null;drawPlan()
 }
 else if(s.preview?.items&&s.preview.number!==plan?.number){
   plan=s.preview;reviewAgain=false;sentKnown=plan.number;fold=false;drawPlan()
 }
 controls();drawConversation(s,op);
 if(s.notice)feedback(s.notice);
 if(prev.busy&&!s.busy&&!s.answer)feedback(s.debug);
 if(drawer==='memory')updateMemory();
 if(drawer==='settings')updateSettings();
 if(drawer==='source'&&(!focus()||prev.focus!==s.focus||prev.rows.find(x=>x.label===s.focus)?.epoch!==focus().epoch))closeDrawer()
}
window.chrome.webview.addEventListener('message',e=>{
 const call=pending;pending=null;
 if(!call)return;
 let r=e.data;testing=!!r.test;
 try{
   render(r.state,call.op);
   if(r.error)fail(r.error);
   call.resolve(r.error?null:r.extra||true)
 }catch(err){call.resolve(null);feedback('界面更新失败，请重新启动。');if(testing)report(false,err.message)}
 drain()
});
function dismiss(){$('#modal').close();$('#modalBody').replaceChildren();activeModal=''}
function modal(title,html,type='plan',wide=false){
 dismiss();activeModal=type;
 $('#dialogTitle').textContent=title;$('#modalBody').innerHTML=html;
 $('#modal').classList.toggle('wide',wide);$('#modal').showModal()
}
function details(){
 if(!plan)return;
 modal('核对本次内容', '<p>'+esc(state.online?state.url+' · '+state.model:'仅本地，不联网')+'</p>'+
 plan.items.map((i,n)=>'<div class="row"><button class="low" data-img="'+n+'">'+esc(i.label+' · '+i.why+' · '+i.size+' · '+i.age+' 秒前')+'</button><button class="danger" data-remove-source="'+n+'">移除来源</button></div>').join('')+
 plan.hits.map(h=>'<div class="box">'+esc(h.label+' · '+h.why+' · '+h.age+' 秒前 · '+h.state)+'<p>'+esc(h.line)+'</p><button data-omit="'+h.id+'">移除</button></div>').join('')+
 '<h3>实际问题与附加内容</h3><pre>'+esc(plan.text)+'</pre>'+(plan.system?'<h3>模型指令</h3><pre>'+esc(plan.system)+'</pre>':''))
}
function zoom(i){
 if(!plan)return;const item=plan.items[i];
 modal(item.label+' · '+item.size+' · '+item.why,
 (item.hd?'<p>拖选要发送的区域，应用后请核对新预览。也可以保留整张高清图。</p>':'')+
 '<div class="'+(item.hd?'crop':'')+'"><img id="zoom" src="'+item.src+'"><div id="rect" hidden></div></div>'+
 (item.hd?'<div class="actions"><button class="primary" id="applyCrop" disabled>应用裁切</button><button id="keep">保留此图</button></div>':''),'plan',true);
 if(!item.hd)return;
 const area=$('.crop'),box=$('#rect'),pic=$('#zoom');let start,rect;
 const pos=e=>{let r=area.getBoundingClientRect();return [Math.max(0,Math.min(e.clientX-r.left,r.width)),Math.max(0,Math.min(e.clientY-r.top,r.height))]};
 area.onpointerdown=e=>{start=pos(e);area.setPointerCapture(e.pointerId);box.hidden=true;$('#applyCrop').disabled=true;rect=null};
 area.onpointermove=e=>{
  if(!start)return;
  let [x,y]=pos(e),l=Math.min(x,start[0]),t=Math.min(y,start[1]),w=Math.abs(x-start[0]),h=Math.abs(y-start[1]);
  Object.assign(box.style,{left:l+'px',top:t+'px',width:w+'px',height:h+'px'});box.hidden=false;
  let r=area.getBoundingClientRect();
  rect=[l,t,l+w,t+h].map((v,j)=>Math.round(v*(j%2?pic.naturalHeight/r.height:pic.naturalWidth/r.width)));
  $('#applyCrop').disabled=rect[2]-rect[0]<16||rect[3]-rect[1]<16
 };
 area.onpointerup=area.onpointercancel=()=>start=null;
 $('#keep').onclick=dismiss;
 $('#applyCrop').onclick=()=>{if(rect&&plan){dismiss();run('crop',{number:plan.number,rect})}}
}
let memoryKey='',eventStamp='',drawerSerial=0;
function closeDrawer(){
 const old=drawer;drawer='';drawerSerial++;
 $('#drawer').classList.remove('open');$('#drawer').inert=true;$('#veil').hidden=true;
 $('.shell').inert=false;$('#drawerBody').replaceChildren();selectedEvent=0;memoryKey='';eventStamp='';
 if(old==='windows')run('dropList');
 if(old==='settings')run('discard')
}
function openDrawer(name){
 closeDrawer();drawer=name;
 $('#drawerTitle').textContent=({windows:'选择观察窗口',memory:'会话工作记忆',settings:'模型与设置',source:'窗口权限'})[name];
 $('#veil').hidden=false;$('.shell').inert=true;$('#drawer').inert=false;$('#drawer').classList.add('open');$('#close').focus();
 const body=$('#drawerBody');body.scrollTop=0;
 if(name==='windows')windowsPanel(body,drawerSerial);
 if(name==='memory'){updateMemory();run('sync')}
 if(name==='settings')settingsPanel(body);
 if(name==='source')sourcePanel(body)
}
const chooser=()=>'<div class="row"><label>当前来源</label><select id="focusSelect">'+opts(Object.fromEntries(state.rows.map(x=>[x.label,x.label+' · '+x.name+(x.safe?' · 支持记忆':x.localOnly?' · 本机记忆中':x.localOption?' · 可临时开启':' · 仅当前')])),state.focus)+'</select></div>';
function sourcePanel(body){
 const s=focus();if(!s)return closeDrawer();
 body.innerHTML='<h3>'+esc(s.label+' · '+s.name)+'</h3><p>'+esc(s.status)+' · '+(s.demo?'合成演示':'窗口 '+s.hwnd)+'</p><p>查看画面不等于选择参与提问。点击来源行勾选或取消。</p>'+
 '<div class="box"><h3>主动发送权限</h3><select data-policy="'+s.label+'">'+opts(policyNames,s.policy)+'</select><p>修改后清空此来源的旧画面、记忆和待发内容。会话允许也需要主动发送。</p></div>'+
 '<div class="actions"><button data-open="memory" class="low">管理记忆</button><button id="remove" class="danger">停止观察并撤权</button></div>';
 $('#remove').onclick=()=>run('remove',ident(s))
}
async function windowsPanel(body,serial){
 body.innerHTML='<p>正在核验可观察窗口…</p>';
 const r=await run('list');
 if(drawerSerial!==serial)return;
 if(!r){body.innerHTML='<p>无法载入列表。确认窗口已打开且可见。</p><button data-open="windows" class="low">重试</button>';return}
 body.innerHTML='<p>只观察本次选中的窗口。浏览器仅看当前图，授权涵盖该窗口以后显示的页面。</p>'+
 '<div class="row"><input type="search" id="filter" placeholder="搜索窗口名称"><button data-open="windows" class="low">刷新</button></div><div id="choices" class="scroll" style="max-height:33vh"></div>'+
 '<div class="box"><div class="row"><label>画面范围</label><select id="screen">'+opts(['独立窗口视图',...r.displays],r.monitor)+'</select></div><p id="screenHint"></p>'+
 '<div class="row"><label>外发策略</label><select id="policy">'+opts(policyNames,'禁止')+'</select></div>'+
 '<label class="check"><input id="instant" type="checkbox">为支持的窗口开启瞬时记忆</label>'+
 '<details><summary>应用偏好与批量勾选</summary><p>仅适用于可验证的应用。新窗口不会自动加入。工作记忆需另行开启。</p>'+
 '<button class="low" id="same">勾选同应用可见实例</button><button id="pref">载入偏好</button>'+
 '<label class="check"><input type="checkbox" id="save">记住应用偏好</label></details></div>'+
 '<p>重新授权会清除对应记录。变更画面范围会清空所有来源的旧画面和记忆。</p><button class="primary" id="grant" disabled>开始观察</button>';
 const list=$('#choices');
 list.innerHTML=r.options.map((x,n)=>'<label class="check"><input type="checkbox" data-n="'+n+'"><span>'+esc(x.title)+'<br><small>'+esc((x.product?x.product+' · ':'')+x.hwnd+' · '+(x.safe?'支持记忆':x.localOption?'可在工作记忆中临时开启':'仅当前')+(x.active?' · 正在观察':''))+'</small></span></label>').join('')||'<p>没有可选窗口。请将窗口从最小化恢复。</p>';
 const checked=()=>Array.from(list.querySelectorAll('input:checked')).map(el=>r.options[+el.dataset.n]);
 function count(){
  let sel=checked();$('#grant').disabled=!sel.length;$('#grant').textContent='开始观察'+(sel.length?' · '+sel.length+' 个窗口':'');
  $('#instant').disabled=!sel.some(t=>t.safe)
 }
 $('#filter').oninput=e=>{let q=e.target.value.toLowerCase();list.querySelectorAll('input').forEach(input=>{input.parentElement.hidden=!r.options[+input.dataset.n].title.toLowerCase().includes(q);if(input.parentElement.hidden)input.checked=false});count()};
 $('#screen').onchange=()=>$('#screenHint').textContent=+$('#screen').value?'授权窗口全屏视图，仅合成所选显示器的授权可见部分。':'独立窗口可能包含被遮住的部分。';
 $('#screen').onchange();
 list.onchange=count;
 $('#same').onclick=()=>{const x=checked();if(x.length!==1||!x[0].safe||!x[0].app)return toast('请只选一个身份可核实的原生窗口。');list.querySelectorAll('input').forEach(input=>{let t=r.options[+input.dataset.n];if(!input.parentElement.hidden&&t.safe&&x[0].app===t.app)input.checked=true});count()};
 $('#pref').onclick=async()=>{if(checked().length!==1)return toast('请只选一个窗口。');let result=await run('pref',{id:checked()[0].id});if(result&&serial===drawerSerial){$('#instant').checked=result.memory;$('#policy').value=result.policy}};
 $('#grant').onclick=async()=>{let ok=await run('grant',{ids:checked().map(x=>x.id),screen:+$('#screen').value,policy:$('#policy').value,memory:$('#instant').checked,save:$('#save').checked});if(ok){setMode('自动');closeDrawer()}}
}
function windowMemoryPanel(s){
 if(s.localOnly)return '<div class="box"><h3>本机窗口记忆 · '+s.memory+' 分钟</h3><p>已关闭此来源外发。时间线覆盖整个窗口，同名文档或场景可能混在一起。标题改变、暂停或改权限会结束授权。</p><button id="endLocal" class="danger">结束并清空本次记忆</button></div>';
 if(!s.localOption)return '<div class="box"><h3>此来源仅支持当前画面</h3><p>'+(s.verified===false?'无法核实程序文件或 Windows 包身份。':'此窗口可能承载多个网页，尚未识别为受支持的独立桌面应用。')+'你可以在上方切换到支持记忆的来源，或添加独立文档、游戏窗口。</p><button data-open="windows">选择其他窗口</button></div>';
 return '<div class="box"><h3>本机窗口记忆</h3><p>'+(s.product?'已识别 '+esc(s.product)+' 桌面版。记忆以整个窗口为范围，切换对话或项目时请先结束记忆。':'选定的整个窗口都可能被记录，包括同名文档或切换后的内容。')+'请先把需要的内容放在单独窗口。</p><select id="localMinutes">'+opts({5:'5 分钟',15:'15 分钟',30:'30 分钟'},5)+'</select><label class="check"><input id="localConsent" type="checkbox">允许本次记住这个窗口，关闭此来源外发</label><small>只在内存中保留近期画面、时间线和手动记录。不开启文字识别或云端暂记。标题变化或暂停即清空。</small><button class="primary" id="openLocal" disabled>仅本次开启</button></div>'
}
function updateMemory(){
 const s=focus(),b=$('#drawerBody'),t=state.task;
 const hash=JSON.stringify([s?.label,s?.epoch,s?.memory,state.rows.map(x=>x.label)]);
 if(hash!==memoryKey){
  selectedEvent=0;memoryKey=hash;eventStamp='';
  b.innerHTML=!s?'<p>请先选择需要观察的窗口，也可以在设置中启用离线演示。</p><button class="primary" data-open="windows">选择窗口</button><button data-open="settings">合成演示</button>':
  chooser()+(s.safe?'<div class="box"><h3>记忆时限</h3><select id="tier">'+opts(tiers,s.memory)+'</select><p>5、15、30 分钟档包含本地前台时间线。应用后清除本来源的旧画面和记录，外发权限保持不变。</p><label class="check"><input type="checkbox" id="autoNote" '+(t?.auto?'checked':'')+'>随问答暂记主题、卡点和建议</label><small>仅真实单窗口当前图。可能增加 Token，不追加请求。未确认内容可用于接续，外发沿用窗口授权。</small>'+(s.demo?'':'<label class="check"><input id="scan" type="checkbox" '+(t?.ocr?'checked':'')+'>稳定时本地识别题号与错误码</label><small>仅本地时间线，不随问题发送。</small>')+'<button class="primary" id="apply">应用并清除旧记录</button></div>':windowMemoryPanel(s))+
  (t?'<div id="activity" class="box"></div><div id="suggestions"></div><div class="actions"><button id="resume" class="low violet">继续任务</button><button id="recall" class="low">回溯</button><button id="review">复核此任务</button></div>'+
  '<div class="box"><h3>任务记录</h3><div class="row"><input maxlength="24" placeholder="任务名" id="task"><select id="kind">'+opts(Object.fromEntries(["进度","待办","目标","结论","标记","弹窗","错误","推断","预测"].map(k=>[k,k])))+'</select></div>'+
  '<input maxlength="96" placeholder="例如：第二题的负号还需确认" id="value"><div class="actions"><button id="add" class="primary">新增</button><button id="correct" disabled>纠正选中项</button><button id="derive" disabled>按此推断</button></div><small>现在变了请新增，当时记错才用纠正。自动记录画面变化；此处也可手动补充。</small></div><h3>会话时间线</h3><div id="events"></div>':'')+
  '<div class="actions"><button class="danger" id="forget">清除此窗口记忆</button><button id="disable" class="danger">关闭全部记忆</button></div>';
  if(!s)return;
  $('#focusSelect').onchange=e=>run('view',ident(state.rows.find(x=>x.label===e.target.value)));
  if($('#openLocal')){
   $('#localConsent').onchange=()=>{$('#openLocal').disabled=!$('#localConsent').checked};
   $('#openLocal').onclick=async()=>{
    if(!$('#localConsent').checked)return;
    if(await run('openLocal',{...ident(s),minutes:+$('#localMinutes').value,consent:true}))
     toast('本机窗口记忆已开启。此来源已禁止外发。')
   }
  }
  if($('#endLocal'))$('#endLocal').onclick=()=>run('forget',ident(s));
  if($('#apply'))$('#apply').onclick=()=>run('tier',{...ident(s),minutes:+$('#tier').value,auto:$('#autoNote').checked,ocr:!!$('#scan')?.checked});
  $('#disable').onclick=()=>run('disable');$('#forget').onclick=()=>run('forget',ident(s));
  if(t){
   if(s.demo&&t.auto&&!state.online){
    const btn=document.createElement('button');btn.textContent='载入模拟回答 · 试用暂记';btn.className='low';
    btn.onclick=()=>run('tryMemory',ident(s));$('#suggestions').before(btn)
   }
   $('#task').value=t.name;
   const note=async type=>{
    const success=await run('note',{...ident(s),task:$('#task').value,kind:type==='derive'?'推断':$('#kind').value,
      value:$('#value').value,correct:type==='correct'?selectedEvent:0,depends:type==='derive'?selectedEvent:0});
    if(success&&$('#value')){$('#value').value='';selectedEvent=0;eventStamp='';toast('已更新，本次会话有效。')}
   };
   for(let k of ['add','derive','correct'])$('#'+k).onclick=()=>note(k);
   $('#review').onclick=async()=>{if(await run('confirmTask',{...ident(s),task:$('#task').value}))toast('已复核任务，原到期时间不变。')};
   for(let [key,name] of [['resume','继续任务'],['recall','回溯']])$('#'+key).onclick=async()=>{
    if(!s.selected||state.rows.filter(x=>x.selected).length!==1)return toast('请在来源栏只勾选这个窗口。');
    closeDrawer();setMode('自动',name);$('#q').value=name==='继续任务'?'上次做到哪里了？':'刚才记录了什么？';$('#q').select();$('#q').focus()
   }
  }
 }
 if(t&&$('#activity')){
   const m=t.summary;
   $('#activity').innerHTML='<h3>本地时间线 · '+esc(s.label)+'</h3><p>'+esc(m.head)+'</p><small>前台停留不代表工作进度。未采样的间隔不计入。'+(t.ocr?' · '+esc(t.scan):'')+'</small>'+
      m.lines.map(line=>'<p>'+esc(line)+'</p>').join('');
   const panel=$('#suggestions'),stamp=t.hints.map(h=>h.id+':'+Number(h.confirmed)+':'+h.value).join('|');
   if(panel.dataset.stamp!==stamp){
    panel.dataset.stamp=stamp;
    panel.innerHTML=(t.auto?'<h3>问答记忆</h3>':'')+(t.auto&&!t.hints.length?'<p>尚无建议。回复里有可用线索时会显示在这里。</p>':'')+
     t.hints.map(h=>'<div class="box"><small>'+esc(clock(h.time))+' · '+(h.crop?'局部图 · ':'')+(h.confirmed?'用户确认':'模型推断 · 待核实')+'</small><h3>'+esc(h.topic)+' · '+esc(h.kind)+'</h3><p>'+esc(h.value)+'</p><div class="actions">'+(h.confirmed?'':'<button class="primary" data-ok="'+h.id+'">确认</button>')+'<button data-fix="'+h.id+'">纠错</button><button data-del="'+h.id+'">忘记</button></div><div hidden id="edit'+(-h.id)+'"><input maxlength="48" autocomplete="off"><button>保存并确认</button></div></div>').join('');
    for(const h of t.hints){
      const send=(action,value='')=>run('hint',{...ident(s),id:h.id,action,value});
      const button=panel.querySelector('[data-ok="'+h.id+'"]');
      if(button)button.onclick=()=>send('confirm');
      panel.querySelector('[data-del="'+h.id+'"]').onclick=()=>send('forget');
      const edit=$('#edit'+(-h.id)),input=edit.querySelector('input');
      panel.querySelector('[data-fix="'+h.id+'"]').onclick=()=>{edit.hidden=false;input.value=h.value;input.focus()};
      edit.querySelector('button').onclick=()=>send('correct',input.value.trim());
    }
   }
 }
 if(!$('#events')||!state.events)return;
 let key=JSON.stringify([state.events,selectedEvent]);
 if(eventStamp===key)return;eventStamp=key;
 if(!state.events.some(x=>x.id===selectedEvent))selectedEvent=0;
 $('#correct').disabled=$('#derive').disabled=!selectedEvent;
 $('#events').innerHTML=state.events.map(e=>'<button class="history '+(e.id===selectedEvent?'active':'')+'" data-event="'+e.id+'"><small>#'+e.id+' · '+clock(e.time)+' · '+esc(e.task)+' '+esc(e.kind)+' · '+esc(e.valid)+(e.by?' → #'+e.by:'')+'</small>'+esc(e.value)+'<small>'+esc(e.state.includes('EXPIRED')?'原图已过期':e.state)+'</small></button>').join('')||'<small>暂无记录。</small>'
}
function settingsPanel(body){
 body.innerHTML='<h3>真实模型</h3><p>启用不会自动发送。换服务或关闭联网会撤销已联网的外发授权。每次模型请求可能计费。</p>'+
 '<div class="box"><p id="svc"></p><button class="low" id="read">读取本机百炼配置</button>'+
 '<details id="custom"><summary>临时配置</summary><input id="url" placeholder="https://服务地址/v1" autocomplete="off"><input id="model" placeholder="视觉模型名称" autocomplete="off"><input id="key" type="password" autocomplete="new-password" placeholder="临时密钥，不保存"></details>'+
 '<p id="saved"></p><div class="actions"><button id="enable" class="primary">确认启用</button><button id="offline">关闭联网</button></div></div>'+
 '<h3>合成演示</h3><p>仅生成本地牌桌，不会选取真实窗口。演示默认仅本地。</p><div class="actions"><button class="low" id="demo">启用演示</button><button data-move="play">连出两张</button><button data-move="draw">抽一张</button><button data-move="flash">短暂弹窗</button></div>'+
 '<h3>提问选项</h3><div class="row"><select id="link">'+opts({'auto':'自动追问','yes':'接上轮','no':'独立问'},link===null?'auto':link?'yes':'no')+'</select><button class="low" id="mixed">当前＋历史</button><button class="low" id="always">随问看图</button></div>'+
 '<h3>本次用量</h3><div id="stats" class="box"></div><details><summary>会话诊断日志</summary><div id="logs"></div></details>'+
 '<div class="actions"><button id="offAll" class="danger">关闭全部记忆</button><button id="reset" class="danger">停止观察并清空会话</button></div><small>AVA 5.14.4.2 · WebView2</small>';
 let saved=false;
 $('#read').onclick=async()=>{let x=await run('load');if(x&&$('#saved')){saved=true;$('#saved').textContent=x.url+' · '+x.model;$('#custom').open=false;$('#key').value=''}};
 $('#custom').ontoggle=()=>{if($('#custom')?.open){saved=false;$('#saved').textContent=''}};
 $('#enable').onclick=async()=>{
  if(!saved&&!$('#custom').open)return toast('请先读取配置或填写临时配置。');
  const config={saved,url:$('#url').value,model:$('#model').value,key:$('#key').value};
  $('#key').value='';
  if(await run('config',config))closeDrawer()
 };
 $('#offline').onclick=()=>run('local');
 $('#link').onchange=e=>{link=({auto:null,yes:true,no:false})[e.target.value];invalidate()};
 $('#mixed').onclick=()=>{closeDrawer();setMode('当前＋历史')};
 $('#always').onclick=()=>{closeDrawer();setMode('随问看图')};
 $('#demo').onclick=async()=>{if(await run('demo')){closeDrawer();setMode('自动');$('#q').value='现在该怎么做'}};
 $('#reset').onclick=async()=>{await run('reset');$('#q').value='';closeDrawer();setMode('自动')};
 $('#offAll').onclick=()=>run('disable');updateSettings()
}
function updateSettings(){
 if(!$('#stats'))return;
 const b=state.budget;$('#svc').textContent=state.online?state.url+' · '+state.model:'当前仅本地';
 $('#stats').innerHTML='<p>'+esc(state.usage||'暂无用量回执')+'</p><small>实际 '+fmt(b.actual)+' · 估算 '+fmt(b.estimate)+' · 预留 '+fmt(b.reserved)+' Token<br>无回执 '+b.missing+' 次 · 剩余图片 '+b.images+' 张</small>';
 $('#logs').innerHTML=(state.log||[]).slice().reverse().map(([ms,line])=>'<p>'+clock(ms)+'　'+esc(line)+'</p>').join('')
}
function getSource(k){return state.rows.find(x=>x.label===k)}
function localHistory(q){
 if(!/(我刚才|这段时间|过去|最近|刚才|这)(的)?(半小时|[一二三五十\d]+分钟)?(里|内)?(我)?(都)?(做了|干了|在做|在干)|^(本地)?(时间线|活动记录)[？?。]?$/.test(q))return false;
 if(!state.task)feedback('请先开启当前窗口的会话工作记忆。');
 openDrawer('memory');return true
}
function requestData(q){
 return {q,mode:mode==='高清'?'当前':mode,hd:mode==='高清',link,purpose}
}
async function preview(){
 if(state.busy||pending?.op==='preview')return;
 const q=$('#q').value.trim();
 if(!q){feedback('请先输入问题。');$('#q').focus();return}
 if(localHistory(q))return;
 feedback();let token=editId;
 const ok=await run('preview',requestData(q));
 if(!ok||token!==editId||!plan)return;
 if(mode==='高清')zoom(0);
 if(!state.online)feedback('当前仅在本机回放。需要模型回答时，请切换到「真实模型」。');
 else if(!plan.denied.length)feedback('发送至 '+state.model+'  ·  '+state.url);
 if(state.online&&!plan.denied.length&&plan.items.length&&state.rows.some(s=>s.selected&&!s.safe))feedback('仅当前图  ·  '+state.model+'  ·  '+state.url)
}
async function dispatch(subset=false){
 if(submitting)return;
 if(state.busy)return run('cancel');
 const q=$('#q').value.trim();
 if(!q||state.paused||!state.ticket)return;
 if(!plan&&localHistory(q))return;
 if(!plan&&(mode==='高清'||reviewAgain))return preview();
 if(pending?.op==='preview'||todo.some(t=>t.op==='preview'))return;
 if(plan&&(sentKnown!==plan.number||plan.q!==q))return;
 if(plan?.denied.length&&!subset){
  modal('部分来源不可用','<p>'+esc(plan.denied.join(' · '))+'</p><button id="subset" class="primary">仅使用剩余证据</button>');
  $('#subset').onclick=()=>{dismiss();dispatch(true)};return
 }
 const token=editId;
 const command=plan?'send':'direct';
 const data=plan?{q,number:plan.number,approved:true,subset}:{...requestData(q),ticket:state.ticket,approved:true};
 submitting=true;busyQuestion=q;controls();feedback();
 try{
  const ok=await run(command,data);
  if(ok&&editId===token){$('#q').value='';$('#q').focus();reviewAgain=false}
 }finally{submitting=false;controls()}
}
function showFrame(){
 if(!state.frame)return;
 modal('实时预览','<img id="zoom" src="'+$('#live').src+'">','live',true)
}

$('#q').oninput=invalidate;
$('#q').onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing&&e.keyCode!==229&&!e.repeat){e.preventDefault();if(state.busy||submitting)return;if(e.altKey)preview();else dispatch()}};
$('#preview').onclick=preview;
$('#send').onclick=()=>dispatch();
$('#discardPlan').onclick=()=>{invalidate();reviewAgain=true;controls()};
$('#detail').onclick=details;
$('#fold').onclick=()=>{fold=!fold;drawPlan()};
$('#expand').onclick=$('#live').onclick=showFrame;
$('#clear').onclick=async()=>{turns=[];feedback();await run('cancel');$('#q').value=''};
$('#pause').onclick=()=>run('pause');
$('#local').onclick=()=>{if(state.online)run('local')};
$('#online').onclick=()=>openDrawer('settings');
$('#close').onclick=$('#veil').onclick=closeDrawer;
$('#dismiss').onclick=dismiss;
$('#modal').oncancel=e=>{e.preventDefault();dismiss()};
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&drawer&&!activeModal)closeDrawer()});
document.addEventListener('change',e=>{
 let k=e.target.dataset.policy;
 if(k)run('policy',{...ident(getSource(k)),policy:e.target.value}).then(ok=>{stamp='';if(ok)toast('权限已更新，此窗口的旧记录已清除。')})
});
document.addEventListener('click',async e=>{
 let b=e.target.closest('button');if(!b||b.disabled)return;
 let a=b.dataset;
 if(a.open)openDrawer(a.open);
 if(a.mode)setMode(a.mode);
 if(a.move){await run('move',{what:a.move});closeDrawer()}
 if(a.toggle)run('toggle',ident(getSource(a.toggle)));
 if(a.manage){let ok=await run('view',ident(getSource(a.manage)));if(ok)openDrawer('source')}
 if(a.suggest){
  if(!state.rows.length)return openDrawer(a.suggest==='继续任务'?'memory':'windows');
  if(a.suggest==='继续任务'&&!state.task)return openDrawer('memory');
  setMode(a.suggest==='继续任务'?'自动':a.suggest,a.suggest==='继续任务'?'继续任务':'自动');
  $('#q').value=({'当前':'请解读当前画面','历史':'刚才发生了什么？','继续任务':'上次做到哪里了？'})[a.suggest];$('#q').focus()
 }
 if(a.img!=null)zoom(+a.img);
 if(a.hit)details();
 if((a.omit||a.cut!=null||a.removeSource!=null)&&plan){
  dismiss();
  await run('trim',{number:plan.number,id:+a.omit,index:+(a.cut??a.removeSource),source:a.removeSource!=null})
 }
 if(a.event){
  selectedEvent=+a.event;const x=state.events.find(i=>i.id===selectedEvent);
  if(x){$('#task').value=x.task;if(['目标','进度','结论','待办','标记','错误','弹窗','推断','预测'].includes(x.kind))$('#kind').value=x.kind;updateMemory()}
 }
});
function report(ok,msg){window.chrome.webview.postMessage({op:'checked',ok,report:msg})}
async function selfTest(){
 const wait=ms=>new Promise(res=>setTimeout(res,ms));
 function check(b,msg){if(!b)throw Error(msg)}
 try{
  await wait(450);
  window.chrome.webview.postMessage({renderFixture:'welcome'});await wait(450);
  check(!state.online&&!state.rows.length,'default');
  check(document.documentElement.scrollWidth<=innerWidth&&$('#send').getBoundingClientRect().right<innerWidth,'layout');
  const box=document.createElement('div');
  box.innerHTML=windowMemoryPanel({localOption:true});
  check(box.querySelector('#openLocal').disabled&&!box.querySelector('#localConsent').checked,'opt in');
  box.innerHTML=windowMemoryPanel({localOption:true,product:'Codex'});
  check(box.textContent.includes('Codex')&&box.querySelector('#openLocal').disabled,'desktop app');
  box.innerHTML=windowMemoryPanel({localOnly:true,memory:5});
  check(!!box.querySelector('#endLocal')&&!box.querySelector('#autoNote'),'local only');
  box.innerHTML=windowMemoryPanel({localOption:false});
  check(!box.querySelector('#openLocal'),'no browser grant');
  await run('demo');await wait(480);
  check(state.frame&&focus().demo,'demo');
  showFrame();await run('sync');check(state.frame.id.startsWith('full:'),'zoom');dismiss();
  openDrawer('settings');
  check(!!$('#demo')&&!!$('#enable')&&!!$('#link'),'settings');
  closeDrawer();
  check(document.querySelectorAll('.policy').length===1,'policy');
  $('#q').value='现在该怎么做';$('#q').dispatchEvent(new Event('input'));
  check(!$('#send').disabled&&!plan,'direct ready');
  $('#q').dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',isComposing:true}));
  check(!submitting,'IME');
  $('#q').dispatchEvent(new KeyboardEvent('keydown',{key:'Enter'}));
  await wait(630);await run('sync');
  check(state.answer?.body&&!plan&&state.frame.buffered,'direct enter');
  $('#q').value='现在该怎么做';await preview();
  check(plan?.items.length===1,'preview');window.chrome.webview.postMessage({renderFixture:'evidence'});await wait(450);
  await dispatch();await wait(650);await run('sync');
  check(state.answer?.body,'reply');window.chrome.webview.postMessage({renderFixture:'demo'});await wait(420);
  openDrawer('memory');$('#tier').value='15';$('#autoNote').checked=true;$('#apply').click();await wait(900);await run('sync');
  $('#task').value='工程力学';$('#kind').value='待办';$('#value').value='第二题符号';$('#add').click();
  await wait(420);await run('sync');
  check(state.task?.fields?.待办==='第二题符号'&&state.task.auto&&$('#activity').textContent.includes('前台采样'),'ledger + auto + timeline');
  await run('tryMemory',ident(focus()));await run('sync');
  check(state.task.hints.length===2&&$('#suggestions [data-ok]'),'show hints');
  $('#suggestions [data-ok]').click();await wait(350);await run('sync');
  check(state.task.hints.some(x=>x.confirmed),'confirm');
  $('#suggestions [data-fix]').click();
  const input=$('#suggestions div:not([hidden])>input');input.value='核对抽牌';input.nextElementSibling.click();await wait(350);await run('sync');
  check(state.task.hints.some(x=>x.value==='核对抽牌'),'correct');
  $('#suggestions').scrollIntoView({block:'center'});
  $('#toast').hidden=true;window.chrome.webview.postMessage({renderFixture:'memory'});await wait(450);
  $('#suggestions [data-del]').click();await wait(350);await run('sync');check(state.task.hints.length===1,'forget');
  closeDrawer();$('#q').value='最近半小时我干了什么';await preview();check(drawer==='memory'&&!plan,'local activity');
  closeDrawer();$('#q').value='那第二题呢';await preview();check(plan?.hits.length,'memory');
  await run('discardPlan');setMode('高清');$('#q').value='当前图';await preview();
  check(activeModal==='plan','crop dialog');dismiss();
  await run('crop',{number:plan.number,rect:[0,0,96,96]});check(plan?.items[0]?.size==='96×96','crop');
  await run('pause');check(state.paused&&!state.frame&&!plan&&!state.answer,'pause');
  await run('reset');check(!state.rows.length,'reset');
  report(true,'desktop-app/window-opt-in/demo/direct/preview/reply/memory/timeline/confirm/edit/forget/crop/pause/reset')
 }catch(e){report(false,e.message+' '+e.stack?.split('\n')[1])}
}
drawModes();
run('sync').then(()=>{if(testing)selfTest()});
setInterval(()=>{if(!pending&&!todo.length)run('sync')},280);
