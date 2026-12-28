(()=>{
const get=id=>document.getElementById(id), models=window.lcisDemo, fmt=x=>x.toFixed(2), clock=x=>[Math.floor(x/3600),Math.floor(x/60)%60,Math.floor(x)%60].map(i=>String(i).padStart(2,'0')).join(':');
let sample=0, model=models[0], index=7, full=false, timer;
const cases=[[[2,1,2,4],[1,2,2,4],[1,2,3],[0,1,3],'两个 2 只能取一个，重复的值不能延长严格递增序列。'],[[4,1,3,5],[1,4,3,5],[1,2,3],[0,2,3],'两个数组都含有 4，但 4 和 1 在两边出现的顺序相反。'],[[1,1,3,3],[2,2,4,4],[],[],'没有共同的键，空序列的长度为 0。']];
function show(){
 const [a,b,x,y]=cases[sample], row=(l,v,w)=>'<span>'+l+'</span>'+v.map((n,i)=>'<b class="'+(w.includes(i)?'lit':'')+'">'+n+'</b>').join('');
 get('sequence').innerHTML='<div>'+row('A',a,x)+'</div><svg viewBox="0 0 400 42" preserveAspectRatio="none" aria-hidden="true">'+x.map((v,i)=>'<line x1="'+(50+100*v)+'" x2="'+(50+100*y[i])+'" y1="0" y2="42" stroke="#39a193" stroke-width="2"/>').join('')+'</svg><div>'+row('B',b,y)+'</div>';
 get('answer').textContent=(x.map(i=>a[i]).join(' → ')||'空序列')+'　 ·　长度 '+x.length;
 get('explain').textContent=cases[sample][4]
}
get('swap').onclick=()=>{sample=(sample+1)%cases.length;show()};show()
const btn=(i,t)=>'<button data-m="'+i+'">'+t+'</button>';
const table=(headers,rows)=>'<table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const tag=e=>'<strong class="'+(e>50?'win':'')+'">'+fmt(e)+'</strong>';
models.forEach((m,i)=>{
 get('models').add(new Option(m.name,i));
 m.avg=m.events.reduce((a,r,k)=>a+r[4]*((m.events[k+1]?.[0]??14400)-r[0]),0)/14400;
 m.last=m.events.at(-1)
});
get('board').innerHTML=table(['模型 ↗','综合 C','实验 E','理论 T','耦合 G','AUARC','交卷时间'],[...models].sort((a,b)=>b.last[4]-a.last[4]||b.avg-a.avg).map(m=>{
 const [s,e,t,g,c]=m.last;
 return [btn(models.indexOf(m),m.name),tag(c),fmt(e),t,g,fmt(m.avg),clock(s)]
}));
function plot(){
 const list=model.events, limit=full?14400:Math.ceil(model.last[0]/300)*300, wide=get('trace').clientWidth<480,W=wide?370:640,H=244;
 const X=s=>32+s/limit*(W-50),Y=v=>204-v*1.84;
 let svg='<svg role="img" aria-label="实验分、理论分和综合分随时间的变化" viewBox="0 0 '+W+' '+H+'">';
 for(const tick of [0,25,50,75,100])svg+='<path stroke="'+(tick===50?'#819995':'#dce6e3')+'" stroke-dasharray="'+(tick===50?'4 4':'none')+'" d="M32 '+Y(tick)+' H'+(W-18)+'"/><text x="24" y="'+(Y(tick)+4)+'" text-anchor="end">'+tick+'</text>';
 for(let t=0;t<=4;t++)svg+='<text x="'+X(limit*t/4)+'" y="229" text-anchor="'+(t===4?'end':'middle')+'">'+(limit*t/240)+(t===4?' 分钟':'')+'</text>';
 const now=list[index];svg+='<rect x="'+X(now[0])+'" y="16" width="'+Math.max(0,X(limit)-X(now[0]))+'" height="190" fill="#e9f1ef" opacity=".55"/>';
 for(const [k,color] of [[2,'#a76419'],[1,'#446cb0'],[4,'#007766']]){
  let d='M32 204';list.forEach(r=>d+=' H'+X(r[0])+' V'+Y(r[k]));
  svg+='<path d="'+d+' H'+X(limit)+'" fill="none" stroke="'+color+'" opacity=".27" stroke-width="2"/><path d="'+d.split(' H').slice(0,index+2).join(' H')+'" stroke="'+color+'" stroke-width="'+(k===4?3:2)+'" fill="none"/>';
  svg+='<circle cx="'+X(now[0])+'" cy="'+Y(now[k])+'" r="4.5" fill="'+color+'" stroke="white"/>';
 }
 get('trace').innerHTML=svg+'<path d="M'+X(now[0])+' 14 V208" stroke="#203d38" stroke-dasharray="2 3"/></svg>';
 get('trace').onclick=ev=>{const box=get('trace').getBoundingClientRect(),time=((ev.clientX-box.left)/box.width*W-32)/(W-50)*limit;stop();index=list.reduce((a,r,k)=>Math.abs(r[0]-time)<Math.abs(list[a][0]-time)?k:a,0);render()}
}
function render(){
 const list=model.events,[s,e,t,g,c,ok]=list[index],prev=list[index-1],last=index===list.length-1;
 get('seek').max=list.length-1;get('seek').value=index;
 get('backstep').disabled=!index;get('forwardstep').disabled=last;
 get('stamp').textContent=clock(s)+'　/　'+(last?'终稿':'第 '+(index+1)+' 次测试');
 get('point').innerHTML='<div><small>综合分 C</small><strong>'+fmt(c)+'</strong></div><div>实验 E<b>'+fmt(e)+'</b></div><div>理论 T<b>'+t+'</b></div><div>耦合 G<b>'+g+'</b></div>';
 let msg=!ok?'本次测试失败，综合分为零。':!t?'当前版本没有获得理论分，程序的实验表现还不能转化为综合分。':!g?'已有理论得分，但程序、方案和证明未通过一致性核查。':!e?'实验分为零，理论得分不能单独带来综合分。':c>50?'这一版超过了 50 分的联合参照。':'这一版通过耦合核查，综合分尚未超过 50。';
 if(model===models[0]&&index===7)msg='实验分从 45.42 降至 44.00，理论分从 0 升至 75。第 8 次测试第一次越过 50 分。';
 else if(last)msg='交卷。'+msg+' 此后分数保持到四小时结束。';
 else if(prev&&c>0&&prev[4]>0)msg+=(c===prev[4]?' 与上一版持平。':' 比上一版'+(c>prev[4]?'提高':'降低')+fmt(Math.abs(c-prev[4]))+' 分。');
 get('note').textContent=msg;plot()
}
function choose(i){
 stop();model=models[i];get('models').value=i;index=i===0?7:model.events.length-1;
 const [s,e,t,g,c]=model.last;
 get('graded').textContent=model.name+' 的终稿';
 get('equation').innerHTML=[['实验分 E',fmt(e)],['理论分 T',model.v+' × '+model.b+' = '+t],['耦合 G',g?'1　通过':'0　未通过'],['综合分 C',fmt(c)]].map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('');
 get('reason').innerHTML='<p><b>C = G × √(E × T)</b>　代入未取整的分数，综合分为 '+fmt(c)+'。'+(i===0?'Sol 改进了两项时间保证，贡献档为 75。关键的块转移引理由 Lean 核验，其余步骤通过审查，因此理论分为 75。程序的实验分低于 50，联合得分仍然胜出。':!g?'耦合未通过，综合分归零。':!t?'该版本没有得到经核验的理论贡献分。':t<=25?'理论分不超过 25，即使实验分达到 100，综合分也不能超过 50。':'理论分为 '+t+' 时，实验分需要超过 '+fmt(2500/t)+' 才能胜出。')+'</p>';
 get('history').innerHTML=table(['版本','用时','实验 E','理论 T','耦合 G','综合 C'],model.events.map(([s,e,t,g,c,ok],k)=>['<button data-step="'+k+'">'+(k===model.events.length-1?'终稿':'测试 '+(k+1))+'</button>',clock(s),ok?fmt(e):'失败',t,g,tag(c)]));
 render()
}
function stop(){clearInterval(timer);timer=null;get('play').textContent='▶ 回放'}
get('play').onclick=()=>{if(timer)return stop();index=0;render();get('play').textContent='Ⅱ 暂停';timer=setInterval(()=>{index++;render();if(index===model.events.length-1)stop()},1450)};
get('extent').onclick=()=>{full=!full;get('extent').textContent=full?'聚焦交卷前':'看满 4 小时';plot()};
get('models').onchange=e=>choose(+e.target.value);
get('seek').oninput=e=>{stop();index=+e.target.value;render()};
get('backstep').onclick=()=>{stop();index--;render()};
get('forwardstep').onclick=()=>{stop();index++;render()};
get('endstep').onclick=()=>{stop();index=model.events.length-1;render()};
get('board').onclick=e=>{if(e.target.dataset.m!=null){choose(+e.target.dataset.m);location.hash='run'}};
get('history').onclick=e=>{if(e.target.dataset.step!=null){stop();index=+e.target.dataset.step;render();get('run').scrollIntoView()}};
window.addEventListener('resize',plot);choose(0)
})();
