'use strict';
const $ = (s,root=document)=>root.querySelector(s);
const all = (s,root=document)=>Array.from(root.querySelectorAll(s));
const byId = s=>document.getElementById(s);
const on = (s,fn)=>{const el=byId(s);if(el)el.addEventListener('click',fn)};
const clamp=(n,lo,hi)=>Math.min(hi,Math.max(lo,n));
const menu=$('#files'),search=$('#search'),preview=$('#zoom'),searchField=$('input',search);
function fileMenu(show){
  menu.hidden=!show;
  $('#download').setAttribute('aria-expanded',String(show));
}
on('download',()=>fileMenu(menu.hidden));
document.addEventListener('click',e=>{
  if(!e.target.closest('.downloads')||e.target.closest('#files a'))fileMenu(false);
});
const drawer=show=>{
  if(!$('#open-nav'))return;
  document.body.classList.toggle('drawer',show);
  $('#veil').hidden=!show;
  $('#open-nav').setAttribute('aria-expanded',String(show));
};
on('open-nav',()=>drawer(true));
on('veil',()=>drawer(false));
all('aside a').forEach(el=>el.addEventListener('click',()=>drawer(false)));
window.addEventListener('resize',()=>{if(innerWidth>970)drawer(false)});
function runSearch(){
  const q=searchField.value.trim().toLowerCase(),box=$('#hits');
  box.replaceChildren();
  const result=q?window.SEARCH_INDEX.filter(([_,s,t])=>(s+' '+t).toLowerCase().includes(q)):
    window.SEARCH_INDEX.filter(([url,_,s])=>!s&&['abstract','tasks','method','results','analysis','appendix'].includes(url.split('#')[1]));
  if(!result.length){
    const p=document.createElement('p');p.textContent='未找到匹配段落，请换个关键词。';box.append(p);
  }
  const highlight=(content,el)=>{
    const n=content.toLowerCase().indexOf(q);
    if(n<0||!q){el.textContent=content;return;}
    const mark=document.createElement('mark');
    mark.textContent=content.slice(n,n+q.length);
    el.append(content.slice(0,n),mark,content.slice(n+q.length));
  };
  result.forEach(([url,title,body])=>{
    const a=document.createElement('a'),strong=document.createElement('strong'),small=document.createElement('small');
    const group=({'index.html':'中文稿','figures.html':'图表','english.html':'英文稿'})[url.split('#')[0]];
    a.href=url;
    a.addEventListener('click',()=>search.close());
    highlight(group+'　'+title,strong);
    const idx=Math.max(0,body.toLowerCase().indexOf(q)-32);
    const text=(idx?'…':'')+body.slice(idx,idx+112)+(body.length-idx>112?'…':'');
    highlight(text,small);a.append(strong);if(text)a.append(small);box.append(a);
  });
  box.scrollTop=0;
}
function openSearch(){
  fileMenu(false);drawer(false);searchField.value='';runSearch();search.showModal();searchField.focus();
}
on('search-button',openSearch);
searchField.addEventListener('input',runSearch);
searchField.addEventListener('keydown',e=>{
  if(e.isComposing)return;
  if(e.key==='Enter'){e.preventDefault();$('#hits a')?.click()}
  if(e.key==='ArrowDown'){e.preventDefault();$('#hits a')?.focus()}
});
for(const modal of [preview,search])modal.addEventListener('click',e=>{
  if(e.target===modal)modal.close();
});
let piczoom=1;
function setPicZoom(v){
  piczoom=clamp(v,.7,4);
  $('#zoom img').style.width=(100*piczoom)+'%';
  $('#smaller').disabled=piczoom<=.7;
  $('#larger').disabled=piczoom>=4;
}
all('.illustration').forEach(el=>el.addEventListener('click',()=>{
  const source=$('img',el),img=$('#zoom img');
  img.src=source.currentSrc||source.src;
  img.alt=source.alt;
  $('#zoom span').textContent=source.alt;
  setPicZoom(innerWidth<580?(img.src.endsWith('-mobile.png')?1.35:1.8):1);
  preview.showModal();
  $('#zoom section').scrollTo(0,0);
}));
on('dismiss',()=>preview.close());
on('smaller',()=>setPicZoom(piczoom-.25));
on('larger',()=>setPicZoom(piczoom+.25));
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){drawer(false);fileMenu(false)}
  if(!preview.open&&!search.open&&e.key==='/'&&!e.metaKey&&!e.ctrlKey&&!e.altKey&&e.target.tagName!=='INPUT'){
    e.preventDefault();openSearch()
  }
});
let size=0;
function fontStep(next){
  size=clamp(next,-2,5);
  const base=innerWidth<=760?16:17;
  document.documentElement.style.setProperty('--reading',(base+size)+'px');
  if($('#font-less')){
    $('#font-less').disabled=size<=-2;
    $('#font-more').disabled=size>=5;
    $('#font-base').textContent=size?String(base+size):'默认';
  }
  try{localStorage.setItem('fam-size',String(size))}catch{}
}
try{size=Number(localStorage.getItem('fam-size'))||0}catch{}
fontStep(size);
on('font-less',()=>fontStep(size-1));
on('font-more',()=>fontStep(size+1));
on('font-base',()=>fontStep(0));
on('to-top',()=>{window.scrollTo(0,0);history.replaceState(null,'',location.pathname+location.search)});
all('[data-rule]').forEach(btn=>btn.addEventListener('click',()=>{
  const panel=btn.closest('.gallery');
  panel.querySelectorAll('[data-rule]').forEach(el=>el.setAttribute('aria-pressed',String(el===btn)));
  panel.querySelectorAll('[data-mode]').forEach(el=>el.hidden=el.dataset.mode!==btn.dataset.rule);
}));
const isPDF=Boolean($('.pdf')),nav=all(isPDF?'.thumbs a':'.toc a');
const sections=nav.map(el=>byId(el.hash.slice(1)));
let current=-1,busy=false;
function refresh(){
  busy=false;
  const full=Math.max(1,document.documentElement.scrollHeight-innerHeight);
  $('#progress').style.width=(clamp(scrollY/full,0,1)*100)+'%';
  $('#to-top').hidden=scrollY<550;
  const threshold=$('header').offsetHeight+(isPDF?innerHeight*.28:innerWidth>970?58:95);
  let n=0;
  for(let i=0;i<sections.length;i++){
    if(sections[i]&&sections[i].getBoundingClientRect().top<=threshold)n=i;
  }
  if(scrollY+3>=full)n=sections.length-1;
  if(current===n)return;
  current=n;
  nav.forEach((el,k)=>{
    el.classList.toggle('on',k===n);
    if(k===n)el.setAttribute('aria-current','location');
    else el.removeAttribute('aria-current');
  });
  if(isPDF){
    const page=$('#page-num');
    if(document.activeElement!==page)page.value=String(n+1);
    $('#prev').disabled=n===0;
    $('#next').disabled=n===sections.length-1;
    const el=nav[n],panel=$('.thumbs');
    if(el.offsetTop<panel.scrollTop||el.offsetTop+el.offsetHeight>panel.scrollTop+panel.clientHeight)
      panel.scrollTop=el.offsetTop-12;
  }
}
function queue(){if(!busy){busy=true;requestAnimationFrame(refresh)}}
window.addEventListener('scroll',queue,{passive:true});
window.addEventListener('resize',queue);
window.addEventListener('load',refresh);
if(isPDF){
  const desk=$('.desk'),field=$('#page-num'),sheets=$('.sheets');
  let scale=100;
  const thumbs=on=>{
    desk.classList.toggle('collapsed',!on);
    $('#toggle-thumbs').setAttribute('aria-pressed',String(on));
  };
  thumbs(innerWidth>760);
  const jump=n=>{
    n=clamp(n,1,sections.length);
    field.value=String(n);
    const el=sections[n-1];
    const y=el.getBoundingClientRect().top+scrollY-$('header').offsetHeight-$('.pdfbar').offsetHeight-12;
    window.scrollTo(0,y);
    history.replaceState(null,'','#'+el.id);
    queue();
  };
  const zoom=to=>{
    const selected=current+1;
    scale=clamp(to,60,240);
    const width=Math.min(805,sheets.clientWidth-6)*scale/100;
    sections.forEach(el=>el.style.width=width+'px');
    $('#scale').textContent=Math.round(scale)+'%';
    $('#minus').disabled=scale===60;
    $('#plus').disabled=scale===240;
    jump(selected);
  };
  on('prev',()=>jump(current));
  on('next',()=>jump(current+2));
  on('plus',()=>zoom(scale+15));
  on('minus',()=>zoom(scale-15));
  on('scale',()=>zoom(100));
  on('fit',()=>zoom(Math.max(100,(sheets.clientWidth-6)*100/805)));
  on('toggle-thumbs',()=>{thumbs(desk.classList.contains('collapsed'));zoom(100)});
  field.addEventListener('change',()=>{const n=parseInt(field.value,10)||current+1;field.blur();jump(n)});
  field.addEventListener('keydown',e=>{if(e.key==='Enter')field.blur()});
  nav.forEach((el,i)=>el.addEventListener('click',e=>{e.preventDefault();jump(i+1)}));
}
refresh();

all('[data-detail]').forEach(btn=>btn.addEventListener('click',()=>{
  const table=btn.closest('table'),out=btn.closest('.scrolltable').nextElementSibling;
  all('.selected',table).forEach(el=>el.classList.remove('selected'));
  btn.classList.add('selected');
  $('strong',out).textContent=btn.dataset.who;
  $('span',out).textContent=btn.dataset.detail;
}));

// Scores change at evaluated versions. Each series is right-continuous.
const rankButtons=all('.rank-row');
const rankReadout=byId('rank-readout');
const rankPrompt=rankReadout?.textContent;
for(const row of rankButtons)row.addEventListener('click',()=>{
 const selected=row.getAttribute('aria-pressed')!=='true';
 for(const other of rankButtons)other.setAttribute('aria-pressed',String(selected&&other.dataset.model===row.dataset.model));
 if(!rankReadout)return;
 if(!selected){rankReadout.textContent=rankPrompt;return}
 const ranks=panel=>['rank-final','rank-time'].map(id=>
   $(`.rank-row[data-model="${row.dataset.model}"][data-panel="${panel}"]`,byId(id)).dataset.rank
 ).join(' → ');
 rankReadout.textContent=row.children[1].textContent+'　终稿 → AUARC　·　双考 '+ranks('A')+'　·　纯实验 '+ranks('B');
});
if(byId('replay-data')){
 const data=JSON.parse(byId('replay-data').textContent);
 const group=byId('replay-group'),task=byId('replay-task'),model=byId('replay-model');
 const minute=byId('replay-minute'),chart=byId('replay-chart'),table=byId('replay-values');
 const current=()=>data[group.value][task.value];
 const level=(row,t)=>{
   let i=row.steps.length-1;
   while(i>=0 && row.steps[i][0]>t)i--;
   return i<0?0:row.steps[i][1];
 };
 const num=(n,partial)=>'<td'+(n>50?' class="above"':'')+'>'+n.toFixed(2)+(partial?'*':'')+'</td>';
 let box;
 function render(){
   const t=+minute.value,average=task.value==='mean',rows=current().rows;
   const width=Math.max(250,chart.clientWidth),height=width<500?198:241;
   const cap=average?60:100;
   const x=m=>32+(width-47)*m/240,y=s=>height-29-(height-47)*s/cap;
   box={width,x};
   const peaks=rows.filter(row=>level(row,t*60)>50).length;
   byId('replay-time').textContent=t+' 分钟';
   byId('replay-count').textContent=peaks+' / '+rows.length+' 超过 50';
   let svg='<svg role="img" aria-label="'+current().name+'在四小时内的变化" viewBox="0 0 '+width+' '+height+'">';
   for (const s of (average?[0,20,40,50,60]:[0,25,50,75,100])){
     svg+='<path d="M32 '+y(s)+'H'+x(240)+'" '+(s===50?'stroke="#596b86" stroke-dasharray="5 4"':'stroke="#dce5f3"')+'/><text x="24" y="'+(y(s)+4)+'" text-anchor="end">'+s+'</text>';
   }
   for(const m of [0,60,120,180,240])svg+='<path d="M'+x(m)+' 18V'+y(0)+'" stroke="#dce5f3"/><text x="'+x(m)+'" y="'+(height-8)+'" text-anchor="middle">'+m+'</text>';
   svg+='<path stroke="#506381" d="M'+x(t)+' 11V'+y(0)+'"/>';
   for(const row of rows.slice().reverse().sort((a,b)=>Number(a.model===model.value)-Number(b.model===model.value))){
     const focus=row.model===model.value,dim=model.value&&!focus;
     const d=row.steps.map(([s,v])=>'H'+x(s/60)+'V'+y(v)).join('');
     svg+='<g opacity="'+(dim ? .14 : 1)+'"><path d="M32 '+y(0)+d+'H'+x(240)+'" stroke="'+row.color+'" stroke-dasharray="'+(row.dash||'none')+'" fill="none" stroke-linejoin="round" stroke-width="'+(focus?3:1.8)+'"/><circle cx="'+x(t)+'" cy="'+y(level(row,t*60))+'" r="'+(focus?5:3.8)+'" fill="'+row.color+'" stroke="white"/></g>';
   }
   chart.innerHTML=svg+'</svg>';
   const label=group.value==='A'?'C':'E';
   const focus=rows.find(r=>r.model===model.value);
   $('.replay-caption').textContent=focus?focus.model+'　·　第 '+t+' 分钟 '+label+' = '+level(focus,t*60).toFixed(2)+'　·　终稿 '+focus.final.toFixed(2)+(focus.partial?'*':''):'横线标出 50 分。拖动时间轴或点选图中时刻，查看各模型当时的成绩。';
   table.innerHTML='<thead><tr><th scope="col">模型</th><th scope="col">'+t+' 分钟</th><th scope="col" title="按每段得分持续时间计算的四小时平均分">AUARC</th><th scope="col">终稿 '+label+'</th></tr></thead><tbody>'+
    rows.map(r=>'<tr'+(r.model===model.value?' class="focus"':'')+'><th scope="row"><svg class="line-key" aria-hidden="true" viewBox="0 0 32 8"><path d="M0 4H32" stroke="'+r.color+'" stroke-dasharray="'+(r.dash||'none')+'" stroke-width="2.5"/></svg>'+r.model+'</th>'+num(level(r,t*60),r.partial)+num(r.auarc,r.partial)+num(r.final,r.partial)+'</tr>').join('')+'</tbody>';
   $('.replay-help').textContent=average?'AUARC 为各题均分曲线下的面积除以四小时。滑块只改变所选时刻。'+(group.value==='A'?' * Opus 的双考均值按七题计算。':''):'AUARC 按每版得分实际持续的时间加权。首个版本前记零，提前交卷后沿用终稿分，截止时刻之后的更新不计入面积。';
 }
 function setModels(){
   const old=model.value;
   model.replaceChildren(new Option('全部模型',''),...current().rows.map(r=>new Option(r.model,r.model)));
   if(current().rows.some(r=>r.model===old))model.value=old;
   render();
 }
 function setTasks(example){
   task.replaceChildren(...Object.entries(data[group.value]).map(([k,v])=>new Option(v.name,k)));
   if(example)task.value=example;
   setModels();
 }
 function fromLink(){
   const hash=location.hash;
   if(hash==='#trajectory-joint'||hash==='#trajectory-empirical'){
      group.value=hash.endsWith('joint')?'A':'B';
      setTasks(group.value==='A'?'gap':'conic');
      model.selectedIndex=1;
      render();
   }
 }
 group.addEventListener('change',()=>setTasks());
 task.addEventListener('change',setModels);
 model.addEventListener('change',render);
 minute.addEventListener('input',render);
 chart.addEventListener('click',e=>{
    minute.value=clamp(Math.round(240*(e.clientX-chart.getBoundingClientRect().left-32)/(box.width-47)),0,240);
    render();
 });
 window.addEventListener('hashchange',fromLink);
 setTasks();fromLink();
 window.addEventListener("resize",()=>{if(chart.clientWidth!==box.width)render()});
}

all('[data-cost]').forEach(button=>button.addEventListener('click',()=>{
  all('[data-cost]').forEach(tab=>{
    const active=tab===button;
    tab.setAttribute('aria-pressed',String(active));
    byId(tab.getAttribute('aria-controls')).hidden=!active;
  });
}));
