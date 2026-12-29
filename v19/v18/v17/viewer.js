/* REPLAYS streams store two poses, two hands, pot timers, counter items,
   deliveries to date, and the two actions about to be taken. */
'use strict';
const $ = id => document.getElementById(id);
const names = ['长环厨房 · 接手出餐', '瓶颈厨房 · 进步', '开放厨房 · 进步', '多房间厨房 · 进步', '非对称厨房 · 持平', '短环厨房 · 双锅堵塞', '瓶颈厨房 · 退步'];
const hand = {1:'空手', 3:'洋葱', 5:'餐盘', 9:'浓汤'};
const moves = ['向上','向下','向右','向左','等待','交互'];
const versions = Array.from(document.querySelectorAll('article'));
let sample, step, timer, deliveries;
function paint(frame) {
  const w=sample.board[0].length, h=sample.board.length;
  const icon={O:'🧅', B:'🍽️', X:'🏁', P:'🍲',3:'🧅',5:'🍽️',9:'🥣'};
  const stored=new Map(frame[5]);
  const text=(x,y,str,size=22,color='#fff')=> `<text x="${x}" y="${y}" fill="${color}" font-size="${size}" text-anchor="middle" font-weight="bold">${str}</text>`;
  let svg=`<svg viewBox="-2 -2 ${w*56+4} ${h*56+8}" role="img" aria-label="厨房俯视图"><rect width="${w*56}" height="${h*56+4}" rx="9" fill="#29404d"/>`;
  for (let cell=0;cell<w*h;cell++){
    const col=cell%w, row=Math.floor(cell/w), tile=sample.board[row][col];
    const ground=tile===' ', item=stored.get(cell)||tile;
    const bg=ground?((col+row)%2?'#f6e5c5':'#fff0d5'):({X:'#087968',O:'#936436',B:'#466ca6',P:'#314250'}[tile]||'#58717e');
    svg+=`<g transform="translate(${col*56},${row*56})"><rect x="${ground?0:1}" y="${ground?0:1}" width="${ground?56:54}" height="${ground?56:53}" rx="${ground?0:6}" fill="${bg}"/>`;
    if(!ground)svg+='<path d="M7 4h42" stroke="#ffffff44" stroke-width="2"/>';
    if(tile==='P'){
      const value=frame[4][sample.pots.indexOf(cell)];
      svg+=text(28,30,icon.P,25)+text(28,48,value>20?(23-value)+'/3':value?value+' 步':'已熟',13,value===0?'#99ffba':'white');
    }else if(icon[item])svg+=text(28,38,icon[item],29);
    svg+='</g>';
  }
  for (const i of [0,1]){
    const pos=frame[i], cell=pos>>2, held=frame[i+2], mine=i===sample.role;
    const color=mine?'#087e75':'#d36a22';
    svg+=`<g transform="translate(${cell%w*56+28},${Math.floor(cell/w)*56+28})">
      <circle cy="3" r="19" fill="#3c2c2030"/><circle r="19" fill="${color}" stroke="white" stroke-width="2"/>
      <path transform="rotate(${[0,180,90,270][pos%4]})" fill="${color}" stroke="white" d="M-7 -20L0 -28L7 -20Z"/>
      <rect x="-13" y="-8" width="26" height="16" rx="7" fill="#122f39"/>
      <path d="M-5 -2v4M5 -2v4" stroke-width="3.5" stroke="white" stroke-linecap="round"/>`;
    if(held!==1) svg+='<circle cx="14" cy="14" r="12" fill="white" stroke="#decfb9"/>'+text(14,20,icon[held],17);
    svg+='</g>';
  }
  return svg+'</svg>';
}
function show(value){
  step=Math.min(400,Math.max(0,Number(value)));
  $('range').value=step;
  $('time').textContent=step+' / 400 步';
  $('prev').disabled=step===0;
  $('next').disabled=step===400;
  $('order').disabled=!deliveries.some(x=>x>step);
  versions.forEach((card,j)=>{
    const stream=sample.streams[j], f=stream[step];
    card.querySelector('.map').innerHTML=paint(f);
    card.querySelector('.count').innerHTML=f[6]+' <small>/ 终局 '+stream[400][6]+' 单</small>';
    card.querySelector('.state').innerHTML=[sample.role,1-sample.role].map((role,k)=>
      `<span><i class="dot ${k?'peer':''}"></i>${k?'队友':'我方'} · ${hand[f[role+2]]} · ${moves[f[role+7]]||'结束'}</span>`).join('');
  });
  const [a,b]=sample.streams.map(s=>s[step][6]);
  $('caption').textContent=(sample.split===null?'两版我方动作全程一致。':'第 '+sample.split+' 步首次选择不同动作。')+
    (a===b?'目前交付数相同。':(a>b?'V16':'V17')+' 领先 '+Math.abs(b-a)+' 单。')+'  🏁 为交付点，锅下显示投料数或剩余步数。';
  if(step===400)pause();
}
function pause(){
  clearInterval(timer); timer=null;
  $('play').textContent=step===400?'↻ 重播':'▶ 播放';
}
function seek(t){show(t);pause()}
function toggle(){
  if(timer){pause();return}
  if(step===400)show(0);
  $('play').textContent='Ⅱ 暂停';
  timer=setInterval(()=>show(step+1),1000/Number($('speed').value));
}
function select(){
  sample=REPLAYS[$('pair').selectedIndex];
  $('info').textContent='搭档 '+sample.peer+'　·　第 '+sample.episode+' 局　·　我方角色 '+sample.role+'　·　同起点对照';
  deliveries=sample.streams[0].map((_,i)=>i).filter(i=>i>0&&sample.streams.some(s=>s[i][6]>s[i-1][6]));
  $('split').disabled=sample.split===null;
  seek(sample.split===null?0:sample.split+3);
}
REPLAYS.forEach((r,j)=>$('pair').add(new Option((r.name||names[j])+'　'+r.streams.map(s=>s[400][6]).join(' → ')+' 单',j)));
$('pair').onchange=select;
$('play').onclick=toggle;
$('speed').onchange=()=>{if(timer){pause();toggle()}};
$('range').oninput=e=>seek(e.target.value);
$('start').onclick=()=>seek(0);
$('prev').onclick=()=>seek(step-1);
$('next').onclick=()=>seek(step+1);
$('split').onclick=()=>seek(sample.split);
$('order').onclick=()=>seek(deliveries.find(v=>v>step)??400);
document.addEventListener('keydown',e=>{
  if(e.target.matches('input,select,button,a')||e.altKey||e.metaKey||e.ctrlKey)return;
  if(e.code==='Space')toggle();
  else if(e.key==='ArrowRight')seek(step+1);
  else if(e.key==='ArrowLeft')seek(step-1);
  else return;
  e.preventDefault();
});
select();

