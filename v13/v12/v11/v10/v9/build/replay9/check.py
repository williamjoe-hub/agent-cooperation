"""Optional local HTML smoke test with a Chromium headless shell executable."""
import sys,subprocess,tempfile, pathlib, json, re, hashlib
D=pathlib.Path(__file__).resolve().parent
s=(D.parents[1]/'compare.html').read_text(encoding='utf8')
d=json.loads(re.search('const cases=(.*);',s).group(1))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((D/'cases.json').read_text(encoding='utf8'))
assert manifest['template']==sha(D/'template.html')
assert manifest['source']==sha(D/'replay9.py')
assert len(d)==2 and d[0]['delta']>0 and d[1]['delta']<0
for m,v in zip(manifest['pairs'],d,strict=True):
    assert m['seed']==v['scenes'][0]['seed']==v['scenes'][1]['seed']
    assert m['partner']==v['scenes'][0]['partner']==v['scenes'][1]['partner']
    assert m['archives']==[a['archive'] for a in v['scenes']]
    assert v['preview']==manifest['preview']
    assert len(m['draws'])==12 and m['draws'][m['selected']]==[m['seed'],*m['orders']]
    assert v['delta']==m['orders'][1]-m['orders'][0]
    diffs=[b-a for _,a,b in m['draws']]
    assert v['delta']==(max if v['delta']>0 else min)(diffs)
    a,b=v['scenes']
    assert v['diverge']==next(i for i,(x,y) in enumerate(zip(a['frames'],b['frames'])) if x['p'][0]['a']!=y['p'][0]['a'])
    if not v['preview']:
        assert m['archives']==[sha(D.parents[1]/name) for name in ('base/oj.zip','oj.zip')]
    assert m['timeline']==hashlib.sha256(json.dumps(v).encode()).hexdigest()
    assert [s['total'] for s in v['scenes']]==m['orders']
    for x in v['scenes']:
        assert len(x['frames'])==401
        assert sum(z['gain'] for z in x['frames'])==x['total']
        assert all(u['orders']+u['gain']==v['orders'] for u,v in zip(x['frames'],x['frames'][1:]))
        assert x['frames'][-1]['orders']==x['total']
        assert sorted(x['deliveries'])==[i for i,f in enumerate(x['frames']) for _ in range(f['gain'])]
if len(sys.argv)==1:print('timeline checks passed');sys.exit(0)
script="""<script>
try{
for(let i=0;i<2;i++){
 document.querySelector('[data-i="'+i+'"]').click();
 if(t!==0||document.querySelectorAll('[data-t]').length<4)throw 'load';
 document.querySelectorAll('[data-t]').forEach(el=>{el.click();if(t!==+el.dataset.t)throw 'jump';});
 $('prev').click();if(t!==399)throw 'prev';
 $('step').click();if(t!==400)throw 'step';
 seek(0);$('next').click();if(t!==deliveries[0])throw 'next';
 $('play').click();if(timer===null)throw 'play';
 $('play').click();if(timer!==null)throw 'pause';
 if(document.body.scrollWidth>window.innerWidth+1)throw 'horizontal overflow';
 for(let j=0;j<=400;j++){seek(j);if(document.querySelectorAll('.board svg').length!==2||scenes.some((s,r)=>+$('count'+r).textContent!==s.frames[j].orders))throw 'frame';}
}
load(window.innerWidth<500?1:0);seek(active.pass?active.pass.drop+1:active.span.end);document.title='tests-passed';
}catch(err){document.title='FAIL '+err;}
</script>"""
with tempfile.TemporaryDirectory(dir=D) as tmp:
    p=pathlib.Path(tmp)/'smoke.html';p.write_text(s.replace('</body>',script+'</body>'),encoding='utf8')
    for width,height in ((1280,820),(375,920)):
        args=[sys.argv[1],'--disable-gpu','--no-first-run','--disable-background-networking','--window-size=%d,%d'%(width,height),'--dump-dom','--screenshot='+str(D/f'check{width}.png'),p.as_uri()]
        out=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=40,check=True)
        print(width,re.search(b'<title>(.*?)</title>',out.stdout).group(1))
        assert b'<title>tests-passed</title>' in out.stdout
