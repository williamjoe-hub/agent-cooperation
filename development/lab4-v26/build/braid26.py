from solve26 import *
def cell(m,prefs):
    style,width,beam,side,role,mode,count,mask=prefs
    name=f'plan{style}_{width}_{side}{role}_{mode}_{count}_{mask}'
    root=rail/name
    root.mkdir(exist_ok=True)
    prefix=root/f'm{m}'
    x=prefix.with_suffix('.log')
    if prefix.with_suffix('.json').exists():return
    cmd=['build/rail/wide26.exe',str(prefix.relative_to(R)),220000,style,count,mode,.995,.5,12,beam,width,0,0,0,role,1,side,mask]
    guard(5250)
    with x.open('wb')as g:subprocess.run([str(z)for z in cmd],cwd=R,input=board(m),stdout=g,stderr=subprocess.STDOUT,check=True)
    steps=[int(u.split()[2])for u in x.read_text().splitlines()if 'scaffold'in u]
    save(prefix.with_suffix('.json'),dict(cmd=cmd,code=sha(rail/'wide26.cpp'),scores=steps,source=sha(__file__)))
    print('solved',m,name,steps,flush=True)
def launch(i):
    tests={
      0:[(7,(3,6200,8,0,0,15,2,0)),(7,(3,7200,8,0,1,15,3,0)),(0,(3,4400,6,0,1,15,3,0)),(1,(3,4600,6,0,1,15,2,0))],
      1:[(4,(1,6200,7,0,1,15,3,0)),(4,(4,7600,8,0,0,15,3,0)),(6,(3,6200,7,0,0,15,3,0)),(5,(3,7000,8,0,1,15,2,0))],
      2:[(2,(3,4200,6,2,0,15,3,0)),(2,(3,4400,6,2,1,15,3,0)),(8,(3,5200,6,1,0,15,3,0)),(8,(3,6400,7,2,1,15,3,0)),(3,(3,6200,7,1,0,15,2,0))]}
    for m,q in tests[i]:cell(m,q)
if __name__=='__main__':launch(int(sys.argv[1]))
