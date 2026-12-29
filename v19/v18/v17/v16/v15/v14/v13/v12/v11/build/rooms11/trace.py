from run import *
name=sys.argv[1];idx=int(sys.argv[2]) if len(sys.argv)>2 else 0;mode=int(sys.argv[3]) if len(sys.argv)>3 else 0
family='multiroom';spec=generate(family,idx) if idx else lab10.public()[9]
agent=Agent(R/'base');peer=lab10.peer(name);s=141530101+idx*10
obs=initial(spec,s);k=kitchen(obs);z=encode(k,obs)
agent.reset([s+101],0);peer.reset([s+102],1)
if mode:Responder.policy=lambda a,z,r:room_test.handle(a,z,r,mode,prior)
print(spec['grid'],k.pots,[k.link[k.onions[0],p] for p in k.pots])
print('transfer',[(c,k.link[k.onions[0],c],min(k.link[c,p] for p in k.pots)) for c in k.counters if k.link[k.onions[0],c]+min(k.link[c,p] for p in k.pots)<min(k.link[k.onions[0],p] for p in k.pots)])
def cell(p):return str(p%k.w)+str(p//k.w)
for t in range(400):
    a=agent.act_batch([obs])[0];b=peer.act_batch([obs])[0]
    y,r=step(k,z,a,b)
    if t%12==0 or z[2:4]!=y[2:4]:
        ar=agent.sessions[0].response; g=ar.generic
        print(f"{t:3}",cell(z[0]//4),str(z[2])+('>'+str(y[2]) if z[2]!=y[2] else '  '),cell(z[1]//4),str(z[3])+('>'+str(y[3]) if z[3]!=y[3] else '  '),''.join(str(p) for p in y[4]),a,b,' '+','.join(cell(c)+'/'+str(h) for c,h in y[5]),round(min(ar.scores)/max(1,ar.acc),2),round(g.error,2))
    z=y;obs=decode(k,z,t+1)
