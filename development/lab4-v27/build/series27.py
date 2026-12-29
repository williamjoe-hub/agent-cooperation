"""Development presets. Store one copy of immutable weights shared between local experiments."""
from weave27 import *
from lab27 import folder as tree
FORE={1:('plaid',2400,0),4:('wall',2700,1),6:('oriel',1800,1),7:('carrot',1200,0),9:('scout',2700,1)}
IRIS={**DEV['mint'],'policies':{**BASELINE,**FORE},'lens':list(FORE),'gates':{1:4,4:7,6:4,7:3,9:7},'lunch':{**COOK,5:('choir',18)},'coral':{3:('port',4800,1,1)}}
DEV['iris']=IRIS
def preview(tag,cfg,reference='mint'):
    assert tag not in ('src','base','mint') and tag!=reference
    files,edits=weave(cfg)
    verify(files,edits)
    ref=tree(reference)
    dst=tree(tag);dst.mkdir(exist_ok=True,parents=True)
    for name,b in files.items():
        p=dst/name;peer=ref/name
        if not p.exists():
            if name.endswith('.npz') and peer.is_file() and peer.read_bytes()==b:
                try:os.link(peer,p)
                except OSError:p.write_bytes(b)
            else:p.write_bytes(b)
        assert p.read_bytes()==b,name
    assert set(files)=={e.name for e in dst.iterdir() if e.is_file()}
    save(dst.parent/'design.json',dict(tag=tag,files={n:digest(b)for n,b in files.items()},sources=edits,config=cfg))
    print(tag,len(files),sum(map(len,files.values())))
def process(tag,cfg,stage=False,ref='mint'):
    preview(tag,cfg,ref)
    if stage:
        packet=build(tag,cfg)
        assert packet['files']==read(tree(tag).parent/'design.json')['files']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag')
    p.add_argument('--seal',action='store_true')
    args=p.parse_args()
    process(args.tag,DEV[args.tag],args.seal)

