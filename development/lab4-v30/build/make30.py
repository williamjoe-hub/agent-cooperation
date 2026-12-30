"""Use the V29 checked extraction path and extend only the inference files listed in these recipes."""
from setup30 import *
import package29 as old
from recipes30 import POLICY
from lean30 import optimize
import zipfile
old.WORK=HOME
import extend30
class NewBundle(old.Bundle):
    def net(self,tag,step,name):
        if not extend30.net30(self,tag,step,name):super().net(tag,step,name)

    def apply(self):
        super().apply()
        cfg=self.options
        if cfg.get('lean') is not None:optimize(self.files,cfg['lean'])
        if cfg.get('quay'):
            self.put('quay30.py',P/'quay30.py')
            self.replace('dockplus26.py','from shelf29 import Quay as Bay','from quay30 import Reach as Bay')
        extend30.apply(self)
        if cfg.get('anchors30'):
            label,check=cfg['anchors30']
            art=P/'opens30'/(label+'.npz')
            assert 'anchors29.npz' in self.files and sha(art)==check
            self.put('anchors29.npz',art)
        for src in cfg.get('extra',()):
            self.put(src,P/src)
        for name,x,y in cfg.get('changes',()):self.replace(name,x,y)
    def package(self):
        self.apply()
        self.validate()
        self.store()
        root=HOME/'variants'/self.tag
        meta=read(root/'package.json')
        files=[Path(__file__),P/'recipes30.py',P/'lean30.py',P/'setup30.py']
        files+=[P/'extend30.py',P/'makesail30.py']
        if self.options.get('quay'):files.append(P/'quay30.py')
        if not (root/'build30.json').exists():
            save(root/'build30.json',dict(archive=meta['archive'],sources=memo(files),base=GALE,ref=ISLET))
        assert read(root/'build30.json')['archive']==meta['archive']
if __name__=='__main__':
    for tag in sys.argv[1:]:
        budget(3490)
        print('building',tag,flush=True)
        assert folder(tag)==HOME/'variants'/tag or tag=='reef30'
        bundle=NewBundle(folder(tag).name,POLICY[tag])
        bundle.package()
        del bundle
