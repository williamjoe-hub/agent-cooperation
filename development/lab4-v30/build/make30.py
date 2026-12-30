"""Use the V29 checked extraction path and extend only the inference files listed in these recipes."""
from setup30 import *
import package29 as old
from recipes30 import POLICY
from lean30 import optimize
import zipfile
old.WORK=HOME
class NewBundle(old.Bundle):
    def apply(self):
        super().apply()
        cfg=self.options
        if cfg.get('lean') is not None:optimize(self.files,cfg['lean'])
        if cfg.get('quay'):
            self.put('quay30.py',P/'quay30.py')
            self.replace('dockplus26.py','from shelf29 import Quay as Bay','from quay30 import Reach as Bay')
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
        if self.options.get('quay'):files.append(P/'quay30.py')
        if not (root/'build30.json').exists():
            save(root/'build30.json',dict(archive=meta['archive'],sources=memo(files),base=GALE,ref=ISLET))
        assert read(root/'build30.json')['archive']==meta['archive']
if __name__=='__main__':
    for tag in sys.argv[1:]:
        budget(3490)
        print('building',tag,flush=True)
        bundle=NewBundle(tag,POLICY[tag])
        bundle.package()
        del bundle
