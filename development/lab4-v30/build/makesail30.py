from setup30 import *
def patch(files,v):
    t=files['slope25.py'].decode('utf8').replace('\r\n','\n')
    old='            return result\n        due=start(self.k)'
    assert t.count(old)==1
    t=t.replace(old,'''            from sail30 import prepare
            return prepare(self,obs,result,workshop,'''+str(v)+''')
        due=start(self.k)''')
    files['slope25.py']=t.encode('utf8')
    files['sail30.py']=(P/'sail30.py').read_bytes()
if __name__=='__main__':
    for v in [1,2]:
        folder=P/('leansail'+str(v));folder.mkdir(exist_ok=True)
        files={f.name:f.read_bytes()for f in (P/'lean1').glob('*.py')}
        files['slope25.py']=(src30('islet')/'slope25.py').read_bytes()
        patch(files,v)
        for n,s in files.items():
            compile(s,n,'exec')
            (folder/n).write_bytes(s)

