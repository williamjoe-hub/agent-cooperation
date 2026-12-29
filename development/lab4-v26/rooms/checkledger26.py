from pathlib import Path
s=Path('cards26.py').read_text()
s=s.replace('from b26 import *','from b26 import *\nfrom ledger26 import normalize')
s=s.replace("        self.legacy=folder=='prior'","        self.new=folder.startswith('bistro');self.legacy=folder=='prior'")
s=s.replace('                    u=card.use(style,code,400-t)','''                    def what(label):
                        k0=normalize(k,x,i,code,{'cool':0,'bring':1,'soft':2}[label]) if card.new else code
                        return card.use(label,k0,400-t)
                    u=what(style)''')
s=s.replace('                            u=card.use(alt,code,400-t)','                            u=what(alt)')
Path('price26.py').write_text(s)
