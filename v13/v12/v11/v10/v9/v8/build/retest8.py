"""Freeze a second test, leaving the first rounds and original V8 files intact."""
from lab8 import D, R
def render():
    folder=D/'repeat'
    folder.mkdir(exist_ok=True)
    a=(D/'lab8.py').read_text(encoding='utf-8-sig')
    a=a.replace("R=D.parent","R=D.parents[1]").replace("697119,697120","757370,757371").replace("713593+n*859","1528466+n*2831").replace("683551,683552","748433,748434")
    a=a.replace("early","quick").replace("flex","shared").replace("plain","direct")
    a=a.replace("[72,44],[88,52]","[84,56],[76,48]").replace("[15,15,16]","[13,18,19]").replace(".052,.032,.028",".037,.061,.039").replace(".97,.83,.87","1.08,.91,.95").replace("[0,1,3,4,2,3,5,2,2,4]","[3,4,2,1,5,0,5,3,0,4]").replace("e%3!=0","e%6!=0").replace("e<2 if n==0 else (e<8","e<1 if n==0 else (e<9").replace("rng.random()<.13","rng.random()<.098")
    a=a.replace("archive=src/'oj.zip' if src.name=='base' else R/'oj.zip'","archive=src/'oj.zip' if src.name=='base' else src.parent/'oj.zip'")
    (folder/'lab8.py').write_text(a,encoding='utf8')
    b=(D/'run8.py').read_text(encoding='utf-8-sig')
    b=b.replace("['early','flex','plain']","['quick','shared','direct']").replace("['early','flex']","['shared','direct']").replace('31241','41271')
    b=b.replace("src=R/which","src=R/which if which=='base' else R/'refined/src'").replace("else R/'oj.zip'","else R/'refined/oj.zip'").replace("R/'logs'/f'{which}-{suite}.json'","R/'logs'/f'{which}-repeat.json'")
    b=b.replace("choices=['prior','blind','rules']","choices=['blind']")
    (folder/'run8.py').write_text(b,encoding='utf8')
if __name__=='__main__':render()
