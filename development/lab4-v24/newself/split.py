"""Mechanical split of the four existing graph routines, offline only."""
from pathlib import Path
import sys
def patch(base,dest):
    dest.mkdir(exist_ok=True)
    for i,name in enumerate(('joint11','work_self','replan14','branch15')):
        source=(base/(name+'.py')).read_text(encoding='utf-8')
        sig='def graph(k,mode,cap):\n'
        assert source.count(sig)==1
        start=source.index(sig)+len(sig)
        end=source.index('    missing={}',start)
        body='    from phase24 import finish\n    ids,ptr,waitlist=finish(k,'+str(i)+',mode,cap)\n    targets=[];links=[]\n'
        (dest/(name+'.py')).write_text(source[:start]+body+source[end:],encoding='utf-8',newline='\n')
if __name__=='__main__':
    patch(Path(sys.argv[1]),Path(sys.argv[2]))

