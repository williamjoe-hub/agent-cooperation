"""Build the optional fast learner. Use distinct files to keep experimental provenance intact."""
from pathlib import Path
import textwrap
root=Path(__file__).resolve().parent
def source(name):return (root/name).read_text()
def emit(file,t):
    compile(t,file,'exec')
    (root/file).write_text(t,encoding='utf8')
def generate(which):
    old=source(which+'gpu30.py')
    # Eliminate the only source of uncontrolled ordering in the simulated partner.
    src=source('transitroll30.cu')
    anchor='    for(int r=0;r<num;r++){'
    assert src.count(anchor)==1
    src=src.replace(anchor,"""    if(j==0){
        for(int h=1;h<num;h++){
            int key=cells[h],v=codes[h],p=h;
            while(p&&key<cells[p-1]){cells[p]=cells[p-1];codes[p]=codes[p-1];p--;}
            cells[p]=key;codes[p]=v;
        }
    }
    __syncthreads();
"""+anchor)
    (root/'orderedroll30.cu').write_text(src,encoding='utf8')
    old=old.replace('transitroll30.cu','orderedroll30.cu')

    old='from swiftgraph30 import Recorder\n'+old
    old=old.replace('        self.updates=0','        self.updates=0\n        self.recorder=Recorder(self)')
    old=old.replace('    def close(self):','    def close(self):\n        self.recorder.close()')
    begin=old.index('        self.pier_start(n,self.lanes,')
    end=old.index('        results=self.rec.get',begin)
    old=old[:begin]+'        def roll():\n'+textwrap.indent(old[begin:end],'    ')+'''        if not (greedy or debug or span or teacher is not None):
            # copies has no effect on these kernels when the whole game runs without forks.
            self.recorder.run((float(eta),float(shape)),roll)
        else:roll()
'''+old[end:]
    emit('fast'+which+'gpu30.py',old)
    for fn in ('train','pub'):
        src=source(which+fn+'30.py')
        for name in ('gpu','train','pub'):
            src=src.replace(which+name+'30','fast'+which+name+'30')
        src=src.replace("'maketransit30.py'","'maketransit30.py','swiftgraph30.py','fasttransit30.py','orderedroll30.cu','cuda30.py'")
        emit('fast'+which+fn+'30.py',src)
if __name__=='__main__':generate('transit')
