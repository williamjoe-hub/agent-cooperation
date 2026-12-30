from pathlib import Path
import os,sys,runpy
HERE=Path(__file__).resolve().parent
B=HERE.parents[1]/'build'
sys.path[:0]=[str(B),str(HERE)]
import setup30
setup30.budget(2850)
os.environ['TEMP']=os.environ['TMP']=str(HERE)
import tempfile
tempfile.tempdir=str(HERE)
if __name__=='__main__':
    if sys.argv[1]=='compare':
        sys.argv=[str(B/'pair30.py'),'chalk','*wharfTest*','islet']
    else:
        assert len(sys.argv)>=3
        assert sys.argv[1] in ('first','serve','twin','relief')
        if sys.argv[1]!='relief':sys.path.insert(0,str(HERE/sys.argv[1]))
        assert all(x in ('mid','hand','ppo','bc','rule') for x in sys.argv[2:])
        sys.argv=[str(B/'vbench30.py'),'islet+wharfTest+'+sys.argv[1],'chalk',*sys.argv[2:],'--maps','2','--guard','2850','--light']
    runpy.run_path(sys.argv[0],run_name='__main__')

