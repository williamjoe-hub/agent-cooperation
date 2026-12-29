"""Batch paired checks of available additional room controls."""
from trial_final26 import *
from rooms26 import INDEX
from landing26 import assemble
def main():
    jobs=[j for j in INDEX if all(samplefile(j,partner(j,k),1,CONTROL).exists()for k in ('hold2','pro'))]
    if jobs:
        print('ready rooms',len(jobs),flush=True)
        work(','.join(map(str,jobs)),'hold2,pro',1)
    assemble('partial'not in sys.argv)
if __name__=='__main__':main()

