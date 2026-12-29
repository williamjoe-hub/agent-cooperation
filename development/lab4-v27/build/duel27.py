from lab27 import *
import bench25
import bench27
prev=bench25.file
def source(m,n):
    if n.startswith('spar'):
        v,e=n[4:].split('-')
        return D27/'partners'/f'peer_{m}_{v}'/f'net{e}.npz'
    return prev(m,n)
bench27.file=bench25.file=source
bench27.STYLES.update(fresh=['spar88-448','spar89-320','spar90-384','spar91-256'],
                      freshmid=['spar88-224','spar89-160','spar90-192','spar91-128'])
if __name__=='__main__':bench27.run(bench27.args())

