"""Only separate development trajectories, keeping all four suites untouched."""
from bench30 import *
raw=pub.read
_memo={}
def plain(tag):
    if tag not in _memo:_memo[tag]=load_model(tag)
    return _memo[tag]
s.init=plain
# Guard the first load. Sessions are reset independently on every team and role.
def once(limit):
    if not _memo:budget(limit)
    elif available()<1540:guard(1690)
s.budget=once
def dev(f):
    x=raw(f)
    if x.get('name','').startswith(('live64','live65','live66','live67','live70')):
        x['group']='excluded'
    return x
pub.read=dev
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('tag');q.add_argument('m',type=int);q.add_argument('groups',nargs='*')
    q.add_argument('--pool',default='chalk');q.add_argument('--mod',default=1,type=int);q.add_argument('--offset',default=0,type=int)
    q.add_argument('--guard',type=int,default=2440);q.add_argument('--light',action='store_true')
    a=q.parse_args()
    assert a.groups and 'excluded'not in a.groups
    for pool in a.pool.split(','):pub.test(a.tag,pool,a.m,a.groups,a.offset,a.mod,a.guard,a.light)

