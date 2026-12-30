"""Single-board development evaluator. Defer loading models until sufficient commit is free."""
from vbench30 import *
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('pool');p.add_argument('groups',nargs='+')
    p.add_argument('--maps',nargs='+',type=int,required=True)
    p.add_argument('--n',type=int,default=4)
    p.add_argument('--guard',type=int,default=2660);p.add_argument('--reserve',type=int,default=1420)
    p.add_argument('--mod',type=int,default=1);p.add_argument('--offset',type=int,default=0)
    p.add_argument('--seed',type=int,default=27518177);p.add_argument('--path')
    p.add_argument('--light',action='store_true');p.add_argument('--family',type=int,nargs='+')
    arg=p.parse_args()
    guard(arg.guard)
    # Keep the already loaded arena able to finish, only defer a new seat on pressure.
    s.budget=lambda requested:guard(arg.reserve)if available()<arg.reserve else None
    run(arg)

