"""Resolve declared checkpoints and check their saved digests prior to construction."""
from setup30 import *
from recipes30 import POLICY
import shutil
for name in sys.argv[1:]:
    for key in POLICY[name]['extra']:
        if key.startswith(('helm30_','wheel30_'))and key.endswith('.npz'):
            tag=key.split('_',1)[1][:-4]
            root=tag.rstrip('0123456789');step=tag[len(root):]
            src=HOME/'nets'/root/f'net{step}.npz'
            assert sha(src)==read(src.parent/'current.json')['checkpoints'][step]
            dest=P/key
            if not dest.exists():shutil.copyfile(src,dest)
            assert sha(dest)==sha(src)
            print(key,sha(dest))
        assert (P/key).is_file(),key

