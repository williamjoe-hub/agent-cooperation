"""Construct a portable replacement for the existing ring9 policy module."""
from pathlib import Path

D = Path(__file__).resolve().parent
base = (D.parents[1] / 'base/ring9.py').read_text(encoding='utf8')

def build(mode, public_only=False):
    code = base.replace('Short-ring joint allocation','Joint allocation on a simple ring')
    code = code.replace('def _allocate(k, i, state, profile, option, horizon):',
                        'def _allocate(k, i, state, profile, option, horizon, closing=False):')
    code = code.replace('                if eta >= horizon:', '''                if closing:
                    # Only reward dishes that actually reach the service counter
                    # before closing. Prefer early service with fewer conflicts.
                    if n and eta <= horizon:
                        final = delivered * 80 - eta - {factor} * cost
                        if final > best:
                            best, answer = final, first or moves
                    if eta >= horizon:
                        continue
                if eta >= horizon:'''.format(factor={21:'1.0',23:'0.2'}[mode]))
    if not public_only:
        code = code.replace('    if a.unseen:\n        return None\n','')
    code = code.replace('    if not k.ring or not 12 <= len(k.floor) <= 16 or k.bridge:',
                        '''    if not k.ring or k.bridge:
        return None
    if not (8 <= len(k.floor) <= 36 if a.unseen else 12 <= len(k.floor) <= 16):''')
    code = code.replace('        moves = _allocate(k, i, z, style, g.option, min(max(remaining, 24), 55))',
                        '''        moves = ()
        if remaining <= 55:
            moves = _allocate(k, i, z, style, g.option, remaining, closing=True)
        if not moves:
            moves = _allocate(k, i, z, style, g.option, min(max(remaining, 24), 55))''')
    compile(code, 'ring9.py', 'exec')
    return code

if __name__=='__main__':
    import sys
    mode = int(sys.argv[1]) if len(sys.argv)>1 else 23
    name = 'public11.py' if '--public-only' in sys.argv else 'selected11.py'
    (D/name).write_text(build(mode,name=='public11.py'),encoding='utf8')
