from setup26 import *
import shutil
out=WORK/'temper'
out.mkdir(exist_ok=True)
for f in (WORK/'release26').glob('*'):
    if f.is_file():shutil.copyfile(f,out/f.name)
shutil.copyfile(WORK/'solve26.py',out/'solve26.py')
s=(WORK/'release26'/'cadence24.py').read_text()
a=s.index('def solve(states,')
b=s.index('class Layout:',a)
s=s[:a]+'''def solve(states, edges, ptr, cap=31):
    from solve26 import solve_layout
    return solve_layout(states, edges, ptr, progress, cap)


'''+s[b:]
s=s.replace('self.eta, self.policy = solve(self.states, self.edges, self.ptr)\n              self.ptr = None','self.eta, self.ptr = solve(self.states, self.edges, self.ptr)')
s=s.replace('self.eta, self.policy = solve(self.states, self.edges, self.ptr)\n            self.ptr = None','self.eta, self.ptr = solve(self.states, self.edges, self.ptr)')
a=s.index('            p = self.policy[count')
b=s.index('            seq.append',a)
s=s[:a]+'''            # Distinct equal-cost routes retain the original first-edge tie break.
            due = int(eta[count, i, r])
            for p in range(self.ptr[i], self.ptr[i + 1]):
                _, j, x, d, f = self.edges[p].tolist()
                if d > h or (not d and r):
                    continue
                if d + int(eta[count - x, j, r ^ f]) == due:
                    break
            else:
                return best, ()
'''+s[b:]
assert 'self.policy'not in s
(out/'cadence24.py').write_text(s)
s=(BASE/'packed25.py').read_text()
a=s.index('        n=len(self.states)',s.index('    def prepare('))
b=s.index('    def find(',a)
s=s[:a]+'''        from solve26 import prepare_order
        prepare_order(self)

    def solve(self, layers):
        if self.failed or self.ready:
            return
        if self.table is None:
            self.prepare()
        if self.failed:
            return
        from solve26 import fill
        for _ in range(layers):
            self.solved += 1
            if fill(self.table, self.solved, self.levels, 9999) or self.solved == 31:
                self.ready = True
                self.levels = None
                break

'''+s[b:]
(out/'packed25.py').write_text(s)
print(out)

