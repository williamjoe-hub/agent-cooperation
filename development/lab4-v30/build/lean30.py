"""Schedule the geometry-only searches once per static layout. No batch-specific adaptive timing."""
from setup30 import *
def optimize(files,variant):
    # The two orientations become two contiguous spans. This keeps every edge and its tie break.
    n='packed25.py'
    def change(n,first,after,text):
        src=files[n].decode('utf8')
        i=src.index(first);j=src.index(after,i)
        files[n]=(src[:i]+text+src[j:]).encode('utf8')
    change(n,'            indices=np.column_stack','    def solve(','''            # Process the two possible role orders as separate, contiguous reductions.
            indices = np.concatenate((dst+pos,dst+1-pos)) + 2*n
            weight = np.concatenate((cost,cost+(cost==0).astype(np.int16)*900))
            points = np.concatenate((low,low+len(cost)))
            self.levels.append((rows,indices,weight,points))

''')
    change(n,'                values=np.minimum.reduceat','            if self.solved==31','''                values=np.minimum.reduceat(both[idx]+weight,low)
                np.minimum(values,9999,out=values)
                cur[rows]=values.reshape(2,-1).T
''')
    if variant==0:return
    # Staged arrival-graph preparation. Stage 0 keeps the existing first three moves.
    cfg={1:(7,(3,5)),2:(8,(3,)),3:(9,(3,5,7,9)),4:(10,(3,5,7,9,11)),5:(8,(3,5,13,15,17)),6:(9,(3,5,17,19,23,24)),7:(10,(3,5,7,9,11,13,15,17,19,21,23,24))}
    until,forecasts=cfg[variant]
    amounts={7:(3400,16000,34000,53000,72000,-1),
             8:(3000,14500,31000,46000,62500,78200,-1),
             9:(2800,12000,24000,39000,52000,65000,79000,-1),
             10:(2800,10800,22000,34000,47000,60000,73000,84000,-1)}
    load=amounts[until]
    # Keep the advanced table at its proven 12th turn. Existing cap 90k and graph edges are unchanged.
    def timeline():
        if forecasts==(3,):return [3]*11
        steps=list(forecasts)+[forecasts[-1]]*11
        if len(forecasts)==12:return [3,5,7,9,11,13,15,17,19,21,24]
        return steps[:11]
    n='cadence24.py'
    change(n,'# Consume suffix updates','class Team(Prior):',
           '# Search budgets depend only on the number of moves played and the board.\\n'.replace('\\n','\n')+f'SCOUT={tuple(timeline())!r}\nTIMES={forecasts!r}\nEFFORT={load!r}\nACCEPT={until+1}\n\n\ndef warm(plan, upto):\n    if upto == -1:plan.connect()\n    else:plan.advance(upto)\n\n\n')
    extra=''
    if 15 in forecasts:extra='''            if t in (3,4,5,6):
                from work13 import area
                if area(self.k) in (1,3):
                    from replan14 import exit_search
                    exit_search(self.k,4,14400).advance(t-2)
'''
    change(n,'        if t in FORECAST:', '        if t < len(self.actions):\n            return list(self.actions[t])', '''        if t<=12:
            u,state=self.future
            while u<=SCOUT[t-2] and u<len(self.actions):
                if u in TIMES:
                    super().pair(decode(self.k,state,u))
                if u>=len(self.actions):break
                state=step(self.k,state,*self.actions[u])[0]
                u+=1
            self.future = u,state
'''+extra+'''            if t<ACCEPT:
                warm(layout(self.k),EFFORT[t-2])
            elif t==ACCEPT:
                plan=layout(self.k)
                plan.finish()
                new=improve(plan,encode(self.k,obs),self.actions[t:],400-t,self.option)
                self.actions=self.actions[:t]+new
''')
    # An optional trim applies to the expensive simulations of turns 7,9,11.
    if variant==7:
        change(n,'                if u in TIMES:', '                    super().pair(decode', '                if u in TIMES and u not in (7,9,11):\n')
def write_test(variant):
    out=P/f'lean{variant}'
    out.mkdir(exist_ok=True)
    files={f.name:f.read_bytes()for f in src30('islet').glob('*.py')}
    optimize(files,variant)
    for name in ('packed25.py','cadence24.py'):
        compile(files[name],name,'exec')
        (out/name).write_bytes(files[name])
    return out
if __name__=='__main__':
    for variant in range(8):print(write_test(variant))
