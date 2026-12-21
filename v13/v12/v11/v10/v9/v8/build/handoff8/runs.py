from trial import trial
def launch(name):
    if name=='r1':trial('r1.json',[2],8,modes=['r_gap','r_stop','r_freeze','r_apply','r_final','r_gate'])
    if name=='dev':trial('dev.json',[2,8,87100,87101,87102,87103],8,modes=['fast','solo','busy','near','late'])

def sweep(name):
    from tune import start
    if name=='s2':
        start('s2.json',[2,8,87100,87101,87102,87103],6,[(6,0,1.6,1.5,3),(6,0,1.6,1.5,4),(5,0,1.6,1.5,3),(6,-1,1.6,1.5,2),(5,4,1.6,1.5,2),(5,4,.7,.7,2),(5,0,.7,1.01,3),(6,4,.9,1.01,2),(5,0,1.6,1.0,2),(5,0,1.6,1.0,4),(6,0,1.6,1.0,4),(5,4,1.6,.95,3)])

    if name=='c1':
        start('c1.json',[2,8,87100,87101,87102,87103],6,[(t,r,s,.2) for t in (-12,-5,-2,1) for r,s in ((-1,1),(1,1),(1,7))],side='cook')
    if name=='s3':
        start('s3.json',[2],6,[(l,m,h,0,b,6,p) for l in (0,1) for m in (0,1,2) for h in (0,1) for b in (0,1,2) for p in (0,1)])
    if name=='s4':
        start('s4.json',[8],6,[(start,lag,1.6,cost,guard) for start in (4,5,6) for lag in (0,8) for cost in (.98,1.0,1.02,1.7,2.8) for guard in (2,3,4)],seed=872911)
    if name=='h1':
        start('h1.json',[2],20,[0,1,2,3,4,5,6],seed=882031)
    if name=='h2':
        start('h2.json',[8],14,[0,1,2,4],seed=882031)
    if name=='h3':
        start('h3.json',[8],14,[0,7,8,9,10],seed=882031)
    if name=='h4':
        start('h4.json',[8],14,[0,11,12,13,14],seed=882031)
    if name=='test':
        start('test.json',[2,8],32,[0,88],seed=8734481,partners=('rush','team','neural','hold'))
    if name=='rule':
        start('rule.json',[2,8],16,[0,88],seed=8739981,partners=('balanced','patient','delivery'))
