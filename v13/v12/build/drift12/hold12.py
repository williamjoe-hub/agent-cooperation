import probe as p, fixed, adjust, sys
D=p.D/'holdout'
D.mkdir(exist_ok=True)
fixed.D=adjust.D=D
BOARDS=[1,3,4,5,6,7,9]
def train(m):
    fixed.train(m,9180531)
    adjust.fit(m,9217833)
    return m
if __name__=='__main__':
    with p.ProcessPoolExecutor(4)as pool:list(pool.map(train,BOARDS))

