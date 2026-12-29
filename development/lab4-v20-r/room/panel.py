from trace import *
if __name__=='__main__':
    (here/'check').mkdir(exist_ok=True)
    with ProcessPoolExecutor(3)as pool:
        list(pool.map(run,[('check',*u)for u in jobs(7,2259201)if u[0]in ('9','7')and u[1].startswith(('last','pg'))]))
