from drive import *
def describe(n,items=()):
    k=kitchen(initial(MAP,5));a=Instant(n,k)
    positions=[135,132,133,96,97,98,100,103,134,168,169,170,124,125,126,205,210]
    tasks=[(40,2),(46,1),(81,1),(117,1),(153,1),(189,2),(194,2),(198,0),(160,0),(124,2),(126,5)]
    print('actor',n,'pose desired',tasks)
    for p in positions:
        vals=[]
        for q,act in tasks:
            row=a.probabilities((p,q,1,3,(23,23),items),50,1)
            val=row[act]-(row[act-1]if act else 0)
            vals.append(round(100*val))
        print(p,*vals)
if __name__=='__main__':
    for n in sys.argv[1:]:describe(n)

