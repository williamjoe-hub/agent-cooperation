from paired25 import *
def aggregate(selection,group,baseline,vars):
    matrix=[]
    for j in ranges(selection):
        name=name_for(j,group)
        rec=[load(j,name,2,m)for m in [baseline]+vars]
        row=[sum(r['scores'])for r in rec]
        print(j,FAMS[j%4],name,*row,'  |  ',*[x-row[0]for x in row[1:]],flush=True)
        matrix.append((j,row))
    for f in range(4):
        data=[x for j,x in matrix if j%4==f]
        if not data:continue
        total=np.sum(data,axis=0)
        print(FAMS[f],total,total-total[0],flush=True)
    total=np.sum([x for j,x in matrix],axis=0)
    print('total',total,total-total[0])
if __name__=='__main__':aggregate(*sys.argv[1:4],sys.argv[4].split(','))
