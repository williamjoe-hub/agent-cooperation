from runprofile import *
base=Path("test7.in").read_text().split("2 31 49")[0]
members=['found3c.txt','found3d.txt','inner25.txt','outer2.txt','mixed.txt','side_0_shelf2.txt','side_2_shelf9.txt','side_4_shelf2.txt']
def makepairs(arg):
    parts=[int(x) for x in arg.split('-')]
    name='combo'+arg
    Path(name+'.in').write_text(base+' '.join(map(str,[len(parts)+2,31,49,*parts]))+'\n')
    return name
if __name__=='__main__':
    cfg=sys.argv[3].split(',')
    refs=members+sys.argv[4:]
    runprofile(sys.argv[1],[(makepairs(c),int(sys.argv[2]),1)for c in cfg],refs)
