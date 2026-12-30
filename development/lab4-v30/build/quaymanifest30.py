"""Construct the station training split independently of the deployed agent's imports."""
from quayteach30 import *
if __name__=='__main__':
    f=HOME/'teaching'/'quaymaps.json'
    docs=compute()
    contents={str(k):[s,list(map(str,p))]for k,(s,p)in docs.items()}
    if f.is_file():assert read(f)==contents
    else:save(f,contents)
    print(len(contents),sha(f))
