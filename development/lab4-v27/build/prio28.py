from priority27 import *
for m,name in [(9,'opalite'),(1,'ray'),(6,'canal'),(7,'fiber')]:
    guard(3550)
    sweep(m,[name])
    compare(m,n=4)
