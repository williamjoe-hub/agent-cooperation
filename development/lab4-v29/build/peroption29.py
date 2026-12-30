"""Additional high-confidence switching modes, based on current-episode evidence."""
def admit(v,t,a,u,r,l,ll):
    if v==15:return l+u>(1.56 if t<15 else 1.35) and max(a,r)<.12 and ll<-.48*t-1.5
    if v==16:return u>.80 and l>.70 and max(a,r)<.12 and ll<-.47*t-2
    if v==17:return u>.9 and l>.82 and max(a,r)<.08 and ll<-.52*t-2
    if v==18:return u>.935 and l>.64 and a<.06 and r<.12 and t>=11
    if v==19:return a<.065 and r<.105 and l+u>(1.76 if t<=14 else 1.6) and ll<-.58*t-1.5
    if v==20:return u>.86 and l>.6 and max(a,r)<.09 and ll<-.65*t-1
    return False

