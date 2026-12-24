"""Optional circuit test for a serving cook, not part of the released policy."""
def serving(actor,z,action):
    k=actor.k
    i=actor.i
    if not (actor.special and k.ring and len(k.floor)==16 and len(k.onions)==1 and len(k.goals)==1):
        return action
    if z[i+2]!=9 or actor.generic.wait<6:
        return action
    goal=k.goals[0]
    if k.first[goal][z[i]]==5:
        return action
    choice=k.detour(z[i],z[1-i]//4,goal)
    return choice if choice>=0 else action
