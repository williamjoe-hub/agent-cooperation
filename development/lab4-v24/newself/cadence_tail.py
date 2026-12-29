@lru_cache(1)
def second_layout(k):
    # Include a nearby buffer for simmering pots. At most one serving,
    # ingredient or plate can be awaiting a second visit in this search.
    arms = market(k, 2)
    extras = staging(k, arms)
    return Layout(k, (arms,extras)) if extras else None


# Consume suffix updates in the incumbent's original chronological order.
# During a match these predictions use only this cook pair's joint state.
FORECAST = {2: 3, 3: 5, 4: 7, 5: 9, 6: 11, 7: 13,
            8: 15, 9: 17, 10: 19, 11: 21, 12: 24}
EARLY = {2: 0, 3: 15000, 4: 30000, 5: 45000,
         7: 60000, 8: 75000, 9: 90000, 10: -1, 11: -2}
LATE = {13:0,14:12500,15:25000,16:37500,17:50000,18:62500,
        19:75000,20:87500,21:100000,22:-1,23:-2}


def warm(plan, upto):
    if upto == -1:
        plan.connect()
    elif upto == -2:
        plan.finish()
    else:
        plan.advance(upto)


class Team(Prior):
    def pair(self,obs):
        t=obs['step']
        if t==2:
            actual=super().pair(obs)
            if (self.k is None or self.start!=0 or not eligible(self.k)
                    or len(self.actions)<=24 or layout(self.k) is None):
                return actual
            self.future = (3, step(self.k,encode(self.k,obs),*actual)[0])
        if t>24 or t<2 or not getattr(self,'future',None):
            return super().pair(obs)
        if t in FORECAST:
            u,state=self.future
            while u<=FORECAST[t] and u<len(self.actions):
                if u%2 or u==24:
                    super().pair(decode(self.k,state,u))
                if u>=len(self.actions):
                    break
                state=step(self.k,state,*self.actions[u])[0]
                u+=1
            self.future=u,state
            plan=layout(self.k)
            if t in EARLY:
                warm(plan,EARLY[t])
            elif u>24:
                plan.finish()
                new=improve(plan,encode(self.k,obs),self.actions[t:],400-t,self.option)
                self.actions=self.actions[:t]+new
        elif t<len(self.actions):
            plan=second_layout(self.k)
            if plan is not None:
                if t in LATE:
                    warm(plan,LATE[t])
                elif t==24:
                    plan.finish()
                    new=improve(plan,encode(self.k,obs),self.actions[t:],400-t,self.option)
                    self.actions=self.actions[:t]+new
        if t<len(self.actions):
            return list(self.actions[t])
        return self.backup.pair(obs)

