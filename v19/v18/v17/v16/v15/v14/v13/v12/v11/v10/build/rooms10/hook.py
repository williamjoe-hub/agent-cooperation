"""Run a candidate immediately after observation, before the older planning path."""
import responder
original=responder.assign
class Answer(Exception):pass
def alternate(actor,z):
    import rooms10
    if actor.mode10 in ('limit','east'):
        import rescue10
        a=rescue10.propose(actor,z,actor.h10,actor.mode10=='limit')
    else:a=rooms10.choose(actor,z,actor.h10,actor.mode10)
    if a is not None:
        actor.uses9=getattr(actor,'uses9',0)+1
        actor.last=actor.generic.last=a
        raise Answer(a)
    return original(actor,z)
def wrap(old,mode):
    def act(self,z,r):
        self.h10=r;self.mode10=mode
        responder.assign=alternate
        try:return old(self,z,r)
        except Answer as result:return result.args[0]
        finally:responder.assign=original
    return act

