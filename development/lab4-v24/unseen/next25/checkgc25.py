"""Exercise all cleanup exits. The prior GC configuration must survive every decision."""
import expense25
import lifetime25
from types import SimpleNamespace
import gc
def main():
    agent=SimpleNamespace(sessions=[])
    enabled=gc.isenabled()
    old=gc.get_threshold()
    counts=0
    class MarkerError(Exception):pass
    def succeed(a,o):
        samples=[(v,[])for v in range(3013)]
        return [0]
    def fail(a,o):
        samples=[(v,[])for v in range(3013)]
        raise MarkerError()
    try:
        for on in (False,True):
            for c in ((700,10,10),(2000,20,40),(0,3,2),(50000,25,30)):
                (gc.enable if on else gc.disable)()
                gc.set_threshold(*c)
                assert lifetime25.call(succeed,agent,[])==[0]
                assert gc.get_threshold()==c and gc.isenabled()==on
                try:lifetime25.call(fail,agent,[])
                except MarkerError:pass
                else:raise AssertionError
                assert gc.get_threshold()==c and gc.isenabled()==on
                counts+=2
        def slot(on):
            return SimpleNamespace(active=on,k=SimpleNamespace(bridge=()),response=SimpleNamespace(unseen=True))
        agent.sessions=[slot(False),slot(True)]
        assert lifetime25.discard(agent)==False
        agent.sessions[1].active=False
        agent.sessions[1].k.bridge=(3,)
        assert lifetime25.discard(agent)==False
        agent.sessions[1].k.bridge=()
        agent.sessions[0].response.unseen=False
        assert lifetime25.discard(agent)==False
        agent.sessions[0].response.unseen=True
        assert [lifetime25.discard(agent)for _ in range(5)]==[True,True,True,False,False]
    finally:
        (gc.enable if enabled else gc.disable)()
        gc.set_threshold(*old)
    print(counts,'cleanup exits verified, all four gate conditions verified')
if __name__=='__main__':main()
