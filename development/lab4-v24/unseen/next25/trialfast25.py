"""Run screened developmental interventions with the same accelerated response hooks."""
if __name__=='__main__':
    import resource25
    resource25.wait()
import accelerated25 as speed
import safebench25
import bench
bench.install=speed.install
bench.Episode.__init__=speed.init
bench.Agent.act_batch=speed.act
if __name__=='__main__':safebench25.loop()
