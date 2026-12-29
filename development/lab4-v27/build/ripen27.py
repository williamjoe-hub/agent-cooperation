import duel27
from duel27 import bench27
bench27.STYLES.update(steady=['spar92-880','spar92-1280'],steadybc=['spar93-880','spar93-1280'],
                      steadyhalf=['spar92-480','spar93-480'],early=['spar92-160','spar93-160'])
if __name__=='__main__':bench27.run(bench27.args())

