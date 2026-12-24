"""Four synchronized snapshots from the paired test with the local neural teammate."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"v4"/"reference"/"src"))
import figures as g
from matplotlib.font_manager import FontProperties
g.OUT=ROOT/'figures'
fp=FontProperties(family='Microsoft YaHei',size=8.6,weight="bold")
frames=[json.loads((ROOT/f).read_bytes())["frames"] for f in ('v4/build/trace/replay-97008001.json','logs/trace5.json')]
fig,axs=g.plt.subplots(1,4,figsize=(7.9,2.3),gridspec_kw={'wspace':.085})
for ax,(idx,t,desc) in zip(axs,[(0,87,'接盘受阻'),(1,45,'递盘'),(1,56,'盛汤'),(1,65,'首单交付')]):
    ob=frames[idx][t]['obs']
    g.board(ax,ob['objects'],ob['players'],ob['pot_timers'])
    ax.set_title(f'V{4+idx}   t = {t}   {desc}',fontproperties=fp,loc='center',color=g.JADE if idx else g.ORANGE)
g.save(fig,'contrast5')
