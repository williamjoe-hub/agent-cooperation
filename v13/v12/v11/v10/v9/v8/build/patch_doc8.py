from pathlib import Path
p=Path("build/report8.py")
s=p.read_text(encoding='utf-8-sig').replace("s=read(R/'logs/summary.json')", """draft='--draft' in sys.argv
early=read(R/'logs/summary.json')
s=early if draft else read(R/'logs/final.json')""").replace("blind=s['blind'];prior=s['prior']","blind=s['blind' if draft else 'repeat'];prior=s['prior'];diag=s['blind']")
s=s.replace("read(R/'logs/integration.json')['archive']","read(R/('logs/integration.json' if draft else 'logs/release.json'))['archive']")
s=s.replace("verify=read(R/'logs/verify.json')","verify=read(R/('logs/verify.json' if draft else 'logs/final-verify.json'))").replace("pin=read(R/'logs/pinned.json')","pin=read(R/('logs/pinned.json' if draft else 'logs/pinned-repeat.json'))").replace("trial=read(R/'logs/src-blind.json')","trial=read(R/('logs/src-blind.json' if draft else 'logs/src-repeat.json'))")
s=s.replace(",'个人开发记录 V8')",",'个人开发记录 V8-R')").replace('V7-S 和 V8 的综合平均','V7-S 和 V8-R 的综合平均').replace('V8 尚无正式成绩。','新版尚无正式成绩。').replace('V8 在两套本地测试上的表现','V8-R 在三套本地测试上的表现').replace('两套的搭档、生成图和随机起点不同。','三套搭档和地图各不相同，仅独立组未用于调试。').replace("compare(blind,'独立搭档')+","compare(blind,'独立搭档')+'\\n'+compare(diag,'诊断搭档')+")
s=s.replace('V8 从 V7-S 继续训练。','V8-R 从 V7-S 继续训练。').replace('每套每版 1,920 局，增量均以该套 V7-S 为基准。','每版每套覆盖 1,920 局，增量以该套 V7-S 为基准。').replace('V8 供货模块','V8 初版供货').replace('第 10 页介绍的响应策略','第 11 页介绍的响应策略')
p.write_text(s,encoding='utf8')

