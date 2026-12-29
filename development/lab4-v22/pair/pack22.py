from pathlib import Path
D=Path(__file__).resolve().parent
x=(D/'route20.py').read_text().replace('upgrade(', 'upgrade20(').replace('class Team(Prior):','class ContactTeam(Prior):')
y=(D/'team21.py').read_text().replace('from route20 import Team as Prior, step, encode, realized, eligible, ensemble, retime, key, canon, area, repair','').replace('class Team(Prior):','class Team(ContactTeam):')
(D/'pair22.py').write_text(x+'\n\n'+y,encoding='utf8')
