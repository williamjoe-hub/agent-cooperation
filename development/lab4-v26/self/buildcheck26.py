from setup26 import *
import zipfile
print(check())
dest=WORK/'check26'
dest.mkdir(exist_ok=True)
with zipfile.ZipFile(BASE/'oj.zip')as z:
    for file in z.namelist():
        src=WORK/'release26'/file
        data=src.read_bytes() if src.is_file() else z.read(file)
        if file=='submission.py':
            assert data.count(b'from slope25 import Team')==1
            data=data.replace(b'from slope25 import Team',b'from anchor26 import Team')
        (dest/file).write_bytes(data)
for name in ('anchor26.py','sparse26.py'):
    (dest/name).write_bytes((WORK/'release26'/name).read_bytes())
print(dest)

