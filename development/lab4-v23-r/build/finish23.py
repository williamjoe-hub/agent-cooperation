"""Append final logs and instructions to the tested bundle, guarding against stale files."""
from package23 import *
def finalize():
    archive=out/'reproduction.zip'
    with ZipFile(archive,'a',compression=ZIP_DEFLATED,compresslevel=5) as z:
        prev=set(z.namelist())
        for f in sorted(R.rglob('*')):
            if not f.is_file() or not include(f):continue
            key=f.relative_to(R).as_posix()
            if key in prev:
                assert z.read(key)==f.read_bytes(),key
            else:z.write(f,key)
    with ZipFile(archive)as z:
        assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
        for key in ('README.md','revised/logs/confirmation.json','revised/logs/pinned-fresh.json','revised/logs/lastpg.json','logs/v19-confirm.json','logs/revised-confirm.json','build/rebuild23.py','build/checkconfirm23.py'):
            assert z.read(key)==(R/key).read_bytes()
    for f in ('oj.zip','replay.html','README.md','results.json'):assert (out/f).is_file()
    (out/'SHA256SUMS.txt').write_bytes((''.join(digest(out/f)+'  '+f+'\n' for f in ['oj.zip','replay.html','README.md','results.json','reproduction.zip'])).encode())
    print('Final files validated.')
if __name__=='__main__':finalize()
