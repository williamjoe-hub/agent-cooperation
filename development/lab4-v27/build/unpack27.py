from lab27 import *
import zipfile
def expand(tag):
    info=record(tag);z=packed(tag)
    assert tag not in ('base','src')and sha(z)==info['archive']
    dst=folder(tag);dst.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(z)as src:
        for f in src.namelist():
            assert f==Path(f).name
            p=dst/f
            if not p.exists():p.write_bytes(src.read(f))
            assert sha(p)==info['files'][f]
if __name__=='__main__':expand(sys.argv[1])
