from pathlib import Path
import os,sys
P=Path(__file__).resolve().parent
HOME=P.parent
TOP=HOME.parent
V=TOP/'lab4-v29';D=V/'build';OLD=TOP/'lab4-v27'
ISLET='2098d58c5ec73684b12ca4dd8c5d71bc2e43ea005b8e131acac65855d3bd9812'
sys.path[:0]=[str(P),str(D)]
from common29 import *
os.environ['TEMP']=os.environ['TMP']=str(HOME/'temp')
def folder(tag):
    if tag=="reef30":return HOME/"variants"/"reef"
    if tag=='gale':return BASE
    if tag in ('islet','marina','reef'):return V/'variants'/tag
    return HOME/'variants'/tag
def archive30(tag):return folder(tag)/'oj.zip'
def src30(tag):return folder(tag)/'src'
def confirm(tag):
    path=archive30(tag)
    z=read(path.parent/'package.json')
    assert sha(path)==z['archive']
    if tag=='islet':assert z['archive']==ISLET
    return z

