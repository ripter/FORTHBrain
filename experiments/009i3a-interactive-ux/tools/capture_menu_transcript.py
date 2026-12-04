import os, pty, select, subprocess, time, re
from pathlib import Path
ROOT=Path(os.getcwd()); ARCH=ROOT/'experiments/009i3a-interactive-ux/terminal-transcripts'
ENV=dict(os.environ); ENV.pop('FORTHBRAIN_PORTABLE_CORE',None)
ENV['FORTHBRAIN_LIBDIR']=str(ROOT/'build'); ENV['XDG_CACHE_HOME']=str(ROOT/'build/gforth-cache-009'); ENV['GFORTHHIST']=str(ROOT/'build/009i3a/menu-history')
master,slave=pty.openpty(); p=subprocess.Popen(['gforth','cli.fs'],stdin=slave,stdout=slave,stderr=slave,cwd=ROOT,env=ENV,close_fds=True); os.close(slave)
buf=b''; allb=b''
def read_for(sec):
    global buf,allb
    end=time.time()+sec
    while time.time()<end:
        r,_,_=select.select([master],[],[],0.05)
        if r:
            try:c=os.read(master,65536)
            except OSError:break
            if not c:break
            buf+=c; allb+=c
    out=buf.decode('utf-8','replace'); buf=b''; return out
def read_until(marker,timeout=10):
    global buf, allb
    end=time.time()+timeout
    while marker not in buf.decode('utf-8','replace'):
        if time.time()>end: break
        read_for(.1)
    out=buf.decode('utf-8','replace'); buf=b''; return out
def send(s): os.write(master,s.encode())
read_until('fb> ',15)
send('/'); read_for(.4)
send('lo'); read_for(.4)
send('\t'); read_for(.4)
send('\x1b'); read_for(.3)
send('\x15'); read_for(.2)
send('/load '); read_for(.3)
send('build/models/Smol'); read_for(.4)
send('\t'); read_for(.4)
send('\x1b'); read_for(.3)
send('\x15'); read_for(.2)
send('/quit\r'); read_until('unloaded',10)
try:p.wait(timeout=5)
except: p.kill()
os.close(master)
raw=allb.decode('utf-8','replace')
def strip(raw):
    raw=re.sub(r'\x1b\][^\x07]*\x07','',raw)
    raw=re.sub(r'\x1b\[[0-9;?]*[A-Za-z]','',raw)
    raw=raw.replace('\x1b7','').replace('\x1b8','').replace('\x1b','')
    raw=raw.replace('\r','\n')
    return '\n'.join(line.rstrip() for line in raw.split('\n')).strip()+'\n'
(ARCH/'interactive-discovery-raw.txt').write_text(raw)
(ARCH/'interactive-discovery.txt').write_text(strip(raw))
print('menu transcript written')
