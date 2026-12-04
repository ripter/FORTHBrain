import os, pty, select, subprocess, time, sys, re
ROOT=os.getcwd()
master, slave = pty.openpty()
env=dict(os.environ)
env.pop('FORTHBRAIN_PORTABLE_CORE', None)
env['FORTHBRAIN_LIBDIR']=os.path.join(ROOT,'build')
env['XDG_CACHE_HOME']=os.path.join(ROOT,'build/gforth-cache-009')
env['GFORTHHIST']=os.path.join(ROOT,'build/009i3a/27b-history')
p=subprocess.Popen(['gforth','cli.fs'],stdin=slave,stdout=slave,stderr=slave,cwd=ROOT,env=env,close_fds=True)
os.close(slave)
buf=b''
def drain(sec):
    global buf
    end=time.time()+sec
    while time.time()<end:
        r,_,_=select.select([master],[],[],0.05)
        if r:
            try:c=os.read(master,65536)
            except OSError:break
            if not c:break
            buf+=c
    out=buf.decode('utf-8','replace');buf=b'';return out
def read_until(marker,timeout):
    global buf
    end=time.time()+timeout
    while marker not in buf.decode('utf-8','replace'):
        if time.time()>end:
            out=buf.decode('utf-8','replace');buf=b'';return out+'<<TIMEOUT>>'
        r,_,_=select.select([master],[],[],0.1)
        if r:
            try:c=os.read(master,65536)
            except OSError:break
            if not c:break
            buf+=c
    out=buf.decode('utf-8','replace');buf=b'';return out
def send(s):os.write(master,s.encode())
allout=[]
def step(cmd,marker='fb> ',timeout=60):
    send(cmd+'\r')
    out=read_until(marker,timeout)
    allout.append(out)
    print('---',cmd,'---')
    print(out[-3000:])
    return out
start=read_until('fb> ',20); allout.append(start); print('START',start[-500:])
step('/context 128')
step('/native')
step('/load-experimental-27b /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf', timeout=120)
step('/thinking off')
step('/max-tokens 4')
step('/temperature 0')
step('/stats on')
step('Reply with OK.', marker='stats:', timeout=180)
# drain prompt and quit
out=drain(1.0); allout.append(out); print('POST',out[-1000:])
step('/quit', marker='unloaded', timeout=30)
try:p.wait(timeout=10)
except Exception as e: print('waitfail',e); p.kill()
print('RC',p.returncode)
open('build/009i3a/27b-raw.txt','w').write(''.join(allout))
