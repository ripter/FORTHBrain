import os, subprocess, sys, tempfile, shutil
from pathlib import Path
import numpy as np
sys.path.insert(0,'.')
from tests.test_qwen_native_009h import make_env, TOKENS_5, LAYER_ABS_TOL, LAYER_REL_TOL, FINAL_ABS_TOL, FINAL_REL_TOL
from tests.qwen35_generation_ref import BUILD, CAPTURE, SMALL, GFORTH, metrics, topk, COS_TOL, LOGIT_ABS_TOL, LOGIT_REL_TOL
tmp=Path('/tmp/cmp-complete-009h1'); tmp.mkdir(exist_ok=True)
cap=tmp/'cap5'; cap.mkdir(exist_ok=True)
if not (cap/'l_out-0.bin').exists():
    p=subprocess.run([str(CAPTURE),str(SMALL),str(cap),'0',','.join(str(i) for i in range(24)),*[str(t) for t in TOKENS_5]],cwd='.',capture_output=True,text=True,timeout=600)
    if p.returncode: raise SystemExit('capture failed '+p.stderr[-1000:])
ref_layers=np.stack([np.fromfile(cap/f'l_out-{il}.bin',dtype='<f4').reshape(5,1024) for il in range(24)])
ref_final=np.fromfile(cap/'result_norm.bin',dtype='<f4').reshape(5,1024)[-1]
ref_logits=np.fromfile(cap/'result_output.bin',dtype='<f4').reshape(5,248320)[-1]
def run(config, dp, cp, nw=1):
    d=tmp/config; d.mkdir(exist_ok=True)
    sets='\n'.join(f'{t} ids {i} cells + !' for i,t in enumerate(TOKENS_5))
    port=''
    if dp: port += "s\" FB_SSM_DELTA_PORTABLE\" getenv nip [IF] ' ssm-delta-f32 is op-ssm-delta [THEN]\n"
    if cp: port += "s\" FB_SSM_CONV_PORTABLE\"  getenv nip [IF] ' ssm-conv-f32  is op-ssm-conv  [THEN]\n"
    nwline=f'{nw} forthbrain-parallel-on\n' if nw>1 else ''
    off='forthbrain-parallel-off\n' if nw>1 else ''
    script=f'''
require {Path.cwd()/'src/qwen35-model.fs'}
: dump-f ( addr n c-addr u -- ) w/o create-file throw {{ fd }} fd write-file throw fd close-file throw ;
s" {SMALL}" brain-open
q35m-init
16 q35m-alloc
q35m-vocab 4 * allocate throw Constant lbuf
Create ids 5 cells allot
{sets}
{nwline}{port}
q35m-reset
ids 5 lbuf q35m-prefill
q35m-hidden s" {d/'final.bin'}" dump-f
lbuf q35m-vocab 4 * s" {d/'logits.bin'}" dump-f
{off}q35m-free brain-close
." DONE" cr
bye
'''
    e=make_env(libdir=True,portable=False)
    e['FB_SSM_DELTA_PORTABLE']='1' if dp else ''
    e['FB_SSM_CONV_PORTABLE']='1' if cp else ''
    p=subprocess.run([GFORTH,'-e',script],cwd='.',env=e,capture_output=True,text=True,timeout=600)
    out=p.stdout+p.stderr
    if p.returncode or 'error:' in out or 'Backtrace' in out:
        raise SystemExit(f'{config} failed\n{out[-3000:]}')
    final=np.fromfile(d/'final.bin',dtype='<f4'); logits=np.fromfile(d/'logits.bin',dtype='<f4')
    mf=metrics(final,ref_final); ml=metrics(logits,ref_logits)
    ok=(mf['max_abs']<=FINAL_ABS_TOL and mf['max_rel']<=FINAL_REL_TOL and mf['cosine']>=COS_TOL and
        ml['max_abs']<=LOGIT_ABS_TOL and ml['max_rel']<=LOGIT_REL_TOL and ml['cosine']>=COS_TOL and
        int(np.argmax(logits))==int(np.argmax(ref_logits)) and set(topk(logits))==set(topk(ref_logits)))
    print(config, 'final', {k:round(v,6) for k,v in mf.items()}, 'logits', {k:round(v,6) for k,v in ml.items()}, 'top1', int(np.argmax(logits)), int(np.argmax(ref_logits)), 'PASS' if ok else 'FAIL')
    return ok
res={}
res['A']=run('A',True,True)
res['B']=run('B',True,False)
res['C']=run('C',False,True)
res['D']=run('D',False,False)
res['D4w']=run('D4w',False,False,nw=4)
print('ALL_PASS', all(res.values()))
