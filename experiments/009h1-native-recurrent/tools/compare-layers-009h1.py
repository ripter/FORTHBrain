import os, subprocess, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0,'.')
from tests.test_qwen_recurrent_009f import CAPTURE, SMALL, TOKENS, GFORTH, BUILD
from tests.gguf_ref import parse_gguf_independent
tmp=Path('/tmp/cmp-layers-009h1'); tmp.mkdir(exist_ok=True)
cap=tmp/'cap0'
if not (cap/'t0').exists():
    cap.mkdir(exist_ok=True)
    env=dict(os.environ); env['LLAMA_CAP_STEP']='1'
    subprocess.run([str(CAPTURE),str(SMALL),str(cap),'0','0',*[str(t) for t in TOKENS]],check=True,capture_output=True,env=env)
info=parse_gguf_independent(SMALL); kv={k:v[1] for k,v in info.kv.items()}
seq=len(TOKENS)
inp=np.stack([np.fromfile(cap/f't{t}'/'model.input_embed.bin',dtype='<f4') for t in range(seq)]).astype('<f4')
ip=tmp/'in.f32'; inp.tofile(ip)
per=kv['qwen35.ssm.state_size']**2*kv['qwen35.ssm.time_step_rank']
conv_per=(kv['qwen35.ssm.conv_kernel']-1)*kv['qwen35.ssm.inner_size']
def run(layer,tag,native):
    d=tmp/f'{tag}-{layer}'; d.mkdir(exist_ok=True)
    env={k:v for k,v in os.environ.items() if k not in {'FORTHBRAIN_UPDATE_ARCHIVES'}}
    env.update({'XDG_CACHE_HOME':str(BUILD/'gforth-cache-009'),'FB_QWEN_MODEL':str(SMALL),'FB_LAYER':str(layer),'FB_INP':str(ip),'FB_OUT':str(d/'out.bin'),'FB_DUMPDIR':str(d),'FORTHBRAIN_LIBDIR':str(BUILD)})
    if native: env['FB_SSM_NATIVE']='1'
    p=subprocess.run([GFORTH,'tests/qwen35-recurrent-009f.fs'],cwd=Path('.').resolve(),env=env,capture_output=True,text=True,timeout=900)
    out=p.stdout+p.stderr
    if p.returncode or 'error:' in out or 'Backtrace' in out: raise SystemExit(f'{tag}-{layer} failed\n{out[-2000:]}')
    return d
res={}
for layer in [0,4,17,22]:
    port=run(layer,'port',False); nat=run(layer,'nat',True)
    slot=layer-(layer+1)//4
    rec={'layer':layer,'slot':slot,'tokens':seq,'stages':{},'state_over_time':[],'conv_over_time':[]}
    for s in ['attn_norm','qkv','conv_silu','q','k','v','attn','gated','out','res','post','swiglu','down']:
        a=np.stack([np.fromfile(port/f'{s}-{t}.bin',dtype='<f4') for t in range(seq)]).astype(np.float64)
        b=np.stack([np.fromfile(nat/f'{s}-{t}.bin',dtype='<f4') for t in range(seq)]).astype(np.float64)
        d=np.abs(a-b)
        rec['stages'][s]={'max_abs':float(d.max()),'max_rel':float(d.max()/(np.abs(a).max()+1e-30)),'byte_diffs':int(np.count_nonzero(a!=b))}
    for t in range(seq):
        a=np.fromfile(port/f'state-{t}.bin',dtype='<f4')[slot*per:(slot+1)*per].astype(np.float64)
        b=np.fromfile(nat/f'state-{t}.bin',dtype='<f4')[slot*per:(slot+1)*per].astype(np.float64)
        rec['state_over_time'].append({'token':t,'max_abs':float(np.abs(a-b).max()),'max_rel':float(np.abs(a-b).max()/(np.abs(a).max()+1e-30)),'byte_diffs':int(np.count_nonzero(a!=b))})
        if t>0:
            a=np.fromfile(port/f'conv_state-{t-1}.bin',dtype='<f4')[slot*conv_per:(slot+1)*conv_per].astype(np.float64)
            b=np.fromfile(nat/f'conv_state-{t-1}.bin',dtype='<f4')[slot*conv_per:(slot+1)*conv_per].astype(np.float64)
            rec['conv_over_time'].append({'token':t-1,'max_abs':float(np.abs(a-b).max()),'max_rel':float(np.abs(a-b).max()/(np.abs(a).max()+1e-30)),'byte_diffs':int(np.count_nonzero(a!=b))})
    res[layer]=rec
    smax=max(x['max_abs'] for x in rec['state_over_time']); cmax=max((x['max_abs'] for x in rec['conv_over_time']),default=0)
    print(f"layer {layer}: attn {rec['stages']['attn']['max_abs']:.3e} out {rec['stages']['out']['max_abs']:.3e} state {smax:.3e} conv {cmax:.3e}")
Path('build/compare-layers-009h1.json').write_text(json.dumps(res,indent=2)+'\n')
print('saved build/compare-layers-009h1.json')
