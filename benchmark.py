import hashlib
import json
import math
import os
import random
import subprocess
import time

host = subprocess.check_output(['hostname'], universal_newlines=True).strip()
hosts = [host]

steps, tau, repeats = 20, 0.0005, 3
metadata = dict(jobid=os.environ['LSB_JOBID'], hosts=hosts, steps=steps, tau=tau, repeats=repeats,
                started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                cuda=subprocess.check_output(['/usr/local/cuda-10.2/bin/nvcc','--version'],universal_newlines=True),
                mpi=subprocess.check_output(['mpirun','--version'],universal_newlines=True),
                source_sha256={p:hashlib.sha256(open(p,'rb').read()).hexdigest()
                               for p in ('wave.c','wave_mpi.c','wave_serial.c','wave_hybrid.c','gpu.cu','gpu.h','timing.h','Makefile')})

def run(mode, p, threads, n, length):
    cores = 'none' if mode == 'omp' else 'core'
    binary = 'serial' if mode == 'omp' else mode
    cmd = ['mpirun','-np',str(p),'--bind-to',cores,'./wave_'+binary,str(n),str(steps)]
    if mode == 'omp':
        cmd[cmd.index('./wave_serial')] = './wave_omp'
    cmd += [repr(length)]*3+[repr(tau)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC='FALSE',
               OMP_PLACES='cores' if mode == 'omp' else 'threads', OMP_PROC_BIND='spread')
    started = time.monotonic()
    try:
        output = subprocess.check_output(cmd, env=env, universal_newlines=True, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as error:
        raise RuntimeError('MPI launch failed: '+error.output)
    end_to_end = time.monotonic()-started
    begin,end = output.find('{\n'),output.rfind('\n}')
    if begin < 0 or end < 0:
        raise RuntimeError('Missing wave output: '+output)
    r = json.loads(output[begin:end+2])
    if (r.get('processes',1),r['n'],r['steps'],r['tau'],r['lx'],r['ly'],r['lz']) != (p,n,steps,tau,length,length,length):
        raise ValueError('Unexpected run configuration')
    if mode == 'hybrid' and (r['threads_min'],r['threads_max']) != (threads,threads):
        raise ValueError('Unexpected hybrid team size')
    if mode in ('serial','omp') and r['threads'] != threads:
        raise ValueError('Unexpected OpenMP team size')
    r.update(mode=mode,processes=p,threads=threads,nodes=1,hosts=hosts,
             gpu_count=p if mode=='cuda' else 0, launcher_elapsed=end_to_end)
    return r

def errors_for(n,L):
    h = L/n
    eigen = -4*(2*math.sin(math.pi/(2*n))**2+math.sin(math.pi/n)**2)/h**2
    a = [1.,1.+.5*tau**2*eigen]
    for s in range(2,steps+1):
        a.append(2*a[-1]-a[-2]+tau**2*eigen*a[-1])
    return [abs(x-math.cos(math.pi*math.sqrt(6)/L*s*tau)) for s,x in enumerate(a)]

def check(r, errors):
    if len(r['errors']) != len(errors) or any(abs(a-b)>2e-13 for a,b in zip(r['errors'],errors)):
        raise ValueError('Unexpected numerical errors: '+str(r))

layouts = [('serial',1,1),('omp',1,20),('mpi',20,1),('hybrid',20,8),('cuda',1,1),('cuda',2,1)]
reference = {(n,L):errors_for(n,L) for n in (512,864) for L in (1.,math.pi)}
cases = [(mode,p,threads,n,L) for mode,p,threads in layouts for n,L in sorted(reference)]
rng = random.Random(62309)
with open('raw.jsonl','w',buffering=1) as stream:
    for repeat in range(1,repeats+1):
        order = cases[:]
        rng.shuffle(order)
        if repeat == 1:
            order.remove(('cuda',1,1,864,1.))
            order.insert(0,('cuda',1,1,864,1.))
        for mode,p,threads,n,L in order:
            r = run(mode,p,threads,n,L)
            check(r,reference[n,L])
            r['repeat'] = repeat
            stream.write(json.dumps(r)+'\n')
            print(repeat,mode,p,threads,n,L,r['time'],r.get('gpu_memory'),flush=True)
metadata['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
with open('metadata.json','w') as f:
    json.dump(metadata,f,indent=2)
