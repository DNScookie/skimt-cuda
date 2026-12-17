import itertools
import json
import math
import os
import random
import socket
import subprocess
from pathlib import Path

starling = 'SLURM_JOB_ID' in os.environ
jobid = os.environ['SLURM_JOB_ID' if starling else 'LSB_JOBID']
if starling:
    hosts = subprocess.check_output(['scontrol','show','hostnames',os.environ['SLURM_JOB_NODELIST']],
                                    universal_newlines=True).split()
    hybrid = [(1,4,1),(2,4,2),(4,4,2),(8,4,2),(16,2,2),(4,8,2)]
    mpi = [(1,1,1),(4,1,1),(8,1,2),(16,1,2),(32,1,2)]
    layouts = [('mpi',)+r for r in mpi]+[('hybrid',)+r for r in hybrid]
    grids = (128,256,512)
else:
    hosts = [socket.gethostname()]
    layouts = [('serial',1,1,1),('omp',1,20,1),('mpi',1,1,1),('mpi',20,1,1),
               ('hybrid',20,1,1),('hybrid',10,2,1),('hybrid',5,4,1),
               ('hybrid',20,2,1),('hybrid',20,4,1),('hybrid',20,8,1),('mpi_step',20,1,1)]
    grids = (512,864)

probe = """import json, os, socket
from pathlib import Path
cores = set()
for cpu in os.sched_getaffinity(0):
    root = Path('/sys/devices/system/cpu/cpu%d/topology' % cpu)
    cores.add(tuple((root/name).open().read().strip() for name in ('physical_package_id','core_id')))
print(json.dumps([socket.gethostname(), sorted(cores), len(os.sched_getaffinity(0))]))
"""


def launch(mode,p,threads,nodes):
    if mode=='serial':
        return ['taskset','-c',str(min(os.sched_getaffinity(0)))]
    if mode=='omp':
        return []
    if starling:
        return ['srun','--mpi=pmi2','--exact','--nodes='+str(nodes),'--ntasks='+str(p),
                '--ntasks-per-node='+str(p//nodes),'--cpus-per-task='+str(threads),
                '--hint=nomultithread','--cpu-bind=cores','--distribution=block:block']
    cores = threads if p<20 else 1
    return ['mpirun','-np',str(p),'--map-by','slot:PE='+str(cores),'--bind-to','core']


def capture(cmd,env=None):
    try:
        return subprocess.check_output(cmd,env=env,universal_newlines=True,stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(e.output)


def run(layout,n,L):
    mode,p,threads,nodes = layout
    executable = 'wave_mpi' if mode=='mpi_step' else 'wave_'+mode
    places = 'threads' if not starling and p==20 and threads>1 else 'cores'
    env = dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_DYNAMIC='FALSE',
               OMP_PLACES=places,OMP_PROC_BIND='spread')
    env.pop('WAVE_STEP_REDUCE',None)
    launcher=launch(*layout)
    if mode=='mpi_step':
        launcher += ['-x','WAVE_STEP_REDUCE=1']
    output = capture(launcher+['./'+executable,str(n),'20',repr(L),repr(L),repr(L),'0.0005'],env)
    row = json.loads(output[output.index('{\n'):output.rindex('\n}')+2])
    if row.get('processes',1)!=p or row.get('threads_max',row.get('threads',1))!=threads:
        raise ValueError('Wrong rank or thread count')
    if mode=='mpi_step' and not row['step_reduce']:
        raise ValueError('Wrong collective mode')
    row.update(mode=mode,processes=p,threads=threads,nodes=nodes)
    return row


bindings={}
unsupported=[]
for layout in layouts:
    mode,p,t,nodes=layout
    if mode=='omp':
        continue
    output = capture(launch(*layout)+['python3','-c',probe])
    masks = [json.loads(line) for line in output.splitlines() if line.startswith('["')]
    cores = t if starling or p<20 else 1
    pairs = [(host,)+tuple(core) for host,mask,_ in masks for core in mask]
    if len(masks)!=p or len({host for host,_,_ in masks})!=nodes or any(len(mask)!=cores for _,mask,_ in masks) or len(set(pairs))!=len(pairs):
        raise ValueError('Wrong CPU binding: '+repr((layout,masks)))
    if not starling and mode=='hybrid' and p==20 and min(cpus for _,_,cpus in masks)<t:
        unsupported.append(layout)
        print('SMT layout unavailable',layout,'allowed threads per core',
              min(cpus for _,_,cpus in masks),flush=True)
        continue
    if any(cpus<t for _,_,cpus in masks):
        raise ValueError('Threads exceed CPU binding: '+repr(layout))
    if starling and nodes==2 and p*t==32 and bindings.get('mpi:32:1'):
        mpi_cores = {(host,)+tuple(core) for host,mask,_ in bindings['mpi:32:1'] for core in mask}
        if set(pairs)!=mpi_cores:
            raise ValueError('Unequal physical core sets across the 32-core comparisons')
    bindings['{}:{}:{}'.format(mode,p,t)] = masks
with open('revision-meta.json','w') as stream:
    json.dump(dict(jobid=jobid,hosts=hosts,bindings=bindings,unsupported=unsupported,
                   large_mpi_one_repeats=3 if starling else 2),stream,indent=2)
layouts=[layout for layout in layouts if layout not in unsupported]
reference={}
for L in (1.,math.pi):
    serial=run(('mpi',1,1,1),17,L)['errors']
    for layout in layouts:
        actual=run(layout,17,L)['errors']
        if len(actual)!=21 or any(abs(a-b)>2e-13 for a,b in zip(actual,serial)):
            raise ValueError('Small-grid numerical mismatch')
print('Affinity and numerical smoke tests passed',flush=True)
rng = random.Random(62309)
with open('revision-runs.jsonl','w',buffering=1) as stream:
    cases=list(itertools.product(layouts,grids,(1.,math.pi)))
    for repeat in range(1,4):
        order=cases[:]
        rng.shuffle(order)
        for layout,n,L in order:
            if not starling and layout[1:3]==(1,1) and layout[0]=='serial':
                continue
            if not starling and layout==('mpi',1,1,1) and n==864 and repeat==3:
                continue
            row=run(layout,n,L)
            h=L/n
            eigen = -4*(2*math.sin(math.pi/(2*n))**2+math.sin(math.pi/n)**2)/h**2
            amplitude=[1.,1.+.5*.0005**2*eigen]
            for _ in range(19):
                amplitude.append(2*amplitude[-1]-amplitude[-2]+.0005**2*eigen*amplitude[-1])
            expected=[abs(a-math.cos(math.pi*math.sqrt(6)/L*step*.0005)) for step,a in enumerate(amplitude)]
            if len(row['errors'])!=21 or not all(abs(a-b)<=2e-13 for a,b in zip(row['errors'],expected)):
                raise ValueError('Incorrect error history')
            row['repeat']=repeat
            stream.write(json.dumps(row)+'\n')
            print(repeat,layout,n,L,row['time'],row['profile']['reduce'] if 'reduce' in row['profile'] else 0,flush=True)
with open('revision-complete','w') as stream:
    stream.write('complete\n')
