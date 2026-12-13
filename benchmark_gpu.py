"""Validate and measure each available GPU layout inside one LSF allocation."""
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time

with open(os.environ['LSB_DJOB_HOSTFILE']) as hostfile:
    hosts = sorted(set(hostfile.read().split()))
if len(hosts) not in (1, 2):
    raise ValueError('Expected one or two nodes')

steps, tau = 20, 0.0005
repeats = (1, 2, 3)


def run(p, n, lengths, overlap=True, field=None, cpu=False):
    executable = 'wave_mpi' if cpu else 'wave_cuda'
    cmd = ['mpirun', '-np', str(p), '--map-by', 'node', '--bind-to', 'core']
    env = dict(os.environ)
    env.pop('WAVE_NO_OVERLAP', None)
    if not overlap:
        cmd += ['-x', 'WAVE_NO_OVERLAP=1']
    cmd += ['./'+executable, str(n), str(steps)] + [repr(x) for x in lengths] + [repr(tau)]
    if field is not None:
        cmd.append(field)
    try:
        output = subprocess.check_output(cmd, env=env, stderr=subprocess.STDOUT,
                                         universal_newlines=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.output)
    begin, end = output.find('{\n'), output.rfind('\n}')
    if begin < 0 or end < 0:
        raise ValueError('No solver JSON: '+output)
    result = json.loads(output[begin:end+2])
    if (result['processes'],result['n'],result['steps'],result['tau']) != (p,n,steps,tau):
        raise ValueError('Wrong solver configuration')
    if not cpu and (result['nodes'],result['overlap_enabled']) != (len(hosts),overlap):
        raise ValueError('Wrong node placement or overlap mode: '+str(result))
    return result


def same_errors(actual, expected):
    return len(actual)==len(expected) and all(abs(a-b)<=2e-13 for a,b in zip(actual,expected))


def expected_errors(n, length):
    h = length/n
    eigen = -4*(2*math.sin(math.pi/(2*n))**2+math.sin(math.pi/n)**2)/h**2
    mode = [1., 1.+.5*tau**2*eigen]
    for _ in range(2, steps+1):
        mode.append(2*mode[-1]-mode[-2]+tau**2*eigen*mode[-1])
    return [abs(x-math.cos(math.pi*math.sqrt(6)/length*s*tau)) for s,x in enumerate(mode)]

ranks = (len(hosts),) if '--one-per-node' in sys.argv[1:] else (len(hosts), 2*len(hosts))
validation = []
with tempfile.TemporaryDirectory(dir='.') as tmp:
    for lengths in [(1.,)*3, (0.7,1.3,2.1)]:
        path = os.path.abspath(os.path.join(tmp,'field.bin'))
        ref = run(1,17,lengths,field=path,cpu=True)
        from array import array
        def read_field():
            values = array('d')
            with open(path,'rb') as f:
                values.fromfile(f,18*18*17)
                if f.read(1):
                    raise ValueError('Unexpected field size')
            return values
        field = read_field()
        for p in ranks:
            for overlap in (False,True):
                row = run(p,17,lengths,overlap=overlap,field=path)
                diff = max(abs(x-y) for x,y in zip(field,read_field()))
                if diff>2e-13 or not same_errors(row['errors'],ref['errors']):
                    raise ValueError('Full field mismatch')
                validation.append(dict(lengths=lengths,processes=p,nodes=len(hosts),
                                       overlap=overlap,field_difference=diff))
print('Verified all small fields',validation,flush=True)
rng = random.Random(62309)
reference = {(n,length):expected_errors(n,length) for n in (512,864) for length in (1.,math.pi)}
cases = [(n,length,p,overlap) for n,length in sorted(reference) for p in ranks for overlap in (False,True)]
with open('gpu-measurements.jsonl','w',buffering=1) as stream:
    for repeat in repeats:
        order = list(cases)
        rng.shuffle(order)
        for n,length,p,overlap in order:
            row = run(p,n,(length,)*3,overlap=overlap)
            if not same_errors(row['errors'],reference[n,length]):
                raise ValueError('Large-grid error history mismatch')
            row.update(repeat=repeat, mode='cuda', threads=1, gpu_count=p, hosts=hosts)
            stream.write(json.dumps(row)+'\n')
            print(repeat,n,length,len(hosts),p,overlap,row['time'],row['overlap'],flush=True)
files = ('wave.c','gpu.cu','gpu.h','timing.h','Makefile')
with open('gpu-metadata.json','w') as stream:
    json.dump(dict(jobid=os.environ['LSB_JOBID'],hosts=hosts,validation=validation,
                   source_sha256={f:hashlib.sha256(open(f,'rb').read()).hexdigest() for f in files}),
              stream,indent=2)
