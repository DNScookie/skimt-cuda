import array
import json
import subprocess

def run(binary, p, lengths, path=None, n=17):
    command = ['mpirun','-np',str(p),'--bind-to','core','./'+binary,str(n),'20']
    command += list(lengths)+['0.0005']
    if path:
        command.append(path)
    output = subprocess.check_output(command,universal_newlines=True)
    begin, end = output.find('{\n'), output.rfind('\n}')
    if begin == -1 or end == -1:
        raise RuntimeError('Missing wave output: '+output)
    result = json.loads(output[begin:end+2])
    if result['processes'] != p:
        raise RuntimeError('Unexpected MPI rank count')
    if not path:
        return result
    field = array.array('d')
    with open(path,'rb') as f:
        field.fromfile(f,18*18*17)
    return result['errors'], field

for lengths in (('1','1','1'),('0.7','1.3','2.1')):
    ref_errors, ref_field = run('wave_mpi',1,lengths,'check_reference.bin')
    for p in (1,2):
        errors, field = run('wave_cuda',p,lengths,'check_cuda.bin')
        difference = max(abs(a-b) for a,b in zip(ref_field,field))
        error_difference = max(abs(a-b) for a,b in zip(ref_errors,errors))
        if len(errors) != len(ref_errors) or max(difference,error_difference)>2e-13:
            raise RuntimeError('CUDA and CPU results differ')
        print('lengths={} GPUs={} field_difference={} error_difference={}'.format(
            lengths,p,difference,error_difference),flush=True)
