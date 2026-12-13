#include <cuda_runtime.h>
#include <new>
#include "gpu.h"
#include "timing.h"

enum { block_size = 256, warp_size = 32, warps = block_size / warp_size };
struct Grid {
    int nx, ny, nz;
    size_t row, plane, count, interior;
};
struct Gpu {
    Grid g;
    double *prev, *curr, *next, *sx, *sy, *sz;
    double *low, *high, *maxima, *error;
    int blocks, measure_blocks;
    GpuTiming timing;
};

static cudaError_t status = cudaSuccess;
static bool ok(cudaError_t code) { status = code; return code == cudaSuccess; }
const char *gpu_error(void) { return cudaGetErrorString(status); }
static bool allocate(double **p, size_t n) { return ok(cudaMalloc((void **)p,n*sizeof(double))); }
static bool transfer(Gpu *gpu, void *dst, const void *src, size_t n, cudaMemcpyKind kind) {
    double start = wall_time();
    bool success = ok(cudaMemcpy(dst, src, n * sizeof(double), kind));
    double &elapsed = kind == cudaMemcpyHostToDevice ? gpu->timing.h2d : gpu->timing.d2h;
    elapsed += wall_time() - start;
    return success;
}

static bool finish_kernel(double start, double &elapsed) {
    bool success = ok(cudaGetLastError()) && ok(cudaDeviceSynchronize());
    elapsed += wall_time() - start;
    return success;
}

int gpu_count(void) {
    int count;
    return ok(cudaGetDeviceCount(&count)) ? count : -1;
}

Gpu *gpu_create(int device, const int size[3], const double *initial,
                const double *sx, const double *sy, const double *sz, int max_face) {
    if (!ok(cudaSetDevice(device))) return NULL;
    Gpu *gpu = new (std::nothrow) Gpu();
    if (!gpu) { status = cudaErrorMemoryAllocation; return NULL; }
    Grid &g = gpu->g;
    g.nx=size[0]; g.ny=size[1]; g.nz=size[2];
    g.row=g.nz+2; g.plane=(g.ny+2)*g.row; g.count=(g.nx+2)*g.plane;
    g.interior=(size_t)g.nx*g.ny*g.nz;
    gpu->blocks=(g.interior+block_size-1)/block_size;

    gpu->measure_blocks = gpu->blocks < 8192 ? gpu->blocks : 8192;
    gpu->timing.bytes = sizeof(double) * (3*g.count + g.nx + g.ny + g.nz
                                         + 2*max_face + warps*(gpu->measure_blocks + 1));

    if (!ok(cudaMemGetInfo(&gpu->timing.free_before, &gpu->timing.total_memory))
        || !allocate(&gpu->prev,g.count) || !allocate(&gpu->curr,g.count) || !allocate(&gpu->next,g.count)
        || !allocate(&gpu->sx,g.nx) || !allocate(&gpu->sy,g.ny) || !allocate(&gpu->sz,g.nz)
        || !allocate(&gpu->low,max_face) || !allocate(&gpu->high,max_face)
        || !allocate(&gpu->maxima,gpu->measure_blocks*warps) || !allocate(&gpu->error,warps)
        || !transfer(gpu,gpu->curr,initial,g.count,cudaMemcpyHostToDevice) || !transfer(gpu,gpu->sx,sx,g.nx,cudaMemcpyHostToDevice)
        || !transfer(gpu,gpu->sy,sy,g.ny,cudaMemcpyHostToDevice) || !transfer(gpu,gpu->sz,sz,g.nz,cudaMemcpyHostToDevice)
        || !ok(cudaMemset(gpu->prev,0,g.count*sizeof(double)))
        || !ok(cudaMemset(gpu->next,0,g.count*sizeof(double))) || !ok(cudaDeviceSynchronize())) {
        gpu_destroy(gpu);
        return NULL;
    }
    return gpu;
}

static __device__ size_t face_index(Grid g, int axis, int i, int j) {
    if (axis == 0) return g.plane+(i+1)*g.row+j+1;
    if (axis == 1) return (i+1)*g.plane+g.row+j+1;
    return (i+1)*g.plane+(j+1)*g.row+1;
}

static __global__ void pack(Grid g, const double *u, int axis, int cols, int count,
                            size_t distance, double *low, double *high) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    size_t q=face_index(g,axis,t/cols,t%cols);
    low[t]=u[q];
    high[t]=u[q+distance];
}

static __global__ void unpack(Grid g, double *u, int axis, int cols, int count,
                              size_t stride, int length, const double *low, const double *high) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    size_t q=face_index(g,axis,t/cols,t%cols);
    if (low) u[q-stride]=low[t];
    if (high) u[q+length*stride]=high[t];
}

int gpu_pack(Gpu *gpu, int axis, double *low, double *high) {
    Grid g=gpu->g;
    int lengths[]={g.nx,g.ny,g.nz};
    size_t strides[]={g.plane,g.row,1};
    int cols=axis==2 ? g.ny : g.nz;
    int count=(axis==0 ? g.ny : g.nx)*cols;
    double start = wall_time();
    pack<<<(count+block_size-1)/block_size,block_size>>>(g,gpu->curr,axis,cols,count,
        (lengths[axis]-1)*strides[axis],gpu->low,gpu->high);
    return finish_kernel(start,gpu->timing.pack)
        && (!low || transfer(gpu,low,gpu->low,count,cudaMemcpyDeviceToHost))
        && (!high || transfer(gpu,high,gpu->high,count,cudaMemcpyDeviceToHost));
}

int gpu_unpack(Gpu *gpu, int axis, const double *low, const double *high) {
    Grid g=gpu->g;
    int lengths[]={g.nx,g.ny,g.nz};
    size_t strides[]={g.plane,g.row,1};
    int cols=axis==2 ? g.ny : g.nz;
    int count=(axis==0 ? g.ny : g.nx)*cols;
    if ((low && !transfer(gpu,gpu->low,low,count,cudaMemcpyHostToDevice)) || (high && !transfer(gpu,gpu->high,high,count,cudaMemcpyHostToDevice))) return 0;
    double start = wall_time();
    unpack<<<(count+block_size-1)/block_size,block_size>>>(g,gpu->curr,axis,cols,count,
        strides[axis],lengths[axis],low ? gpu->low : NULL,high ? gpu->high : NULL);
    return finish_kernel(start,gpu->timing.unpack);
}

static __global__ void update(Grid g, const double *prev, const double *curr, double *next,
                              int first, double ix, double iy, double iz, double tau2) {
    size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=g.interior) return;
    int k=t%g.nz, j=(t/g.nz)%g.ny, i=t/((size_t)g.ny*g.nz);
    size_t q=(i+1)*g.plane+(j+1)*g.row+k+1;
    double u=curr[q];
    double lap=(curr[q-g.plane]-2*u+curr[q+g.plane])*ix
              +(curr[q-g.row]-2*u+curr[q+g.row])*iy
              +(curr[q-1]-2*u+curr[q+1])*iz;
    next[q]=first ? u+0.5*tau2*lap : 2*u-prev[q]+tau2*lap;
}

static __device__ void store_warp_max(double value, double *out) {
    for (int offset=warp_size/2; offset>0; offset/=2)
        value = fmax(value,__shfl_down_sync(0xffffffffu,value,offset));
    if (threadIdx.x % warp_size == 0)
        out[blockIdx.x * warps + threadIdx.x / warp_size] = value;
}

static __global__ void measure(Grid g, const double *u, const double *sx,
                               const double *sy, const double *sz, double factor, double *maxima) {
    double value=0;
    for (size_t t=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
         t<g.interior; t+=(size_t)blockDim.x*gridDim.x) {
        int k=t%g.nz, j=(t/g.nz)%g.ny, i=t/((size_t)g.ny*g.nz);
        size_t q=(i+1)*g.plane+(j+1)*g.row+k+1;
        value=fmax(value,fabs(u[q]-sx[i]*sy[j]*sz[k]*factor));
    }
    store_warp_max(value,maxima);
}

static __global__ void finish_max(const double *maxima, int count, double *out) {
    double value=0;
    for (int i=threadIdx.x; i<count; i+=block_size) value=fmax(value,maxima[i]);
    store_warp_max(value,out);
}

int gpu_step(Gpu *gpu, int first, double ix, double iy, double iz,
             double tau2, double factor, double *error) {
    double start = wall_time();
    update<<<gpu->blocks,block_size>>>(gpu->g,gpu->prev,gpu->curr,gpu->next,first,ix,iy,iz,tau2);
    if (!finish_kernel(start,gpu->timing.update)) return 0;
    start = wall_time();
    measure<<<gpu->measure_blocks,block_size>>>(gpu->g,gpu->next,gpu->sx,gpu->sy,gpu->sz,factor,gpu->maxima);
    if (!ok(cudaGetLastError())) return 0;
    finish_max<<<1,block_size>>>(gpu->maxima,gpu->measure_blocks*warps,gpu->error);
    double maxima[warps];
    if (!finish_kernel(start,gpu->timing.error)
        || !transfer(gpu,maxima,gpu->error,warps,cudaMemcpyDeviceToHost)) return 0;
    *error = 0;
    for (int i=0; i<warps; i++) *error=fmax(*error,maxima[i]);
    double *tmp=gpu->prev; gpu->prev=gpu->curr; gpu->curr=gpu->next; gpu->next=tmp;
    return 1;
}

int gpu_read(Gpu *gpu, double *field) { return transfer(gpu,field,gpu->curr,gpu->g.count,cudaMemcpyDeviceToHost); }

GpuTiming gpu_timing(const Gpu *gpu) { return gpu->timing; }

void gpu_destroy(Gpu *gpu) {
    cudaFree(gpu->prev); cudaFree(gpu->curr); cudaFree(gpu->next);
    cudaFree(gpu->sx); cudaFree(gpu->sy); cudaFree(gpu->sz);
    cudaFree(gpu->low); cudaFree(gpu->high); cudaFree(gpu->maxima); cudaFree(gpu->error);
    delete gpu;
}
