#ifndef GPU_H
#define GPU_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Gpu Gpu;
typedef struct {
    double pack, unpack, update, error, h2d, d2h, interior, boundary;
    size_t bytes, free_before, total_memory;
} GpuTiming;
GpuTiming gpu_timing(const Gpu *gpu);
const char *gpu_error(void);
int gpu_count(void);
Gpu *gpu_create(int device, const int size[3], const double *initial,
                const double *sx, const double *sy, const double *sz, int max_face);
int gpu_pack(Gpu *gpu, int axis, double *low, double *high);
int gpu_unpack(Gpu *gpu, int axis, const double *low, const double *high);
int gpu_start_interior(Gpu *gpu, int first, double ix, double iy, double iz, double tau2);
int gpu_interior_ready(Gpu *gpu, int *ready);
int gpu_finish_interior(Gpu *gpu);
int gpu_update_boundary(Gpu *gpu, int first, double ix, double iy, double iz, double tau2);
int gpu_measure(Gpu *gpu, double factor, double *error);
int gpu_read(Gpu *gpu, double *field);
void gpu_destroy(Gpu *gpu);

#ifdef __cplusplus
}
#endif
#endif
