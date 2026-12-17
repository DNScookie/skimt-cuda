#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "timing.h"
#include "gpu.h"

static void split(int n, int parts, int coordinate, int *start, int *length) {
    *length = n / parts + (coordinate < n % parts);
    *start = coordinate * (n / parts) + (coordinate < n % parts ? coordinate : n % parts);
}

static void check_gpu(int success, MPI_Comm comm) {
    if (!success) {
        fprintf(stderr, "CUDA: %s\n", gpu_error());
        MPI_Abort(comm, 2);
    }
}

typedef struct {
    double *send_low, *send_high, *recv_low, *recv_high;
    int count, low, high;
} Halo;

static int start_exchange(Gpu *gpu, Halo halo[3], MPI_Comm comm, MPI_Request requests[12],
                          double *post_time) {
    int pending = 0;
    for (int d = 0; d < 3; d++) {
        Halo h = halo[d];
        if (h.low == MPI_PROC_NULL && h.high == MPI_PROC_NULL) continue;
        check_gpu(gpu_pack(gpu, d, h.low == MPI_PROC_NULL ? NULL : h.send_low,
                                  h.high == MPI_PROC_NULL ? NULL : h.send_high), comm);
    }
    double start = wall_time();
    for (int d = 0; d < 3; d++) {
        Halo h = halo[d];
        if (h.high != MPI_PROC_NULL)
            MPI_Irecv(h.recv_high, h.count, MPI_DOUBLE, h.high, 2*d, comm, &requests[pending++]);
        if (h.low != MPI_PROC_NULL)
            MPI_Irecv(h.recv_low, h.count, MPI_DOUBLE, h.low, 2*d+1, comm, &requests[pending++]);
    }
    for (int d = 0; d < 3; d++) {
        Halo h = halo[d];
        if (h.low != MPI_PROC_NULL)
            MPI_Isend(h.send_low, h.count, MPI_DOUBLE, h.low, 2*d, comm, &requests[pending++]);
        if (h.high != MPI_PROC_NULL)
            MPI_Isend(h.send_high, h.count, MPI_DOUBLE, h.high, 2*d+1, comm, &requests[pending++]);
    }
    *post_time += wall_time() - start;
    return pending;
}

static void unpack_halos(Gpu *gpu, Halo halo[3], MPI_Comm comm) {
    for (int d = 0; d < 3; d++) {
        Halo h = halo[d];
        if (h.low == MPI_PROC_NULL && h.high == MPI_PROC_NULL) continue;
        check_gpu(gpu_unpack(gpu, d, h.low == MPI_PROC_NULL ? NULL : h.recv_low,
                                    h.high == MPI_PROC_NULL ? NULL : h.recv_high), comm);
    }
}

static void write_field(const char *path, double *u, int n, const int size[3],
                        const int start[3], MPI_Comm comm) {
    int rank, processes;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processes);
    int local_count = size[0] * size[1] * size[2];
    int data[6] = {start[0], start[1], start[2], size[0], size[1], size[2]};
    int *blocks = malloc(6 * processes * sizeof(int));
    int *counts = malloc(processes * sizeof(int));
    int *offsets = malloc(processes * sizeof(int));
    double *packed = malloc(local_count * sizeof(double));
    if (!blocks || !counts || !offsets || !packed) {
        fprintf(stderr, "Field allocation failed\n");
        MPI_Abort(comm, 2);
    }

    size_t row = size[2] + 2, plane = (size[1] + 2) * row;
    int index = 0;
    for (int i = 1; i <= size[0]; i++)
        for (int j = 1; j <= size[1]; j++)
            for (int k = 1; k <= size[2]; k++)
                packed[index++] = u[i * plane + j * row + k];

    MPI_Gather(data, 6, MPI_INT, blocks, 6, MPI_INT, 0, comm);
    int total = 0;
    if (rank == 0)
        for (int p = 0; p < processes; p++) {
            counts[p] = blocks[6 * p + 3] * blocks[6 * p + 4] * blocks[6 * p + 5];
            offsets[p] = total;
            total += counts[p];
        }
    double *gathered = (rank == 0) ? malloc(total * sizeof(double)) : NULL;
    if (rank == 0 && !gathered) {
        fprintf(stderr, "Field allocation failed\n");
        MPI_Abort(comm, 2);
    }
    MPI_Gatherv(packed, local_count, MPI_DOUBLE, gathered, counts, offsets, MPI_DOUBLE, 0, comm);

    if (rank == 0) {
        const size_t global_row = n, global_plane = (n + 1) * global_row;
        const size_t count = (n + 1) * global_plane;
        double *field = calloc(count, sizeof(double));
        if (!field) { fprintf(stderr, "Field allocation failed\n"); MPI_Abort(comm, 2); }
        for (int p = 0; p < processes; p++) {
            int *block = blocks + 6 * p;
            int index = offsets[p];
            for (int i = 0; i < block[3]; i++)
                for (int j = 0; j < block[4]; j++)
                    for (int k = 0; k < block[5]; k++)
                        field[(block[0] + i) * global_plane + (block[1] + j) * global_row + block[2] + k]
                            = gathered[index++];
        }
        FILE *f = fopen(path, "wb");
        if (!f) { perror(path); MPI_Abort(comm, 2); }
        int ok = fwrite(field, sizeof(double), count, f) == count;
        if (fclose(f) != 0) ok = 0;
        if (!ok) { fprintf(stderr, "Field write failed\n"); MPI_Abort(comm, 2); }
        free(field);
    }
    free(blocks), free(counts), free(offsets), free(packed), free(gathered);
}

int main(int argc, char **argv) {
    double started = wall_time();
    MPI_Init(&argc, &argv);
    int rank, processes, dims[3] = {0, 0, 0}, periods[3] = {0, 0, 1};
    int coordinates[3], neighbors[3][2], size[3], start[3];
    MPI_Comm comm;
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    MPI_Dims_create(processes, 3, dims);
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &comm);
    MPI_Comm_rank(comm, &rank);
    MPI_Cart_coords(comm, rank, 3, coordinates);

    const int n = atoi(argv[1]), steps = atoi(argv[2]);
    const double lx = atof(argv[3]), ly = atof(argv[4]);
    const double lz = atof(argv[5]), tau = atof(argv[6]);
    for (int d = 0; d < 3; d++) {
        split(d == 2 ? n : n - 1, dims[d], coordinates[d], &start[d], &size[d]);
        if (d < 2) start[d]++;
        MPI_Cart_shift(comm, d, 1, &neighbors[d][0], &neighbors[d][1]);
    }

    const size_t row = size[2] + 2, plane = (size[1] + 2) * row;
    const size_t count = (size[0] + 2) * plane;
    const double hx = lx / n, hy = ly / n, hz = lz / n;
    const double ix = 1 / (hx * hx), iy = 1 / (hy * hy), iz = 1 / (hz * hz);
    const double tau2 = tau * tau;
    const double pi = acos(-1.0);
    const double omega = pi * sqrt(1 / (lx * lx) + 1 / (ly * ly) + 4 / (lz * lz));
    int face = size[0] * size[1];
    if (size[0] * size[2] > face) face = size[0] * size[2];
    if (size[1] * size[2] > face) face = size[1] * size[2];

    double *field = calloc(count, sizeof(double));
    double *sx = malloc(size[0] * sizeof(double));
    double *sy = malloc(size[1] * sizeof(double));
    double *sz = malloc(size[2] * sizeof(double));
    double *errors = malloc((steps + 1) * sizeof(double));
    double *send_low = malloc(3 * (size_t)face * sizeof(double));
    double *send_high = malloc(3 * (size_t)face * sizeof(double));
    double *recv_low = malloc(3 * (size_t)face * sizeof(double));
    double *recv_high = malloc(3 * (size_t)face * sizeof(double));
    if (!field || !sx || !sy || !sz || !errors || !send_low || !send_high || !recv_low || !recv_high) {
        fprintf(stderr, "Memory allocation failed\n");
        MPI_Abort(comm, 1);
    }

    Halo halo[3];
    for (int d = 0; d < 3; d++) {
        size_t offset = (size_t)d * face;
        int rows = d == 0 ? size[1] : size[0];
        int columns = d == 2 ? size[1] : size[2];
        halo[d] = (Halo){send_low + offset, send_high + offset, recv_low + offset,
                         recv_high + offset, rows * columns, neighbors[d][0], neighbors[d][1]};
    }
    int overlap = getenv("WAVE_NO_OVERLAP") == NULL;

    for (int i = 0; i < size[0]; i++) sx[i] = sin(pi * (start[0] + i) / n);
    for (int j = 0; j < size[1]; j++) sy[j] = sin(pi * (start[1] + j) / n);
    for (int k = 0; k < size[2]; k++) sz[k] = sin(2 * pi * (start[2] + k) / n);
    for (int i = 1; i <= size[0]; i++)
        for (int j = 1; j <= size[1]; j++)
            for (int k = 1; k <= size[2]; k++)
                field[i * plane + j * row + k] = sx[i-1] * sy[j-1] * sz[k-1];

    MPI_Comm local;
    int device, local_processes;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &device);
    MPI_Comm_size(local, &local_processes);
    MPI_Comm_free(&local);
    int devices = gpu_count();
    if (devices < local_processes) {
        fprintf(stderr, "Need %d visible GPUs on the node, found %d (%s)\n",
                local_processes, devices, gpu_error());
        MPI_Abort(comm, 1);
    }
    Gpu *gpu = gpu_create(device, size, field, sx, sy, sz, face);
    check_gpu(gpu != NULL, comm);
    if (argc != 8) { free(field); field = NULL; }
    double maximum = 0, elapsed = 0;
    double init = 0, update_time = 0, error_time = 0, exchange_time = 0, reduce_time = 0;
    double post_time = 0, wait_time = 0, concurrent_time = 0;
    int concurrent_steps = 0;
    errors[0] = 0;
    MPI_Barrier(comm);
    double timer = MPI_Wtime();
    init = wall_time() - started;

    for (int step = 1; step <= steps; step++) {
        MPI_Request requests[12];
        int pending = start_exchange(gpu, halo, comm, requests, &post_time);
        if (overlap)
            check_gpu(gpu_start_interior(gpu, step == 1, ix, iy, iz, tau2), comm);

        double wait_start = wall_time(), concurrent = 0;
        if (overlap && pending) {
            int complete = 0, ready = 0;
            // Keep driving MPI progress on the host while the CUDA stream runs.
            do {
                MPI_Testall(pending, requests, &complete, MPI_STATUSES_IGNORE);
                check_gpu(gpu_interior_ready(gpu, &ready), comm);
                if (!complete && !ready) concurrent = wall_time() - wait_start;
            } while (!complete && !ready);
        }
        MPI_Waitall(pending, requests, MPI_STATUSES_IGNORE);
        wait_time += wall_time() - wait_start;
        concurrent_time += concurrent;
        if (concurrent > 0) concurrent_steps++;

        if (!overlap)
            check_gpu(gpu_start_interior(gpu, step == 1, ix, iy, iz, tau2), comm);
        check_gpu(gpu_finish_interior(gpu), comm);
        unpack_halos(gpu, halo, comm);
        check_gpu(gpu_update_boundary(gpu, step == 1, ix, iy, iz, tau2), comm);
        double error, factor = cos(omega * step * tau);
        check_gpu(gpu_measure(gpu, factor, &error), comm);
        errors[step] = error;
    }

    double local_time = MPI_Wtime() - timer;
    double arrival_start = wall_time();
    MPI_Barrier(comm);
    double arrival = wall_time() - arrival_start, max_arrival;
    double reduction_start = wall_time();
    if (rank == 0)
        MPI_Reduce(MPI_IN_PLACE, errors, steps + 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    else
        MPI_Reduce(errors, NULL, steps + 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    reduce_time += wall_time() - reduction_start;
    if (rank == 0)
        for (int step = 1; step <= steps; step++)
            if (errors[step] > maximum) maximum = errors[step];
    MPI_Reduce(&arrival, &max_arrival, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&local_time, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (field) {
        check_gpu(gpu_read(gpu, field), comm);
        write_field(argv[7], field, n, size, start, comm);
    }

    double pack = 0, unpack = 0, h2d = 0, d2h = 0;
    GpuTiming timing = gpu_timing(gpu);
    update_time = timing.update;
    error_time = timing.error;
    pack = timing.pack; unpack = timing.unpack; h2d = timing.h2d; d2h = timing.d2h;
    unsigned long long bytes[3] = {timing.bytes, timing.free_before, timing.total_memory};
    unsigned long long max_bytes[3];
    MPI_Reduce(bytes, max_bytes, 3, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, comm);
    exchange_time = post_time + wait_time;
    double overlap_local[6] = {post_time, wait_time, concurrent_time, concurrent_steps,
                               timing.interior, timing.boundary}, overlap_max[6];
    MPI_Reduce(overlap_local, overlap_max, 6, MPI_DOUBLE, MPI_MAX, 0, comm);
    int nodes, leader = device == 0;
    MPI_Reduce(&leader, &nodes, 1, MPI_INT, MPI_SUM, 0, comm);
    double phase[10] = {init, update_time, error_time, exchange_time, reduce_time, pack, unpack, h2d, d2h, 0}, max_phase[10];
    double shutdown_started = wall_time();
    gpu_destroy(gpu);
    free(field), free(sx), free(sy), free(sz);
    free(send_low), free(send_high), free(recv_low), free(recv_high);
    phase[9] = wall_time() - shutdown_started;
    MPI_Reduce(phase, max_phase, 10, MPI_DOUBLE, MPI_MAX, 0, comm);
    double finalize_started = wall_time();
    MPI_Comm_free(&comm);
    MPI_Finalize();
    double finalize = wall_time() - finalize_started;
    double total = wall_time() - started;
    if (rank == 0) {
        printf("{\n");
        printf("  \"n\": %d,\n",              n);
        printf("  \"steps\": %d,\n",          steps);
        printf("  \"processes\": %d,\n",      processes);
        printf("  \"dims\": [%d, %d, %d],\n", dims[0], dims[1], dims[2]);
        printf("  \"lx\": %.17g,\n",          lx);
        printf("  \"ly\": %.17g,\n",          ly);
        printf("  \"lz\": %.17g,\n",          lz);
        printf("  \"tau\": %.17g,\n",         tau);
        printf("  \"total\": %.9f,\n", total);
        printf("  \"finalize_mpi\": %.9f,\n", finalize);
        printf("  \"arrival_wait\": %.9f,\n", max_arrival);
        printf("  \"time\": %.9f,\n",         elapsed);
        printf("  \"error_final\": %.17g,\n", errors[steps]);
        printf("  \"error_max\": %.17g,\n",   maximum);
        printf("  \"nodes\": %d,\n", nodes);
        printf("  \"overlap_enabled\": %s,\n", overlap ? "true" : "false");
        printf("  \"overlap\": {\"post\": %.9f, \"wait\": %.9f, \"concurrent\": %.9f, \"steps\": %.0f, \"interior\": %.9f, \"boundary\": %.9f},\n",
               overlap_max[0], overlap_max[1], overlap_max[2], overlap_max[3], overlap_max[4], overlap_max[5]);
        printf("  \"gpu_memory\": [%llu, %llu, %llu],\n", max_bytes[0], max_bytes[1], max_bytes[2]);
        printf("  \"profile\": {\"init\": %.9f, \"update\": %.9f, \"error\": %.9f, \"exchange\": %.9f, \"reduce\": %.9f, \"pack\": %.9f, \"unpack\": %.9f, \"h2d\": %.9f, \"d2h\": %.9f, \"finish\": %.9f},\n", max_phase[0], max_phase[1], max_phase[2], max_phase[3], max_phase[4], max_phase[5], max_phase[6], max_phase[7], max_phase[8], max_phase[9]);
        printf("  \"errors\": [");
        for (int s = 0; s <= steps; s++) printf("%s%.17g", s ? "," : "", errors[s]);
        printf("]\n}\n");
    }

    free(errors);
    return 0;
}
