#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "timing.h"
#include <omp.h>

static void split(int n, int parts, int coordinate, int *start, int *length) {
    *length = n / parts + (coordinate < n % parts);
    *start = coordinate * (n / parts) + (coordinate < n % parts ? coordinate : n % parts);
}

static void exchange(double *u, const int size[3], int neighbors[3][2], MPI_Comm comm,
                     double *send_low, double *send_high, double *recv_low, double *recv_high,
                     double *pack, double *communication, double *unpack) {
    const size_t row = size[2] + 2, plane = (size[1] + 2) * row;
    const size_t stride[3] = {plane, row, 1};

    for (int d = 0; d < 3; d++) {
        int rows = (d == 0) ? size[1] : size[0];
        int columns = (d == 2) ? size[1] : size[2];
        int count = rows * columns;

        double started = wall_time();
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++) {
                size_t q = (d == 0) ? plane + (i + 1) * row + j + 1
                         : (d == 1) ? (i + 1) * plane + row + j + 1
                                    : (i + 1) * plane + (j + 1) * row + 1;
                send_low[i * columns + j] = u[q];
                send_high[i * columns + j] = u[q + (size[d] - 1) * stride[d]];
            }

        *pack += wall_time() - started;
        started = wall_time();
        MPI_Sendrecv(send_low, count, MPI_DOUBLE, neighbors[d][0], 2 * d,
                     recv_high, count, MPI_DOUBLE, neighbors[d][1], 2 * d,
                     comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(send_high, count, MPI_DOUBLE, neighbors[d][1], 2 * d + 1,
                     recv_low, count, MPI_DOUBLE, neighbors[d][0], 2 * d + 1,
                     comm, MPI_STATUS_IGNORE);

        *communication += wall_time() - started;
        started = wall_time();
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++) {
                size_t q = (d == 0) ? plane + (i + 1) * row + j + 1
                         : (d == 1) ? (i + 1) * plane + row + j + 1
                                    : (i + 1) * plane + (j + 1) * row + 1;
                if (neighbors[d][0] != MPI_PROC_NULL)
                    u[q - stride[d]] = recv_low[i * columns + j];
                if (neighbors[d][1] != MPI_PROC_NULL)
                    u[q + size[d] * stride[d]] = recv_high[i * columns + j];
            }
        *unpack += wall_time() - started;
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
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "MPI_THREAD_FUNNELED is unavailable\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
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

    double *a = malloc(count * sizeof(double));
    double *b = malloc(count * sizeof(double));
    double *c = malloc(count * sizeof(double));
    double *sx = malloc(size[0] * sizeof(double));
    double *sy = malloc(size[1] * sizeof(double));
    double *sz = malloc(size[2] * sizeof(double));
    double *errors = malloc((steps + 1) * sizeof(double));
    double *send_low = malloc(face * sizeof(double));
    double *send_high = malloc(face * sizeof(double));
    double *recv_low = malloc(face * sizeof(double));
    double *recv_high = malloc(face * sizeof(double));
    if (!a || !b || !c || !sx || !sy || !sz || !errors || !send_low || !send_high || !recv_low || !recv_high) {
        fprintf(stderr, "Memory allocation failed\n");
        MPI_Abort(comm, 1);
    }

    for (int i = 0; i < size[0]; i++) sx[i] = sin(pi * (start[0] + i) / n);
    for (int j = 0; j < size[1]; j++) sy[j] = sin(pi * (start[1] + j) / n);
    for (int k = 0; k < size[2]; k++) sz[k] = sin(2 * pi * (start[2] + k) / n);
    double *prev = a, *curr = b, *next = c;
    double maximum = 0, elapsed = 0;
    double error = 0, factor = 0, timer = 0, local_time = 0;
    int threads = 1, min_threads, max_threads;
    double init = 0, update_time = 0, error_time = 0, exchange_time = 0, reduce_time = 0;
    double phase_start = 0, pack = 0, unpack = 0;
    errors[0] = 0;

    omp_set_dynamic(0);
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (size_t q = 0; q < count; q++) a[q] = b[q] = c[q] = 0;

#pragma omp for collapse(2) schedule(static)
        for (int i = 1; i <= size[0]; i++)
            for (int j = 1; j <= size[1]; j++)
                for (int k = 1; k <= size[2]; k++)
                    b[i * plane + j * row + k] = sx[i-1] * sy[j-1] * sz[k-1];

#pragma omp master
        {
            threads = omp_get_num_threads();
            MPI_Barrier(comm);
            timer = MPI_Wtime();
            init = wall_time() - started;
        }

        for (int step = 1; step <= steps; step++) {
#pragma omp master
            {
                error = 0;
                factor = cos(omega * step * tau);
                exchange(curr, size, neighbors, comm, send_low, send_high, recv_low, recv_high, &pack, &exchange_time, &unpack);
                phase_start = wall_time();
            }
#pragma omp barrier
#pragma omp for collapse(2) schedule(static)
            for (int i = 1; i <= size[0]; i++)
                for (int j = 1; j <= size[1]; j++)
                    for (int k = 1; k <= size[2]; k++) {
                        size_t q = i * plane + j * row + k;
                        double u = curr[q];
                        double lap = (curr[q-plane] - 2 * u + curr[q+plane]) * ix
                                   + (curr[q-row]   - 2 * u + curr[q+row])   * iy
                                   + (curr[q-1]     - 2 * u + curr[q+1])     * iz;
                        next[q] = (step == 1) ? u + 0.5 * tau2 * lap
                                              : 2 * u - prev[q] + tau2 * lap;
                    }

#pragma omp master
            {
                update_time += wall_time() - phase_start;
                phase_start = wall_time();
            }
#pragma omp for collapse(2) schedule(static) reduction(max:error)
            for (int i = 1; i <= size[0]; i++)
                for (int j = 1; j <= size[1]; j++)
                    for (int k = 1; k <= size[2]; k++) {
                        size_t q = i * plane + j * row + k;
                        double d = fabs(next[q] - sx[i-1] * sy[j-1] * sz[k-1] * factor);
                        if (d > error) error = d;
                    }
#pragma omp master
            {
                error_time += wall_time() - phase_start;
                errors[step] = error;
                double *tmp = prev; prev = curr; curr = next; next = tmp;
            }
        }
#pragma omp master
        local_time = MPI_Wtime() - timer;
    }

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
    MPI_Reduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, 0, comm);
    MPI_Reduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, 0, comm);
    if (argc == 8) write_field(argv[7], curr, n, size, start, comm);

    double h2d = 0, d2h = 0;
    double phase[10] = {init, update_time, error_time, exchange_time, reduce_time, pack, unpack, h2d, d2h, 0}, max_phase[10];
    double shutdown_started = wall_time();
    free(a), free(b), free(c), free(sx), free(sy), free(sz);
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
        printf("  \"threads_min\": %d,\n",    min_threads);
        printf("  \"threads_max\": %d,\n",    max_threads);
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
        printf("  \"profile\": {\"init\": %.9f, \"update\": %.9f, \"error\": %.9f, \"exchange\": %.9f, \"reduce\": %.9f, \"pack\": %.9f, \"unpack\": %.9f, \"h2d\": %.9f, \"d2h\": %.9f, \"finish\": %.9f},\n", max_phase[0], max_phase[1], max_phase[2], max_phase[3], max_phase[4], max_phase[5], max_phase[6], max_phase[7], max_phase[8], max_phase[9]);
        printf("  \"errors\": [");
        for (int s = 0; s <= steps; s++) printf("%s%.17g", s ? "," : "", errors[s]);
        printf("]\n}\n");
    }

    free(errors);
    return 0;
}
