#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "timing.h"
#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char **argv) {
    double started = wall_time();
    const int n = atoi(argv[1]), steps = atoi(argv[2]);
    const double lx = atof(argv[3]), ly = atof(argv[4]);
    const double lz = atof(argv[5]), tau = atof(argv[6]);

    const size_t side = n + 1, row = n;
    const size_t plane = side * row, count = side * plane;

    const double hx = lx / n, hy = ly / n, hz = lz / n;
    const double ix = 1 / (hx * hx), iy = 1 / (hy * hy), iz = 1 / (hz * hz);
    const double tau2 = tau * tau;
    const double pi = acos(-1.0);
    const double omega = pi * sqrt(1 / (lx * lx) + 1 / (ly * ly) + 4 / (lz * lz));

    double *a = malloc(count * sizeof(double));
    double *b = malloc(count * sizeof(double));
    double *c = malloc(count * sizeof(double));
    double *sx = malloc(side * sizeof(double));
    double *sy = malloc(side * sizeof(double));
    double *sz = malloc(row * sizeof(double));
    double *errors = malloc((steps + 1) * sizeof(double));
    if (!a || !b || !c || !sx || !sy || !sz || !errors) {
        fprintf(stderr, "Memory allocation failed\n");
        free(a), free(b), free(c), free(sx), free(sy), free(sz), free(errors);
        return 1;
    }

    for (int i = 0; i <= n; i++) sx[i] = sy[i] = (i == 0 || i == n) ? 0 : sin(pi * i / n);
    for (int k = 0; k < n; k++) sz[k] = sin(2 * pi * k / n);

    double *prev = a, *curr = b, *next = c;
    double error = 0, maximum = 0, factor = 1, start = 0, elapsed = 0;
    int threads = 1;
    double init = 0, update = 0, measure = 0, phase_start = 0;
    errors[0] = 0;

#ifdef _OPENMP
    omp_set_dynamic(0);
#endif
#pragma omp parallel shared(prev,curr,next,error,maximum,factor,start,elapsed,threads)
    {
#pragma omp single
        {
#ifdef _OPENMP
            threads = omp_get_num_threads();
#endif
        }

#pragma omp for collapse(2) schedule(static)
        for (int i = 0; i <= n; i++)
            for (int j = 0; j <= n; j++)
                for (int k = 0; k < n; k++) {
                    size_t q = i * plane + j * row + k;
                    prev[q] = 0; curr[q] = sx[i] * sy[j] * sz[k]; next[q] = 0;
                }

#pragma omp master
        { start = wall_time(); init = start - started; }
#pragma omp barrier

        for (int step = 1; step <= steps; step++) {
#pragma omp master
            phase_start = wall_time();
#pragma omp for collapse(2) schedule(static)
            for (int i = 1; i < n; i++)
                for (int j = 1; j < n; j++)
                    for (int k = 0; k < n; k++) {
                        size_t q = i * plane + j * row + k;
                        size_t km = (k == 0)        ? q + n - 1 : q - 1;
                        size_t kp = (k == n - 1)    ? q - n + 1 : q + 1;
                        double u = curr[q];
                        double lap = (curr[q-plane] - 2 * u + curr[q+plane]) * ix
                                   + (curr[q-row]   - 2 * u + curr[q+row])   * iy
                                   + (curr[km]      - 2 * u + curr[kp])      * iz;
                        next[q] = (step == 1) ? u + 0.5 * tau2 * lap
                                              : 2 * u - prev[q] + tau2 * lap;
                    }

#pragma omp single
            { update += wall_time()-phase_start; phase_start=wall_time(); error = 0; factor = cos(omega * step * tau); }
#pragma omp for collapse(2) schedule(static) reduction(max:error)
            for (int i = 1; i < n; i++)
                for (int j = 1; j < n; j++)
                    for (int k = 0; k < n; k++) {
                        size_t q = i * plane + j * row + k;
                        double d = fabs(next[q] - sx[i] * sy[j] * sz[k] * factor);
                        if (d > error) error = d;
                    }

#pragma omp single
            {
                measure += wall_time()-phase_start;
                errors[step] = error;
                if (error > maximum) maximum = error;

                double *tmp = prev; prev = curr; curr = next; next = tmp;
            }
        }

#pragma omp master
        elapsed = wall_time() - start;
    }

    if (argc == 8) {
        FILE *f = fopen(argv[7], "wb");
        if (!f) { perror(argv[7]); return 2; }
        int ok = fwrite(curr, sizeof(double), count, f) == count;
        if (fclose(f) != 0) ok = 0;
        if (!ok) { fprintf(stderr, "Field write failed\n"); return 2; }
    }

    double finish_started = wall_time();
    free(a), free(b), free(c), free(sx), free(sy), free(sz);
    double finish = wall_time()-finish_started;

    printf("{\n");
    printf("  \"n\": %d,\n",              n);
    printf("  \"steps\": %d,\n",          steps);
    printf("  \"threads\": %d,\n",        threads);
    printf("  \"lx\": %.17g,\n",          lx);
    printf("  \"ly\": %.17g,\n",          ly);
    printf("  \"lz\": %.17g,\n",          lz);
    printf("  \"tau\": %.17g,\n",         tau);
    printf("  \"total\": %.9f,\n", wall_time()-started);
    printf("  \"time\": %.9f,\n",         elapsed);
    printf("  \"error_final\": %.17g,\n", errors[steps]);
    printf("  \"error_max\": %.17g,\n",   maximum);
    printf("  \"bytes_fields\": %zu,\n",  3 * count * sizeof(double));
        printf("  \"profile\": {\"init\": %.9f, \"update\": %.9f, \"error\": %.9f, \"finish\": %.9f},\n", init, update, measure, finish);
    printf("  \"errors\": [");
    for (int s = 0; s <= steps; s++) printf("%s%.17g", s ? "," : "", errors[s]);
    printf("]\n}\n");

    free(errors);
    return 0;
}
