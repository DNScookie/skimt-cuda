#ifndef TIMING_H
#define TIMING_H
#include <time.h>

static inline double wall_time(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec + 1e-9 * time.tv_nsec;
}
#endif
