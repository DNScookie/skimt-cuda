ARCH = sm_60
HOST_COMP = mpicc
CC = $(HOST_COMP)
CPU_COMP = gcc
CUDA = /usr/local/cuda-10.2
NVCC = $(CUDA)/bin/nvcc
CFLAGS = -O3 -std=c99 -D_POSIX_C_SOURCE=200809L -mcpu=power8 -Wall -Wextra

.PHONY: all clean
all: wave_serial wave_omp wave_mpi wave_hybrid wave_cuda

wave_serial: wave_serial.c timing.h
	$(CPU_COMP) $(CFLAGS) -Wno-unknown-pragmas $< -o $@ -lm

wave_omp: wave_serial.c timing.h
	$(CPU_COMP) $(CFLAGS) -fopenmp $< -o $@ -lm

wave_hybrid: wave_hybrid.c timing.h
	$(CC) $(CFLAGS) -fopenmp $< -o $@ -lm

wave_mpi: wave_mpi.c timing.h
	$(CC) $(CFLAGS) $< -o $@ -lm

wave.o: wave.c gpu.h timing.h
	$(CC) $(CFLAGS) -c $< -o $@

gpu.o: gpu.cu gpu.h timing.h
	$(NVCC) -O3 -arch=$(ARCH) -ccbin=$(HOST_COMP) --fmad=false -c $< -o $@

wave_cuda: wave.o gpu.o
	$(CC) $^ -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart -lstdc++ -lm -o $@

clean:
	rm -f wave_serial wave_omp wave_mpi wave_hybrid wave_cuda wave.o gpu.o
