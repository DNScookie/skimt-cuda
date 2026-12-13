CC = gcc
CFLAGS = -O3 -std=c99 -D_POSIX_C_SOURCE=200809L -Wno-unknown-pragmas

wave_serial: wave_serial.c timing.h
	$(CC) $(CFLAGS) $< -o $@ -lm
