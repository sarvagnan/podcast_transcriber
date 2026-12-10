CC ?= cc
CFLAGS = -O3 -march=native -std=c11 -Wall -Wextra

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  CFLAGS += -DUSE_ACCELERATE -DACCELERATE_NEW_LAPACK
  LDFLAGS = -framework Accelerate -lm
  METAL_LDFLAGS = -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework Accelerate -lm
  TARGETS = diarize diarize_metal
else
  LDFLAGS = -lm
  TARGETS = diarize
endif

all: $(TARGETS)

diarize: diarize.c
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

shaders.h: shaders.metal
	xxd -i $< > $@

metal.o: metal.m metal.h shaders.h
	$(CC) -O3 -Wall -Wextra -fobjc-arc -c metal.m -o $@

diarize_metal.o: diarize.c metal.h
	$(CC) $(CFLAGS) -DUSE_METAL -c diarize.c -o $@

diarize_metal: diarize_metal.o metal.o
	$(CC) diarize_metal.o metal.o -o $@ $(METAL_LDFLAGS)

portable: diarize.c
	$(CC) -O3 -march=native -std=c11 -Wall -Wextra $< -o diarize_portable -lm

clean:
	rm -f diarize diarize_metal diarize_portable diarize_metal.o metal.o shaders.h
