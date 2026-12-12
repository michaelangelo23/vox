cc = gcc
cFlags = -std=c11 -O3 -mavx2 -mfma -pthread -Wall -Wextra -Iinclude
ldLibs = -ldl -lm -pthread

coreSrc = src/wavIo.c src/channelHealth.c src/presets.c src/stft960.c src/clRuntime.c src/masterDsp.c src/dfn3.c

.PHONY: all test clean

all: build/vox build/onnx2dfw build/testPhase1 build/testDfn3Parity

build:
	mkdir -p build

build/vox: $(coreSrc) src/main.c | build
	$(cc) $(cFlags) $(coreSrc) src/main.c -o $@ $(ldLibs)

build/onnx2dfw: tools/onnx2dfw.c | build
	$(cc) -std=c11 -O3 -Wall -Wextra tools/onnx2dfw.c -o $@

build/testPhase1: $(coreSrc) tests/testPhase1.c | build
	$(cc) $(cFlags) $(coreSrc) tests/testPhase1.c -o $@ $(ldLibs)

build/testDfn3Parity: src/wavIo.c tests/testDfn3Parity.c | build
	$(cc) -std=c11 -O3 -Wall -Wextra -Iinclude src/wavIo.c tests/testDfn3Parity.c -o $@ -lm

test: build/testPhase1
	./build/testPhase1

clean:
	rm -rf build
