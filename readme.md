# vox

simple c11 + opencl 3.0 voiceover denoiser and audio cleaner built for older intel integrated gpus.

- clean background noise and stabilize voiceovers without needing a discrete nvidia gpu or python/pytorch.
- use both the cpu (avx2) and igpu (opencl 3.0) on low-power laptops instead of leaving the gpu idle.
- keep saved presets (`studioBroadcast`, `cleanNatural`, `softAmbient`) so audio cleanup stays repeatable.

## reference laptop
- haier bym45-21311 (linux mint 22.3)
- intel core i3-10110u (2c/4t, avx2) + intel uhd cml gt2 (23 active eus, opencl 3.0 neo 23.43)
- 8 gb dual-channel ddr4-2400 (`22.64 gb/s` opencl copy, `581.6 gflops` fp16 igpu, `235.0 gflops` fp32 cpu)

## measured benchmarks (47.36s 48 khz voiceover)
- official rust `deepFilter` (haier cpu, denoise only): `7,046 ms` (`6.7x rt`, `58.73 J`)
- `vox` native dfn3 cpu (`haier` 4t avx2): `1,268 ms` (`37.4x rt`, `5.6x` faster, `15.98 J`, `70.48 dB` parity, `0.00 ms` lag)
- `vox` native dfn3 hetero (`haier` opencl + avx2): `1,093 ms` (`43.3x rt`, `6.5x` faster, `14.10 J`)
- `vox` full end-to-end (`haier` dfn3 + `studioBroadcast`): `1,718 ms` (`27.6x rt`, `19.36 J`, `-16.02 lufs`, `-1.50 dbtp`)

## quick start
```bash
make all
./build/testPhase1
./build/onnx2dfw enc.onnx erb_dec.onnx df_dec.onnx models/deepFilterNet3.dfw
./build/vox inspect input.wav
./build/vox process input.wav output.wav --model models/deepFilterNet3.dfw --preset studioBroadcast
```
