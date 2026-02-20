# elastic_iso (CUDA + SDL2) — staggered grid

Minimal **2D elastic isotropic (λ, μ, ρ)**, **Virieux staggered velocity–stress**, **radius=4 (8th-order) staggered derivatives**.

Kernels (3):
1) body-force source injection (into `vx`/`vz`)
2) update velocity
3) update stress

No PML/free-surface. Close the window to exit.

## Build
```bash
sudo apt-get install -y libsdl2-dev
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
```

## Run (recommended)
```bash
./elastic_iso --nx 512 --nz 256 --nt 2000 --dx 10 --dz 10 --dt_auto \
  --sx 256 --sz 40 --f0 10 --forcez 1.0 \
  --vis --vis_every 2 --vis_gain 8 --field vz
```

Fields: `vz`, `vx`, `szz`, `sxx`, `sxz`.

Visualization is grayscale by default. Use `--vis_rgb` for the old diverging colors.
Use `--vis_scale S` to fix the scale (avoid auto-rescaling artifacts).


## CPML
Enabled by default with `--pml 16` on left/right/bottom (top has no PML).
Use `--pml 0` to disable.

## Example
```bash
./build/elastic_iso --nx 512 --nz 512 --nt 200000 --dx 5 --dz 5 --dt 0.001 \
  --sx 240 --sz 240 --f0 11 --forcez 1.1 \
  --pml 32 \
  --vis --vis_every 10 --vis_gain 1 --field vx
```
```
