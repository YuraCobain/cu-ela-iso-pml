#include <SDL2/SDL.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static inline void cuda_check(cudaError_t e, const char *what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

struct Args {
  int nx = 512, nz = 256, nt = 2000;
  float dx = 10.f, dz = 10.f, dt = 0.0002f;
  bool dt_auto = true;

  int sx = 256,
      sz = 40; // in center grid indices (same used for vx/vz injection)
  float f0 = 10.f, t0 = 0.1f;

  float forcex = 0.f;
  float forcez = 1.f;

  bool vis = false;
  int vis_every = 2;
  float vis_gain = 8.f;
  float vis_scale = 0.f; // fixed scale if >0
  bool vis_grayscale = true;
  std::string field = "vz"; // vz|vx|szz|sxx|sxz

  int pml = 16;           // CPML thickness (0=off)
  float pml_R = 1e-8f;    // target reflection
  int pml_m = 3;          // grading power
  float pml_kappa = 1.0f; // kappa_max
};

static Args parse(int argc, char **argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i];
    auto need = [&](const char *name) {
      if (i + 1 >= argc)
        throw std::runtime_error(std::string("Missing value for ") + name);
      return std::string(argv[++i]);
    };
    if (k == "--nx")
      a.nx = std::stoi(need("--nx"));
    else if (k == "--nz")
      a.nz = std::stoi(need("--nz"));
    else if (k == "--nt")
      a.nt = std::stoi(need("--nt"));
    else if (k == "--dx")
      a.dx = std::stof(need("--dx"));
    else if (k == "--dz")
      a.dz = std::stof(need("--dz"));
    else if (k == "--dt")
      a.dt = std::stof(need("--dt"));
    else if (k == "--dt_auto")
      a.dt_auto = true;
    else if (k == "--no_dt_auto")
      a.dt_auto = false;

    else if (k == "--sx")
      a.sx = std::stoi(need("--sx"));
    else if (k == "--sz")
      a.sz = std::stoi(need("--sz"));
    else if (k == "--f0")
      a.f0 = std::stof(need("--f0"));
    else if (k == "--t0")
      a.t0 = std::stof(need("--t0"));
    else if (k == "--forcex")
      a.forcex = std::stof(need("--forcex"));
    else if (k == "--forcez")
      a.forcez = std::stof(need("--forcez"));

    else if (k == "--vis")
      a.vis = true;
    else if (k == "--vis_every")
      a.vis_every = std::stoi(need("--vis_every"));
    else if (k == "--vis_gain")
      a.vis_gain = std::stof(need("--vis_gain"));
    else if (k == "--vis_scale")
      a.vis_scale = std::stof(need("--vis_scale"));
    else if (k == "--vis_rgb")
      a.vis_grayscale = false;
    else if (k == "--field")
      a.field = need("--field");
    else if (k == "--pml")
      a.pml = std::stoi(need("--pml"));
    else if (k == "--pml_R")
      a.pml_R = std::stof(need("--pml_R"));
    else if (k == "--pml_m")
      a.pml_m = std::stoi(need("--pml_m"));
    else if (k == "--pml_kappa")
      a.pml_kappa = std::stof(need("--pml_kappa"));

    else if (k == "--help" || k == "-h") {
      std::cout << "elastic_iso (CUDA+SDL2): 2D isotropic elastic, staggered "
                   "Virieux, radius-4\n"
                   "  --nx N --nz N --nt N\n"
                   "  --dx X --dz Z [--dt DT | --dt_auto | --no_dt_auto]\n"
                   "  --sx IX --sz IZ --f0 Hz [--t0 s]\n"
                   "  --forcex Ax --forcez Az\n"
                   "  --vis --vis_every N --vis_gain G --vis_scale S --vis_rgb "
                   "--field vz|vx|szz|sxx|sxz\n";
      std::exit(0);
    }
  }
  if (a.vis_every < 1)
    a.vis_every = 1;
  return a;
}

static inline float ricker(float t, float f0, float t0) {
  float x = (float)M_PI * f0 * (t - t0);
  float x2 = x * x;
  return (1.0f - 2.0f * x2) * std::exp(-x2);
}

// ------------ SDL visualizer (grayscale default) ------------
struct SdlVis {
  SDL_Window *win = nullptr;
  SDL_Renderer *ren = nullptr;
  SDL_Texture *tex = nullptr;
  int w = 0, h = 0;
  std::vector<uint32_t> pix;
  bool ok = false;
  float running_scale = 0.f;

  void init(int nx, int nz) {
    w = nx;
    h = nz;
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
      std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
      return;
    }
    SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "1");

    int max_w = 1280, max_h = 720;
    float ar = (h > 0) ? (float)w / (float)h : 1.0f;
    int ww = w, hh = h;
    if (ww > max_w) {
      ww = max_w;
      hh = (int)std::lround(ww / ar);
    }
    if (hh > max_h) {
      hh = max_h;
      ww = (int)std::lround(hh * ar);
    }
    ww = std::max(240, ww);
    hh = std::max(240, hh);

    win = SDL_CreateWindow(
        "elastic_iso staggered (close to exit)", SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED, ww, hh,
        SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
    if (!win) {
      std::fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError());
      return;
    }

    ren = SDL_CreateRenderer(
        win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!ren) {
      std::fprintf(stderr, "SDL_CreateRenderer: %s\n", SDL_GetError());
      return;
    }

    tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_ARGB8888,
                            SDL_TEXTUREACCESS_STREAMING, w, h);
    if (!tex) {
      std::fprintf(stderr, "SDL_CreateTexture: %s\n", SDL_GetError());
      return;
    }

    pix.resize((size_t)w * (size_t)h);
    ok = true;
  }

  void draw(const float *f, float gain, float fixed_scale, bool grayscale,
            int sx, int sz) {
    if (!ok)
      return;

    float maxabs = 0.f;
    if (fixed_scale > 0.f) {
      maxabs = fixed_scale;
    } else {
      for (int ii = 0; ii < w * h; ++ii) {
        float v = f[ii];
        if (!std::isfinite(v))
          continue;
        maxabs = std::max(maxabs, std::fabs(v));
      }
      if (running_scale <= 0.f)
        running_scale = maxabs;
      running_scale = 0.90f * running_scale + 0.10f * maxabs;
      maxabs = running_scale;
    }
    float denom = (maxabs > 1e-20f) ? maxabs : 1e-20f;

    for (int kk = 0; kk < h; ++kk)
      for (int ii = 0; ii < w; ++ii) {
        float vv = f[kk * w + ii];
        if (!std::isfinite(vv)) {
          pix[(size_t)kk * w + ii] = 0xFFFF0000u;
          continue;
        }
        float v = (vv / denom) * gain;
        v = std::max(-1.f, std::min(1.f, v));

        if (grayscale) {
          int g8 = (int)lrintf((v * 0.5f + 0.5f) * 255.f);
          g8 = (g8 < 0) ? 0 : ((g8 > 255) ? 255 : g8);
          uint8_t c = (uint8_t)g8;
          pix[(size_t)kk * w + ii] = 0xFF000000u | (c << 16) | (c << 8) | c;
        } else {
          uint8_t c = (uint8_t)lrintf((0.5f + 0.5f * std::fabs(v)) * 255.f);
          uint8_t r = 0, g = 0, b = 0;
          if (v >= 0.f)
            g = c;
          else
            b = c;
          pix[(size_t)kk * w + ii] = 0xFF000000u | (r << 16) | (g << 8) | b;
        }
      }

    if (sx >= 0 && sx < w && sz >= 0 && sz < h) {
      for (int d = -6; d <= 6; ++d) {
        int ix = sx + d, kz = sz;
        if (ix >= 0 && ix < w)
          pix[(size_t)kz * w + ix] = 0xFFFFFF00u;
        int iz = sz + d, kx = sx;
        if (iz >= 0 && iz < h)
          pix[(size_t)iz * w + kx] = 0xFFFFFF00u;
      }
    }

    SDL_UpdateTexture(tex, nullptr, pix.data(), w * (int)sizeof(uint32_t));
    SDL_RenderClear(ren);
    SDL_RenderCopy(ren, tex, nullptr, nullptr);
    SDL_RenderPresent(ren);

    SDL_Event e;
    while (SDL_PollEvent(&e))
      if (e.type == SDL_QUIT)
        std::exit(0);
  }

  void wait_close() {
    if (!ok)
      return;
    std::puts("Simulation finished. Close the window to exit.");
    bool run = true;
    while (run) {
      SDL_Event e;
      while (SDL_PollEvent(&e))
        if (e.type == SDL_QUIT)
          run = false;
      SDL_Delay(10);
    }
  }

  void shutdown() {
    if (tex)
      SDL_DestroyTexture(tex);
    if (ren)
      SDL_DestroyRenderer(ren);
    if (win)
      SDL_DestroyWindow(win);
    SDL_Quit();
  }
};

// ---------------- indexing ----------------
__host__ __device__ __forceinline__ int id_c(int i, int k, int nx) {
  return k * nx + i;
}
__host__ __device__ __forceinline__ int id_vx(int i, int k, int nx1) {
  return k * nx1 + i;
} // (nx+1)*nz
__host__ __device__ __forceinline__ int id_vz(int i, int k, int nx) {
  return k * nx + i;
} // nx*(nz+1)
__host__ __device__ __forceinline__ int id_xz(int i, int k, int nx1) {
  return k * nx1 + i;
} // (nx+1)*(nz+1)

// radius-4 staggered derivative: sum_{m=0..3} a[m]*(f_{j+m+1} - f_{j-m}) / d
__device__ __forceinline__ float d_stag_r4(float f_p0, float f_m0, float f_p1,
                                           float f_m1, float f_p2, float f_m2,
                                           float f_p3, float f_m3,
                                           float inv_d) {
  const float a0 = 1225.0f / 1024.0f;
  const float a1 = -245.0f / 3072.0f;
  const float a2 = 49.0f / 5120.0f;
  const float a3 = -5.0f / 7168.0f;
  return (a0 * (f_p0 - f_m0) + a1 * (f_p1 - f_m1) + a2 * (f_p2 - f_m2) +
          a3 * (f_p3 - f_m3)) *
         inv_d;
}

// ---------------- CPML helpers ----------------
__device__ __forceinline__ float cpml_apply(float d_raw, float *psi, float a,
                                            float b, float kappa_inv) {
  float p = *psi;
  p = b * p + a * d_raw;
  *psi = p;
  return kappa_inv * d_raw + p;
}
// Kernel 1: body forces (vx/vz)
__global__ void k_inject_body_force(float *__restrict__ vx,
                                    float *__restrict__ vz,
                                    const float *__restrict__ invrho_vx,
                                    const float *__restrict__ invrho_vz, int nx,
                                    int nz, int sx, int sz, float fx_dt,
                                    float fz_dt) {
  // 9x9 gaussian around source, mapped to both grids
  int tx = threadIdx.x, ty = threadIdx.y;
  int i = sx + (tx - 4);
  int k = sz + (ty - 4);

  // vx point indices (0..nx, 0..nz-1)
  if (i >= 0 && i <= nx && k >= 0 && k < nz) {
    float dx = (float)(tx - 4), dz = (float)(ty - 4);
    float r2 = dx * dx + dz * dz;
    float w = __expf(-0.5f * r2 / (2.0f * 2.0f));
    int p = id_vx(i, k, nx + 1);
    vx[p] += fx_dt * invrho_vx[p] * w;
  }

  // vz point indices (0..nx-1, 0..nz)
  if (i >= 0 && i < nx && k >= 0 && k <= nz) {
    float dx = (float)(tx - 4), dz = (float)(ty - 4);
    float r2 = dx * dx + dz * dz;
    float w = __expf(-0.5f * r2 / (2.0f * 2.0f));
    int p = id_vz(i, k, nx);
    vz[p] += fz_dt * invrho_vz[p] * w;
  }
}

// Kernel 2: velocity update
__global__ void
k_update_v(float *__restrict__ vx, float *__restrict__ vz,
           const float *__restrict__ sxx, const float *__restrict__ szz,
           const float *__restrict__ sxz, const float *__restrict__ invrho_vx,
           const float *__restrict__ invrho_vz, int nx, int nz, float inv_dx,
           float inv_dz, float dt, const float *__restrict__ ax_c,
           const float *__restrict__ bx_c, const float *__restrict__ kix_c,
           const float *__restrict__ ax_h, const float *__restrict__ bx_h,
           const float *__restrict__ kix_h, const float *__restrict__ az_c,
           const float *__restrict__ bz_c, const float *__restrict__ kiz_c,
           const float *__restrict__ az_h, const float *__restrict__ bz_h,
           const float *__restrict__ kiz_h, float *__restrict__ psi_sxx_dx_vx,
           float *__restrict__ psi_sxz_dz_vx, float *__restrict__ psi_sxz_dx_vz,
           float *__restrict__ psi_szz_dz_vz) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int k = blockIdx.y * blockDim.y + threadIdx.y;
  const int rad = 4;
  const int nx1 = nx + 1;

  // vx at (i=0..nx, k=0..nz-1)
  if (i >= rad && i <= nx - rad && k >= rad && k < nz - rad) {
    int p = id_vx(i, k, nx1);

    const float *sxxrow = sxx + id_c(0, k, nx);
    float dsxx_dx = d_stag_r4(sxxrow[i], sxxrow[i - 1], sxxrow[i + 1],
                              sxxrow[i - 2], sxxrow[i + 2], sxxrow[i - 3],
                              sxxrow[i + 3], sxxrow[i - 4], inv_dx);

    float dsxx_dx_raw = dsxx_dx;
    dsxx_dx =
        cpml_apply(dsxx_dx_raw, &psi_sxx_dx_vx[p], ax_h[i], bx_h[i], kix_h[i]);
    const float *sxzcol = sxz + id_xz(i, 0, nx1);
    // half->int in z at k: sxz(k+1/2) - sxz(k-1/2)
    float dsxz_dz = d_stag_r4(
        sxzcol[(k + 1) * nx1], sxzcol[k * nx1], sxzcol[(k + 2) * nx1],
        sxzcol[(k - 1) * nx1], sxzcol[(k + 3) * nx1], sxzcol[(k - 2) * nx1],
        sxzcol[(k + 4) * nx1], sxzcol[(k - 3) * nx1], inv_dz);

    float dsxz_dz_raw = dsxz_dz;
    dsxz_dz =
        cpml_apply(dsxz_dz_raw, &psi_sxz_dz_vx[p], az_c[k], bz_c[k], kiz_c[k]);
    vx[p] += dt * invrho_vx[p] * (dsxx_dx + dsxz_dz);
  }

  // vz at (i=0..nx-1, k=0..nz)
  if (i >= rad && i < nx - rad && k >= rad && k <= nz - rad) {
    int p = id_vz(i, k, nx);

    const float *sxzrow = sxz + id_xz(0, k, nx1);
    // half->int in x at i: sxz(i+1/2) - sxz(i-1/2)
    float dsxz_dx = d_stag_r4(sxzrow[i + 1], sxzrow[i], sxzrow[i + 2],
                              sxzrow[i - 1], sxzrow[i + 3], sxzrow[i - 2],
                              sxzrow[i + 4], sxzrow[i - 3], inv_dx);

    float dsxz_dx_raw = dsxz_dx;
    dsxz_dx =
        cpml_apply(dsxz_dx_raw, &psi_sxz_dx_vz[p], ax_c[i], bx_c[i], kix_c[i]);
    const float *szzcol = szz + id_c(i, 0, nx);
    float dszz_dz = d_stag_r4(
        szzcol[k * nx], szzcol[(k - 1) * nx], szzcol[(k + 1) * nx],
        szzcol[(k - 2) * nx], szzcol[(k + 2) * nx], szzcol[(k - 3) * nx],
        szzcol[(k + 3) * nx], szzcol[(k - 4) * nx], inv_dz);

    float dszz_dz_raw = dszz_dz;
    dszz_dz =
        cpml_apply(dszz_dz_raw, &psi_szz_dz_vz[p], az_h[k], bz_h[k], kiz_h[k]);
    vz[p] += dt * invrho_vz[p] * (dsxz_dx + dszz_dz);
  }
}

// Kernel 3: stress update (centers + corners)
__global__ void
k_update_s(float *__restrict__ sxx, float *__restrict__ szz,
           float *__restrict__ sxz, const float *__restrict__ vx,
           const float *__restrict__ vz, const float *__restrict__ lam,
           const float *__restrict__ mu, const float *__restrict__ mu_xz,
           int nx, int nz, float inv_dx, float inv_dz, float dt,
           const float *__restrict__ ax_c, const float *__restrict__ bx_c,
           const float *__restrict__ kix_c, const float *__restrict__ ax_h,
           const float *__restrict__ bx_h, const float *__restrict__ kix_h,
           const float *__restrict__ az_c, const float *__restrict__ bz_c,
           const float *__restrict__ kiz_c, const float *__restrict__ az_h,
           const float *__restrict__ bz_h, const float *__restrict__ kiz_h,
           float *__restrict__ psi_vx_dx_c, float *__restrict__ psi_vz_dz_c,
           float *__restrict__ psi_vx_dz_xz, float *__restrict__ psi_vz_dx_xz) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int k = blockIdx.y * blockDim.y + threadIdx.y;
  const int rad = 4;
  const int nx1 = nx + 1;

  // centers: sxx,szz (i=0..nx-1,k=0..nz-1)
  if (i >= rad && i < nx - rad && k >= rad && k < nz - rad) {
    int p = id_c(i, k, nx);

    const float *vxrow = vx + id_vx(0, k, nx1);
    float dvx_dx = d_stag_r4(vxrow[i + 1], vxrow[i], vxrow[i + 2], vxrow[i - 1],
                             vxrow[i + 3], vxrow[i - 2], vxrow[i + 4],
                             vxrow[i - 3], inv_dx);

    float dvx_dx_raw = dvx_dx;
    dvx_dx =
        cpml_apply(dvx_dx_raw, &psi_vx_dx_c[p], ax_c[i], bx_c[i], kix_c[i]);
    const float *vzcol = vz + id_vz(i, 0, nx);
    float dvz_dz =
        d_stag_r4(vzcol[(k + 1) * nx], vzcol[k * nx], vzcol[(k + 2) * nx],
                  vzcol[(k - 1) * nx], vzcol[(k + 3) * nx], vzcol[(k - 2) * nx],
                  vzcol[(k + 4) * nx], vzcol[(k - 3) * nx], inv_dz);

    float dvz_dz_raw = dvz_dz;
    dvz_dz =
        cpml_apply(dvz_dz_raw, &psi_vz_dz_c[p], az_c[k], bz_c[k], kiz_c[k]);
    float la = lam[p], m = mu[p], la2m = la + 2.0f * m;
    sxx[p] += dt * (la2m * dvx_dx + la * dvz_dz);
    szz[p] += dt * (la * dvx_dx + la2m * dvz_dz);
  }

  // corners: sxz (i=0..nx, k=0..nz)
  if (i >= rad && i <= nx - rad && k >= rad && k <= nz - rad) {
    int p = id_xz(i, k, nx1);

    const float *vxcol = vx + id_vx(i, 0, nx1);
    // int->half in z: vx at k and k+1
    float dvx_dz = d_stag_r4(
        vxcol[k * nx1], vxcol[(k - 1) * nx1], vxcol[(k + 1) * nx1],
        vxcol[(k - 2) * nx1], vxcol[(k + 2) * nx1], vxcol[(k - 3) * nx1],
        vxcol[(k + 3) * nx1], vxcol[(k - 4) * nx1], inv_dz);

    float dvx_dz_raw = dvx_dz;
    dvx_dz =
        cpml_apply(dvx_dz_raw, &psi_vx_dz_xz[p], az_h[k], bz_h[k], kiz_h[k]);
    const float *vzrow = vz + id_vz(0, k, nx);
    // int->half in x: vz at i and i+1
    float dvz_dx = d_stag_r4(vzrow[i], vzrow[i - 1], vzrow[i + 1], vzrow[i - 2],
                             vzrow[i + 2], vzrow[i - 3], vzrow[i + 3],
                             vzrow[i - 4], inv_dx);

    float dvz_dx_raw = dvz_dx;
    dvz_dx =
        cpml_apply(dvz_dx_raw, &psi_vz_dx_xz[p], ax_h[i], bx_h[i], kix_h[i]);
    sxz[p] += dt * (mu_xz[p] * (dvx_dz + dvz_dx));
  }
}

// ---------- simple layered model ----------
static void make_model(int nx, int nz, std::vector<float> &rho,
                       std::vector<float> &lam, std::vector<float> &mu) {
  rho.resize((size_t)nx * nz);
  lam.resize((size_t)nx * nz);
  mu.resize((size_t)nx * nz);

  for (int k = 0; k < nz; ++k) {
    float z = (float)k / (float)nz;
    float vp, vs, r;
    if (z < 0.33f) {
      vp = 2200.f;
      vs = 1100.f;
      r = 2000.f;
    } else if (z < 0.66f) {
      vp = 2800.f;
      vs = 1400.f;
      r = 2200.f;
    } else {
      vp = 3400.f;
      vs = 1700.f;
      r = 2400.f;
    }

    for (int i = 0; i < nx; ++i) {
      float x = (float)i / (float)nx;
      float wig = 1.0f + 0.02f * std::sin(7.0f * 3.1415926f * x) *
                             std::sin(5.0f * 3.1415926f * z);
      float rr = r * wig;
      float m = rr * vs * vs;
      float la = rr * vp * vp - 2.0f * m;
      int p = id_c(i, k, nx);
      rho[p] = rr;
      mu[p] = m;
      lam[p] = la;
    }
  }
}

static void build_cpml_1d(int n_c, int n_h, int npml, bool both_sides,
                          bool bottom_only, float d, float dt, float vmax,
                          float f0, float R, int m, float kappa_max,
                          std::vector<float> &a_c, std::vector<float> &b_c,
                          std::vector<float> &ki_c, std::vector<float> &a_h,
                          std::vector<float> &b_h, std::vector<float> &ki_h) {
  if (npml <= 0)
    return;
  float alpha_max = (float)M_PI * f0;
  float sigma_max = -(m + 1.0f) * std::log(R) * vmax / (2.0f * npml * d);

  auto dist_to_pml = [&](int j, int n) -> float {
    if (bottom_only) {
      int db = (n - 1 - j);
      return (db < npml) ? (float)(npml - db) : 0.0f;
    }
    if (both_sides) {
      int dl = j;
      int dr = (n - 1 - j);
      int dmin = std::min(dl, dr);
      return (dmin < npml) ? (float)(npml - dmin) : 0.0f;
    }
    return 0.0f;
  };

  auto fill_one = [&](int j, int n, bool half) {
    float dist = dist_to_pml(j, n);
    if (dist <= 0.0f)
      return;
    float x = dist / (float)npml; // 0..1
    float x_m = std::pow(x, (float)m);

    float kappa = 1.0f + (kappa_max - 1.0f) * x_m;
    float sigma = sigma_max * x_m;
    float alpha = alpha_max * (1.0f - x);

    float b = std::exp(-(sigma / kappa + alpha) * dt);
    float a =
        (sigma > 0.f)
            ? (sigma * (b - 1.0f) / (kappa * (sigma + kappa * alpha) + 1e-20f))
            : 0.f;

    if (!half) {
      a_c[j] = a;
      b_c[j] = b;
      ki_c[j] = 1.0f / kappa;
    } else {
      a_h[j] = a;
      b_h[j] = b;
      ki_h[j] = 1.0f / kappa;
    }
  };

  for (int j = 0; j < n_c; ++j)
    fill_one(j, n_c, false);
  for (int j = 0; j < n_h; ++j)
    fill_one(j, n_h, true);
}

int main(int argc, char **argv) {
  try {
    Args a = parse(argc, argv);
    const int nx = a.nx, nz = a.nz, nx1 = nx + 1, nz1 = nz + 1;
    const size_t n_c = (size_t)nx * nz;
    const size_t n_vx = (size_t)nx1 * nz;
    const size_t n_vz = (size_t)nx * nz1;
    const size_t n_xz = (size_t)nx1 * nz1;

    std::vector<float> h_rho, h_lam, h_mu;
    make_model(nx, nz, h_rho, h_lam, h_mu);

    // derived staggered coefficients
    std::vector<float> h_invrho_vx(n_vx), h_invrho_vz(n_vz), h_mu_xz(n_xz);

    // CPML 1D coefficient arrays
    std::vector<float> h_ax_c(nx, 0), h_bx_c(nx, 0), h_kix_c(nx, 1);
    std::vector<float> h_ax_h(nx1, 0), h_bx_h(nx1, 0), h_kix_h(nx1, 1);
    std::vector<float> h_az_c(nz, 0), h_bz_c(nz, 0), h_kiz_c(nz, 1);
    std::vector<float> h_az_h(nz1, 0), h_bz_h(nz1, 0), h_kiz_h(nz1, 1);

    float vmax = 0.f;
    for (size_t p = 0; p < n_c; ++p) {
      float rr = std::max(h_rho[p], 1.0f);
      float vp = std::sqrt(std::max(h_lam[p] + 2.0f * h_mu[p], 0.0f) / rr);
      vmax = std::max(vmax, vp);
    }

    // average rho to vx/vz locations
    for (int k = 0; k < nz; ++k)
      for (int i = 0; i < nx1; ++i) {
        float r =
            (i == 0) ? h_rho[id_c(0, k, nx)]
            : (i == nx)
                ? h_rho[id_c(nx - 1, k, nx)]
                : 0.5f * (h_rho[id_c(i - 1, k, nx)] + h_rho[id_c(i, k, nx)]);
        h_invrho_vx[id_vx(i, k, nx1)] = 1.0f / std::max(r, 1.0f);
      }
    for (int k = 0; k < nz1; ++k)
      for (int i = 0; i < nx; ++i) {
        float r =
            (k == 0) ? h_rho[id_c(i, 0, nx)]
            : (k == nz)
                ? h_rho[id_c(i, nz - 1, nx)]
                : 0.5f * (h_rho[id_c(i, k - 1, nx)] + h_rho[id_c(i, k, nx)]);
        h_invrho_vz[id_vz(i, k, nx)] = 1.0f / std::max(r, 1.0f);
      }

    // average mu to corners for sxz
    for (int k = 0; k < nz1; ++k)
      for (int i = 0; i < nx1; ++i) {
        int i0 = std::min(std::max(i - 1, 0), nx - 1);
        int i1 = std::min(std::max(i, 0), nx - 1);
        int k0 = std::min(std::max(k - 1, 0), nz - 1);
        int k1 = std::min(std::max(k, 0), nz - 1);
        float v = h_mu[id_c(i0, k0, nx)] + h_mu[id_c(i1, k0, nx)] +
                  h_mu[id_c(i0, k1, nx)] + h_mu[id_c(i1, k1, nx)];
        h_mu_xz[id_xz(i, k, nx1)] = 0.25f * v;
      }

    float hmin = std::min(a.dx, a.dz);
    float dt_max = 0.04f * hmin /
                   std::max(vmax, 1.0f); // safe-ish for r=4 staggered elastic
    if (a.dt_auto)
      a.dt = dt_max;
    std::printf("vmax=%.1f m/s selected dt=%.8f dt_max≈%.8f (staggered r4)\n",
                vmax, a.dt, dt_max);
    if (a.dt > dt_max)
      std::printf("WARNING: dt > dt_max, expect instability (use --dt_auto)\n");

    // Build CPML coefficients (x: left+right, z: bottom only)
    if (a.pml < 0)
      a.pml = 0;
    int npml = std::min(a.pml, std::min(nx / 4, nz / 4));
    if (npml > 0) {
      build_cpml_1d(nx, nx1, npml, true, false, a.dx, a.dt, vmax, a.f0, a.pml_R,
                    a.pml_m, std::max(a.pml_kappa, 1.0f), h_ax_c, h_bx_c,
                    h_kix_c, h_ax_h, h_bx_h, h_kix_h);
      build_cpml_1d(nz, nz1, npml, false, true, a.dz, a.dt, vmax, a.f0, a.pml_R,
                    a.pml_m, std::max(a.pml_kappa, 1.0f), h_az_c, h_bz_c,
                    h_kiz_c, h_az_h, h_bz_h, h_kiz_h);
    }

    auto dalloc0 = [&](size_t bytes, const char *name) {
      void *p = nullptr;
      cuda_check(cudaMalloc(&p, bytes), name);
      cuda_check(cudaMemset(p, 0, bytes), "memset");
      return p;
    };
    auto dalloc = [&](size_t bytes, const char *name) {
      void *p = nullptr;
      cuda_check(cudaMalloc(&p, bytes), name);
      return p;
    };

    float *d_vx = (float *)dalloc0(n_vx * sizeof(float), "vx");
    float *d_vz = (float *)dalloc0(n_vz * sizeof(float), "vz");
    float *d_sxx = (float *)dalloc0(n_c * sizeof(float), "sxx");
    float *d_szz = (float *)dalloc0(n_c * sizeof(float), "szz");
    float *d_sxz = (float *)dalloc0(n_xz * sizeof(float), "sxz");

    float *d_invrho_vx = (float *)dalloc(n_vx * sizeof(float), "invrho_vx");
    float *d_invrho_vz = (float *)dalloc(n_vz * sizeof(float), "invrho_vz");
    float *d_lam = (float *)dalloc(n_c * sizeof(float), "lam");
    float *d_mu = (float *)dalloc(n_c * sizeof(float), "mu");
    float *d_mu_xz = (float *)dalloc(n_xz * sizeof(float), "mu_xz");

    // CPML device coeff arrays
    float *d_ax_c = (float *)dalloc(nx * sizeof(float), "ax_c");
    float *d_bx_c = (float *)dalloc(nx * sizeof(float), "bx_c");
    float *d_kix_c = (float *)dalloc(nx * sizeof(float), "kix_c");
    float *d_ax_h = (float *)dalloc(nx1 * sizeof(float), "ax_h");
    float *d_bx_h = (float *)dalloc(nx1 * sizeof(float), "bx_h");
    float *d_kix_h = (float *)dalloc(nx1 * sizeof(float), "kix_h");

    float *d_az_c = (float *)dalloc(nz * sizeof(float), "az_c");
    float *d_bz_c = (float *)dalloc(nz * sizeof(float), "bz_c");
    float *d_kiz_c = (float *)dalloc(nz * sizeof(float), "kiz_c");
    float *d_az_h = (float *)dalloc(nz1 * sizeof(float), "az_h");
    float *d_bz_h = (float *)dalloc(nz1 * sizeof(float), "bz_h");
    float *d_kiz_h = (float *)dalloc(nz1 * sizeof(float), "kiz_h");

    // CPML memory variables (full size, zeroed)
    float *d_psi_sxx_dx_vx =
        (float *)dalloc0(n_vx * sizeof(float), "psi_sxx_dx_vx");
    float *d_psi_sxz_dz_vx =
        (float *)dalloc0(n_vx * sizeof(float), "psi_sxz_dz_vx");
    float *d_psi_sxz_dx_vz =
        (float *)dalloc0(n_vz * sizeof(float), "psi_sxz_dx_vz");
    float *d_psi_szz_dz_vz =
        (float *)dalloc0(n_vz * sizeof(float), "psi_szz_dz_vz");

    float *d_psi_vx_dx_c = (float *)dalloc0(n_c * sizeof(float), "psi_vx_dx_c");
    float *d_psi_vz_dz_c = (float *)dalloc0(n_c * sizeof(float), "psi_vz_dz_c");
    float *d_psi_vx_dz_xz =
        (float *)dalloc0(n_xz * sizeof(float), "psi_vx_dz_xz");
    float *d_psi_vz_dx_xz =
        (float *)dalloc0(n_xz * sizeof(float), "psi_vz_dx_xz");

    cuda_check(cudaMemcpy(d_invrho_vx, h_invrho_vx.data(), n_vx * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D invrho_vx");
    cuda_check(cudaMemcpy(d_invrho_vz, h_invrho_vz.data(), n_vz * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D invrho_vz");
    cuda_check(cudaMemcpy(d_lam, h_lam.data(), n_c * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D lam");
    cuda_check(cudaMemcpy(d_mu, h_mu.data(), n_c * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D mu");
    cuda_check(cudaMemcpy(d_mu_xz, h_mu_xz.data(), n_xz * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D mu_xz");

    cuda_check(cudaMemcpy(d_ax_c, h_ax_c.data(), nx * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D ax_c");
    cuda_check(cudaMemcpy(d_bx_c, h_bx_c.data(), nx * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D bx_c");
    cuda_check(cudaMemcpy(d_kix_c, h_kix_c.data(), nx * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D kix_c");
    cuda_check(cudaMemcpy(d_ax_h, h_ax_h.data(), nx1 * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D ax_h");
    cuda_check(cudaMemcpy(d_bx_h, h_bx_h.data(), nx1 * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D bx_h");
    cuda_check(cudaMemcpy(d_kix_h, h_kix_h.data(), nx1 * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D kix_h");

    cuda_check(cudaMemcpy(d_az_c, h_az_c.data(), nz * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D az_c");
    cuda_check(cudaMemcpy(d_bz_c, h_bz_c.data(), nz * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D bz_c");
    cuda_check(cudaMemcpy(d_kiz_c, h_kiz_c.data(), nz * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D kiz_c");
    cuda_check(cudaMemcpy(d_az_h, h_az_h.data(), nz1 * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D az_h");
    cuda_check(cudaMemcpy(d_bz_h, h_bz_h.data(), nz1 * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D bz_h");
    cuda_check(cudaMemcpy(d_kiz_h, h_kiz_h.data(), nz1 * sizeof(float),
                          cudaMemcpyHostToDevice),
               "H2D kiz_h");

    // SDL
    SdlVis vis;
    std::vector<float> h_vis(n_c);
    if (a.vis)
      vis.init(nx, nz);

    dim3 block(16, 16);
    dim3 grid_center((nx + block.x - 1) / block.x,
                     (nz + block.y - 1) / block.y);
    dim3 grid_all((nx1 + block.x - 1) / block.x, (nz1 + block.y - 1) / block.y);
    dim3 src_block(9, 9);

    float inv_dx = 1.0f / a.dx;
    float inv_dz = 1.0f / a.dz;

    auto copy_field_center = [&](const std::string &fld) {
      if (fld == "szz")
        cuda_check(cudaMemcpy(h_vis.data(), d_szz, n_c * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "D2H szz");
      else if (fld == "sxx")
        cuda_check(cudaMemcpy(h_vis.data(), d_sxx, n_c * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "D2H sxx");
      else if (fld == "vx") {
        std::vector<float> tmp(n_vx);
        cuda_check(cudaMemcpy(tmp.data(), d_vx, n_vx * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "D2H vx");
        for (int kk = 0; kk < nz; ++kk)
          for (int ii = 0; ii < nx; ++ii)
            h_vis[(size_t)kk * nx + ii] = tmp[(size_t)kk * nx1 + ii];
      } else if (fld == "vz") {
        std::vector<float> tmp(n_vz);
        cuda_check(cudaMemcpy(tmp.data(), d_vz, n_vz * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "D2H vz");
        for (int kk = 0; kk < nz; ++kk)
          for (int ii = 0; ii < nx; ++ii)
            h_vis[(size_t)kk * nx + ii] = tmp[(size_t)kk * nx + ii];
      } else if (fld == "sxz") {
        std::vector<float> tmp(n_xz);
        cuda_check(cudaMemcpy(tmp.data(), d_sxz, n_xz * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "D2H sxz");
        for (int kk = 0; kk < nz; ++kk)
          for (int ii = 0; ii < nx; ++ii)
            h_vis[(size_t)kk * nx + ii] = tmp[(size_t)kk * nx1 + ii];
      } else {
        cuda_check(cudaMemcpy(h_vis.data(), d_vz, n_c * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "D2H vz");
      }
    };

    for (int it = 0; it < a.nt; ++it) {
      float t = it * a.dt;
      float w = ricker(t, a.f0, a.t0);
      float fx_dt = a.forcex * w * a.dt;
      float fz_dt = a.forcez * w * a.dt;

      // 1) source
      k_inject_body_force<<<1, src_block>>>(d_vx, d_vz, d_invrho_vx,
                                            d_invrho_vz, nx, nz, a.sx, a.sz,
                                            fx_dt, fz_dt);

      // 2) v
      k_update_v<<<grid_all, block>>>(
          d_vx, d_vz, d_sxx, d_szz, d_sxz, d_invrho_vx, d_invrho_vz, nx, nz,
          inv_dx, inv_dz, a.dt, d_ax_c, d_bx_c, d_kix_c, d_ax_h, d_bx_h,
          d_kix_h, d_az_c, d_bz_c, d_kiz_c, d_az_h, d_bz_h, d_kiz_h,
          d_psi_sxx_dx_vx, d_psi_sxz_dz_vx, d_psi_sxz_dx_vz, d_psi_szz_dz_vz);

      // 3) sigma
      k_update_s<<<grid_all, block>>>(
          d_sxx, d_szz, d_sxz, d_vx, d_vz, d_lam, d_mu, d_mu_xz, nx, nz, inv_dx,
          inv_dz, a.dt, d_ax_c, d_bx_c, d_kix_c, d_ax_h, d_bx_h, d_kix_h,
          d_az_c, d_bz_c, d_kiz_c, d_az_h, d_bz_h, d_kiz_h, d_psi_vx_dx_c,
          d_psi_vz_dz_c, d_psi_vx_dz_xz, d_psi_vz_dx_xz);

      if ((it % 400) == 0) {
        cuda_check(cudaGetLastError(), "kernels");
        cuda_check(cudaDeviceSynchronize(), "sync");
        cuda_check(cudaMemcpy(h_vis.data(), d_szz, n_c * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "D2H szz stats");
        float mn = 1e30f, mx = -1e30f;
        int nan = 0;
        for (size_t p = 0; p < n_c; ++p) {
          float v = h_vis[p];
          if (!std::isfinite(v)) {
            nan++;
            continue;
          }
          mn = std::min(mn, v);
          mx = std::max(mx, v);
        }
        std::printf("it=%d t=%.3f w=%.3e szz[min,max]=[%.3e,%.3e] nan=%d\n", it,
                    t, w, mn, mx, nan);
      }

      if (a.vis && (it % a.vis_every) == 0) {
        cuda_check(cudaDeviceSynchronize(), "sync vis");
        copy_field_center(a.field);
        vis.draw(h_vis.data(), a.vis_gain, a.vis_scale, a.vis_grayscale, a.sx,
                 a.sz);
      }
    }

    if (a.vis) {
      copy_field_center(a.field);
      vis.draw(h_vis.data(), a.vis_gain, a.vis_scale, a.vis_grayscale, a.sx,
               a.sz);
      vis.wait_close();
      vis.shutdown();
    }

    cudaFree(d_vx);
    cudaFree(d_vz);
    cudaFree(d_sxx);
    cudaFree(d_szz);
    cudaFree(d_sxz);
    cudaFree(d_invrho_vx);
    cudaFree(d_invrho_vz);
    cudaFree(d_lam);
    cudaFree(d_mu);
    cudaFree(d_mu_xz);
    cudaFree(d_ax_c);
    cudaFree(d_bx_c);
    cudaFree(d_kix_c);
    cudaFree(d_ax_h);
    cudaFree(d_bx_h);
    cudaFree(d_kix_h);
    cudaFree(d_az_c);
    cudaFree(d_bz_c);
    cudaFree(d_kiz_c);
    cudaFree(d_az_h);
    cudaFree(d_bz_h);
    cudaFree(d_kiz_h);
    cudaFree(d_psi_sxx_dx_vx);
    cudaFree(d_psi_sxz_dz_vx);
    cudaFree(d_psi_sxz_dx_vz);
    cudaFree(d_psi_szz_dz_vz);
    cudaFree(d_psi_vx_dx_c);
    cudaFree(d_psi_vz_dz_c);
    cudaFree(d_psi_vx_dz_xz);
    cudaFree(d_psi_vz_dx_xz);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 2;
  }
}
