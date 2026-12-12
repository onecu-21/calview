// Calview: GPGPU가 쓰는 GPU 메모리를 화면 데이터라 치고 그대로 보여 준다.
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "tensorphys.hpp"
#include "workloads.hpp"

static std::vector<std::unique_ptr<Workload>> make_workloads() {
  std::vector<std::unique_ptr<Workload>> v;
  v.emplace_back(new MatMul);
  v.emplace_back(new Mlp);
  v.emplace_back(new Sort);
  v.emplace_back(new Fft);
  v.emplace_back(new GrayScott);
  v.emplace_back(new NBody);
  v.emplace_back(new Sha);
  v.emplace_back(new Julia);
  v.emplace_back(new TensorPhys);
  return v;
}

enum class View { Raw, Value };

// Raw: 4바이트를 XRGB8888 픽셀로 그대로 읽는다. Value: 숫자로 해석해서 색을 입힌다.
static void to_pixels(const std::vector<uint32_t>& words, std::vector<uint32_t>& px, View view, bool is_float) {
  px.resize(words.size());
  if (view == View::Raw) {
    px = words;
    return;
  }
  uint32_t top = 1;
  if (!is_float) top = std::max(1u, *std::max_element(words.begin(), words.end()));
  for (size_t i = 0; i < words.size(); ++i) {
    float v;
    if (is_float) std::memcpy(&v, &words[i], 4);
    else v = float(words[i]) / float(top);
    if (!std::isfinite(v)) { px[i] = 0x00ff00ff; continue; }
    float m = std::min(1.0f, is_float ? std::sqrt(std::fabs(v)) : v);
    uint32_t hi = uint32_t(255 * m), lo = uint32_t(80 * m * m);
    px[i] = v >= 0 ? (hi << 16) | (uint32_t(160 * m) << 8) | lo   // 양수: 주황
                   : (lo << 16) | (uint32_t(160 * m) << 8) | hi;  // 음수: 파랑
  }
}

static bool write_ppm(const char* path, const std::vector<uint32_t>& px, int width) {
  FILE* f = std::fopen(path, "wb");
  if (!f) return false;
  int height = int((px.size() + width - 1) / width);
  std::fprintf(f, "P6\n%d %d\n255\n", width, height);
  for (size_t i = 0; i < size_t(width) * height; ++i) {
    uint32_t p = i < px.size() ? px[i] : 0;
    unsigned char rgb[3] = {(unsigned char)(p >> 16), (unsigned char)(p >> 8), (unsigned char)p};
    std::fwrite(rgb, 1, 3, f);
  }
  return std::fclose(f) == 0;
}

static int selftest(sycl::queue& q, uint32_t* mem) {
  int failed = 0;
  auto check = [&](const char* what, bool ok) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failed;
  };
  std::vector<uint32_t> h(WORDS);
  auto pull = [&] { q.memcpy(h.data(), mem, WORDS * 4).wait(); };
  auto* f = reinterpret_cast<float*>(h.data());

  {
    MatMul w; w.init(q, mem); w.step(q, mem, 0); pull();
    constexpr size_t N = MatMul::N;
    bool ok = true;
    for (size_t c : {size_t(0), size_t(17), N - 1}) {
      float sum = 0;
      for (size_t k = 0; k < N; ++k) sum += f[2 * N + k] * f[N * N + k * N + c];
      ok &= std::fabs(f[2 * N * N + 2 * N + c] - sum / 64) < 1e-3f;
    }
    check("matmul matches CPU", ok);
  }
  {
    Sort w; w.init(q, mem); pull();
    std::vector<uint32_t> want(h.begin(), h.begin() + Sort::N);
    std::sort(want.begin(), want.end());
    while (!w.done()) w.pass(q, mem);
    pull();
    check("sort matches std::sort", std::equal(want.begin(), want.end(), h.begin()));
  }
  {
    Fft w; w.init(q, mem); pull();
    constexpr size_t N = Fft::N, row = 5;
    std::vector<float> in(N);
    for (size_t i = 0; i < N; ++i) in[i] = f[2 * (row * N + i)];
    while (w.ns < N) w.stage(q, mem);
    std::vector<sycl::float2> out(N);
    q.memcpy(out.data(), w.result(mem) + row * N, N * sizeof(sycl::float2)).wait();
    bool ok = true;
    for (size_t k = 0; k < N; ++k) {
      double re = 0, im = 0;
      for (size_t n = 0; n < N; ++n) {
        double a = -2 * M_PI * double(k * n % N) / N;
        re += in[n] * std::cos(a);
        im += in[n] * std::sin(a);
      }
      ok &= std::fabs(out[k].x() - re) < 0.05 && std::fabs(out[k].y() - im) < 0.05;
    }
    check("fft matches DFT", ok);
  }
  {
    uint32_t abc[16] = {0x61626380u};
    abc[15] = 24;
    check("sha256(\"abc\")", sha256_first_word(abc) == 0xba7816bfu);
    Sha w; w.init(q, mem); w.step(q, mem, 0); pull();
    uint32_t block[16] = {12345, 0x80000000u};
    block[15] = 32;
    check("sha256 GPU matches CPU", h[12345] == sha256_first_word(block));
  }
  {
    TensorPhys w; w.init(q, mem);
    float* a = reinterpret_cast<float*>(mem);
    for (int i = 0; i < 300; ++i) w.train_step(q, a);
    w.backprop(q, a, 12345);
    std::vector<float> grad(TensorPhys::P);
    q.memcpy(grad.data(), a + TensorPhys::G_, TensorPhys::P * 4).wait();
    // 층마다 기울기가 가장 큰 가중치 하나를 수치 미분과 비교
    bool ok = true;
    for (int l = 0; l < 4; ++l) {
      int lo = TensorPhys::OFF[l], hi = l == 3 ? TensorPhys::P : TensorPhys::OFF[l + 1], best = lo;
      for (int i = lo; i < hi; ++i)
        if (std::fabs(grad[i]) > std::fabs(grad[best])) best = i;
      float w0;
      q.memcpy(&w0, a + best, 4).wait();
      auto at = [&](float value) {
        q.memcpy(a + best, &value, 4).wait();
        return w.backprop(q, a, 12345);
      };
      float e = 1e-3f, numeric = (at(w0 + e) - at(w0 - e)) / (2 * e);
      at(w0);
      std::printf("     layer %d: backprop %.5f, numeric %.5f\n", l, grad[best], numeric);
      ok &= std::fabs(numeric - grad[best]) < 0.05f * std::fabs(grad[best]) + 1e-3f;
    }
    check("tensorphys gradient matches finite difference", ok);
    w.init(q, mem);
    float before = w.val_loss;
    for (int i = 0; i < 1500; ++i) w.train_step(q, a);
    float after = w.evaluate(q, a);
    std::printf("     val loss %.4f -> %.4f\n", before, after);
    check("tensorphys learns", after < 0.5f * before);
  }
  for (auto& w : make_workloads()) {
    w->init(q, mem);
    for (uint32_t i = 0; i < 40; ++i) w->step(q, mem, i);
    pull();
    bool finite = !w->is_float || std::all_of(f, f + WORDS, [](float v) { return std::isfinite(v); });
    bool used = std::any_of(h.begin(), h.end(), [](uint32_t v) { return v != 0; });
    check((w->name + " runs 40 frames").c_str(), finite && used);
  }
  return failed ? 1 : 0;
}

// 왼쪽은 raw, 오른쪽은 value, 아래는 상태 글자. bgr0 프레임을 표준 출력으로 내보낸다.
static int record(sycl::queue& q, uint32_t* mem, Workload& w, int frames, int every) {
  constexpr int W = 1024, H = 768, BAR = 40, OW = 2 * W, OH = H + BAR;
  SDL_Surface* surf = SDL_CreateSurface(OW, OH, SDL_PIXELFORMAT_XRGB8888);
  SDL_Renderer* ren = surf ? SDL_CreateSoftwareRenderer(surf) : nullptr;
  if (!ren) { std::fprintf(stderr, "SDL: %s\n", SDL_GetError()); return 1; }
  std::vector<uint32_t> host(WORDS), raw, value;
  for (int i = 0; i < frames; ++i) {
    w.step(q, mem, uint32_t(i));
    if (i % every && i != frames - 1) continue;
    q.memcpy(host.data(), mem, WORDS * 4).wait();
    to_pixels(host, raw, View::Raw, w.is_float);
    to_pixels(host, value, View::Value, w.is_float);
    SDL_SetRenderDrawColor(ren, 16, 16, 20, 255);
    SDL_RenderClear(ren);
    SDL_SetRenderScale(ren, 2, 2);
    SDL_SetRenderDrawColor(ren, 235, 235, 240, 255);
    std::string left = "Calview | " + w.name + " | " + w.status();
    SDL_RenderDebugText(ren, 8, (H + 12) / 2.0f, left.c_str());
    const char* legend = "raw / value (+orange -blue)";
    SDL_RenderDebugText(ren, (OW - 16) / 2.0f - 8 * std::strlen(legend), (H + 12) / 2.0f, legend);
    SDL_RenderPresent(ren);
    auto* px = static_cast<uint8_t*>(surf->pixels);
    for (int y = 0; y < H; ++y) {
      std::memcpy(px + y * surf->pitch, &raw[y * W], W * 4);
      std::memcpy(px + y * surf->pitch + W * 4, &value[y * W], W * 4);
    }
    for (int y = 0; y < OH; ++y)
      if (std::fwrite(px + y * surf->pitch, 4, OW, stdout) != OW) return 1;
  }
  SDL_DestroyRenderer(ren);
  SDL_DestroySurface(surf);
  return 0;
}

static void usage() {
  std::puts("calview [--workload 1..9] [--value] [--dump out.ppm --frames N] [--record --frames N --every K] [--selftest]");
}

int main(int argc, char** argv) {
  int current = 0, frames = 100, every = 1;
  const char* dump = nullptr;
  bool test = false, rec = false;
  View view = View::Raw;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--selftest") test = true;
    else if (a == "--record") rec = true;
    else if (a == "--every" && i + 1 < argc) every = std::max(1, std::atoi(argv[++i]));
    else if (a == "--value") view = View::Value;
    else if (a == "--workload" && i + 1 < argc) current = std::atoi(argv[++i]) - 1;
    else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
    else if (a == "--frames" && i + 1 < argc) frames = std::atoi(argv[++i]);
    else { usage(); return a == "--help" ? 0 : 2; }
  }
  auto workloads = make_workloads();
  if (current < 0 || current >= int(workloads.size())) { usage(); return 2; }

  try {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::fprintf(stderr, "device: %s (%s)\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                q.get_device().get_platform().get_info<sycl::info::platform::name>().c_str());
    uint32_t* mem = sycl::malloc_device<uint32_t>(WORDS, q);
    if (!mem) { std::fputs("GPU 메모리를 잡지 못했습니다.\n", stderr); return 1; }
    if (test) return selftest(q, mem);

    std::vector<uint32_t> host(WORDS), px;
    workloads[current]->init(q, mem);
    int width = 1024;

    if (rec) return record(q, mem, *workloads[current], frames, every);

    if (dump) {
      for (int i = 0; i < frames; ++i) workloads[current]->step(q, mem, i);
      q.memcpy(host.data(), mem, WORDS * 4).wait();
      to_pixels(host, px, view, workloads[current]->is_float);
      if (!write_ppm(dump, px, width)) { std::fputs("파일을 쓰지 못했습니다.\n", stderr); return 1; }
      return 0;
    }

    if (!SDL_Init(SDL_INIT_VIDEO)) { std::fprintf(stderr, "SDL: %s\n", SDL_GetError()); return 1; }
    SDL_Window* win;
    SDL_Renderer* ren;
    if (!SDL_CreateWindowAndRenderer("Calview", 1024, 768, SDL_WINDOW_RESIZABLE, &win, &ren)) {
      std::fprintf(stderr, "SDL: %s\n", SDL_GetError());
      return 1;
    }
    SDL_SetRenderVSync(ren, 1);
    SDL_Texture* tex = nullptr;
    int tex_w = 0;
    bool quit = false, paused = false;
    uint32_t frame = 0;
    int shots = 0;
    float ms = 0;

    while (!quit) {
      SDL_Event e;
      while (SDL_PollEvent(&e)) {
        if (e.type == SDL_EVENT_QUIT) quit = true;
        if (e.type != SDL_EVENT_KEY_DOWN) continue;
        SDL_Keycode k = e.key.key;
        if (k >= SDLK_1 && k < SDLK_1 + int(workloads.size())) {
          current = int(k - SDLK_1);
          frame = 0;
          workloads[current]->init(q, mem);
        }
        else if (k == SDLK_Q || k == SDLK_ESCAPE) quit = true;
        else if (k == SDLK_SPACE) paused = !paused;
        else if (k == SDLK_V) view = view == View::Raw ? View::Value : View::Raw;
        // 화면 폭(stride) 바꾸기: 1픽셀씩, Shift를 누르면 2배/절반
        else if (k == SDLK_LEFTBRACKET) width = std::max(64, (e.key.mod & SDL_KMOD_SHIFT) ? width / 2 : width - 1);
        else if (k == SDLK_RIGHTBRACKET) width = std::min(4096, (e.key.mod & SDL_KMOD_SHIFT) ? width * 2 : width + 1);
        else if (k == SDLK_0) width = 1024;
        else if (k == SDLK_S) {
          char name[64];
          std::snprintf(name, sizeof name, "calview-%s-%d.ppm", workloads[current]->name.c_str(), shots++);
          std::printf(write_ppm(name, px, width) ? "saved %s\n" : "cannot write %s\n", name);
        }
      }

      Workload& w = *workloads[current];
      if (!paused) {
        auto t0 = std::chrono::steady_clock::now();
        w.step(q, mem, frame++);
        ms = 0.9f * ms + 0.1f * std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
      }
      q.memcpy(host.data(), mem, WORDS * 4).wait();
      to_pixels(host, px, view, w.is_float);

      int height = int((WORDS + width - 1) / width);
      if (width != tex_w) {
        SDL_DestroyTexture(tex);
        tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_XRGB8888, SDL_TEXTUREACCESS_STREAMING, width, height);
        if (!tex) { std::fprintf(stderr, "SDL: %s\n", SDL_GetError()); break; }
        SDL_SetTextureScaleMode(tex, SDL_SCALEMODE_NEAREST);
        SDL_SetRenderLogicalPresentation(ren, width, height, SDL_LOGICAL_PRESENTATION_LETTERBOX);
        tex_w = width;
      }
      px.resize(size_t(width) * height, 0);
      SDL_UpdateTexture(tex, nullptr, px.data(), width * 4);
      SDL_RenderClear(ren);
      SDL_RenderTexture(ren, tex, nullptr, nullptr);
      SDL_RenderPresent(ren);

      char title[256];
      std::string status = w.status();
      std::snprintf(title, sizeof title, "Calview | %d %s | %s | width %d | %.1f ms%s%s%s", current + 1, w.name.c_str(),
                    view == View::Raw ? "raw" : "value", width, ms, status.empty() ? "" : " | ", status.c_str(),
                    paused ? " | paused" : "");
      SDL_SetWindowTitle(win, title);
    }
    SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    sycl::free(mem, q);
  } catch (const sycl::exception& e) {
    std::fprintf(stderr, "SYCL: %s\n", e.what());
    return 1;
  }
  return 0;
}
