// Audio visualizer for the Linux desktop — OpenGL 3.1 version.
//
// Build:
//   g++ -std=c++17 -O2 vumetres.cxx -o live_visualizer -lglfw -lGL -lm -lpthread -ldl
//
// Rendering uses the OpenGL 3.1 programmable pipeline: a GLSL 1.40 shader pair
// and one dynamic vertex buffer that is refilled and drawn once per frame.
// Nothing from the old fixed-function pipeline (glBegin/glEnd, glColor,
// glMatrixMode, wide lines) is used, so it also runs in core-profile contexts.

#include <cmath>
#include <vector>
#include <iostream>
#include <complex>
#include <atomic>
#include <mutex>
#include <string>
#include <cstring>
#include <cstddef>
#include <algorithm>

#define GLFW_INCLUDE_GLEXT          // pulls in <GL/glext.h> for the PFNGL...PROC types
#include <GLFW/glfw3.h>

// Define miniaudio implementation ONLY in one source file
#define MA_NO_JACK
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"

// ============================================================================
//  OpenGL 2.0+ function loader
//  libGL only guarantees OpenGL 1.x entry points, so everything newer is
//  fetched at runtime through GLFW once the context exists.
// ============================================================================
#define GL_FUNCTIONS(X)                                                   \
    X(PFNGLCREATESHADERPROC,             glCreateShader)                  \
    X(PFNGLSHADERSOURCEPROC,             glShaderSource)                  \
    X(PFNGLCOMPILESHADERPROC,            glCompileShader)                 \
    X(PFNGLGETSHADERIVPROC,              glGetShaderiv)                   \
    X(PFNGLGETSHADERINFOLOGPROC,         glGetShaderInfoLog)              \
    X(PFNGLDELETESHADERPROC,             glDeleteShader)                  \
    X(PFNGLCREATEPROGRAMPROC,            glCreateProgram)                 \
    X(PFNGLATTACHSHADERPROC,             glAttachShader)                  \
    X(PFNGLBINDATTRIBLOCATIONPROC,       glBindAttribLocation)            \
    X(PFNGLBINDFRAGDATALOCATIONPROC,     glBindFragDataLocation)          \
    X(PFNGLLINKPROGRAMPROC,              glLinkProgram)                   \
    X(PFNGLGETPROGRAMIVPROC,             glGetProgramiv)                  \
    X(PFNGLGETPROGRAMINFOLOGPROC,        glGetProgramInfoLog)             \
    X(PFNGLUSEPROGRAMPROC,               glUseProgram)                    \
    X(PFNGLDELETEPROGRAMPROC,            glDeleteProgram)                 \
    X(PFNGLGENVERTEXARRAYSPROC,          glGenVertexArrays)               \
    X(PFNGLBINDVERTEXARRAYPROC,          glBindVertexArray)               \
    X(PFNGLDELETEVERTEXARRAYSPROC,       glDeleteVertexArrays)            \
    X(PFNGLGENBUFFERSPROC,               glGenBuffers)                    \
    X(PFNGLBINDBUFFERPROC,               glBindBuffer)                    \
    X(PFNGLBUFFERDATAPROC,               glBufferData)                    \
    X(PFNGLDELETEBUFFERSPROC,            glDeleteBuffers)                 \
    X(PFNGLENABLEVERTEXATTRIBARRAYPROC,  glEnableVertexAttribArray)       \
    X(PFNGLVERTEXATTRIBPOINTERPROC,      glVertexAttribPointer)

#define DECLARE_GL_FN(type, name) static type p_##name = nullptr;
GL_FUNCTIONS(DECLARE_GL_FN)
#undef DECLARE_GL_FN

// Route calls like glCreateShader(...) to the loaded pointers
#define glCreateShader            p_glCreateShader
#define glShaderSource            p_glShaderSource
#define glCompileShader           p_glCompileShader
#define glGetShaderiv             p_glGetShaderiv
#define glGetShaderInfoLog        p_glGetShaderInfoLog
#define glDeleteShader            p_glDeleteShader
#define glCreateProgram           p_glCreateProgram
#define glAttachShader            p_glAttachShader
#define glBindAttribLocation      p_glBindAttribLocation
#define glBindFragDataLocation    p_glBindFragDataLocation
#define glLinkProgram             p_glLinkProgram
#define glGetProgramiv            p_glGetProgramiv
#define glGetProgramInfoLog       p_glGetProgramInfoLog
#define glUseProgram              p_glUseProgram
#define glDeleteProgram           p_glDeleteProgram
#define glGenVertexArrays         p_glGenVertexArrays
#define glBindVertexArray         p_glBindVertexArray
#define glDeleteVertexArrays      p_glDeleteVertexArrays
#define glGenBuffers              p_glGenBuffers
#define glBindBuffer              p_glBindBuffer
#define glBufferData              p_glBufferData
#define glDeleteBuffers           p_glDeleteBuffers
#define glEnableVertexAttribArray p_glEnableVertexAttribArray
#define glVertexAttribPointer     p_glVertexAttribPointer

static bool loadGLFunctions() {
    bool ok = true;
#define LOAD_GL_FN(type, name)                                                  \
    p_##name = reinterpret_cast<type>(glfwGetProcAddress(#name));            \
    if (!p_##name) { std::cerr << "Missing OpenGL function: " #name "\n"; ok = false; }
    GL_FUNCTIONS(LOAD_GL_FN)
#undef LOAD_GL_FN
    return ok;
}

// ============================================================================
//  Constants & shared audio state
// ============================================================================
const int WINDOW_WIDTH  = 800;
const int WINDOW_HEIGHT = 600;
const int BUFFER_SIZE   = 512;   // Must be a power of 2 for the FFT
const int EQ_BANDS      = 32;

// Written by the audio thread, read by the render thread, guarded by g_audioMutex
std::mutex g_audioMutex;
float g_waveformBuffer[BUFFER_SIZE] = {};
float g_fftBands[EQ_BANDS] = {};

// VU meters: per-channel RMS from the audio thread (lock-free)
std::atomic<float> g_rmsLeft{0.0f};
std::atomic<float> g_rmsRight{0.0f};

// Needle positions (0 = rest, 1 = full scale). Render thread only.
float g_vuNeedleLeft  = 0.0f;
float g_vuNeedleRight = 0.0f;

// Current framebuffer size in pixels (updated every frame, so resizing works)
int g_fbWidth  = WINDOW_WIDTH;
int g_fbHeight = WINDOW_HEIGHT;

// ============================================================================
//  Colour helper
// ============================================================================
struct Color { float r, g, b, a; };

// Map a hue in [0, 1] to a fully saturated rainbow colour
Color rainbow(float hue, float alpha = 1.0f) {
    float h = hue * 6.0f;
    int i = (int)std::floor(h);
    float f = h - i;
    float q = 1.0f - f;
    switch (((i % 6) + 6) % 6) {
        case 0:  return {1.0f, f,    0.0f, alpha}; // Red to Yellow
        case 1:  return {q,    1.0f, 0.0f, alpha}; // Yellow to Green
        case 2:  return {0.0f, 1.0f, f,    alpha}; // Green to Cyan
        case 3:  return {0.0f, q,    1.0f, alpha}; // Cyan to Blue
        case 4:  return {f,    0.0f, 1.0f, alpha}; // Blue to Magenta
        default: return {1.0f, 0.0f, q,    alpha}; // Magenta to Red
    }
}

Color scaled(Color c, float k) { return {c.r * k, c.g * k, c.b * k, c.a}; }

// ============================================================================
//  Audio: FFT + capture callback
// ============================================================================

// In-place iterative radix-2 FFT (no allocations, safe for the audio thread)
void fft(std::complex<float>* x, int N) {
    for (int i = 1, j = 0; i < N; ++i) {           // bit-reversal permutation
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (int len = 2; len <= N; len <<= 1) {
        float ang = -2.0f * (float)M_PI / len;
        std::complex<float> wlen(std::cos(ang), std::sin(ang));
        for (int i = 0; i < N; i += len) {
            std::complex<float> w(1.0f, 0.0f);
            for (int k = 0; k < len / 2; ++k) {
                std::complex<float> u = x[i + k];
                std::complex<float> v = x[i + k + len / 2] * w;
                x[i + k]           = u + v;
                x[i + k + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

// Called by miniaudio's background thread
void audioCallback(ma_device* pDevice, void* pOutput, const void* pInput, ma_uint32 frameCount) {
    (void)pOutput; // Unused in capture-only mode
    if (pInput == nullptr || frameCount == 0) return;

    const float* in = (const float*)pInput;
    const unsigned int channels = pDevice->capture.channels;

    // 0. Per-channel RMS for the VU meters (before mixing down to mono)
    float sumL = 0.0f, sumR = 0.0f;
    for (ma_uint32 i = 0; i < frameCount; ++i) {
        float l = in[i * channels];
        float r = (channels > 1) ? in[i * channels + 1] : l;
        sumL += l * l;
        sumR += r * r;
    }
    g_rmsLeft.store(std::sqrt(sumL / frameCount));
    g_rmsRight.store(std::sqrt(sumR / frameCount));

    // 1. Rolling mono history of the most recent BUFFER_SIZE samples, so the
    //    scope and FFT always see a full window even with small audio periods
    static float history[BUFFER_SIZE] = {};
    int n = (int)std::min<ma_uint32>(frameCount, BUFFER_SIZE);
    std::memmove(history, history + n, (BUFFER_SIZE - n) * sizeof(float));
    const float* src = in + (frameCount - n) * channels;
    for (int i = 0; i < n; ++i) {
        float mono = 0.0f;
        for (unsigned int c = 0; c < channels; ++c) mono += src[i * channels + c];
        history[BUFFER_SIZE - n + i] = mono / channels;
    }

    // 2. Frequency domain (FFT for the EQ), with a Hann window
    static std::complex<float> fftBuf[BUFFER_SIZE];
    for (int i = 0; i < BUFFER_SIZE; ++i) {
        float window = 0.5f * (1.0f - std::cos(2.0f * (float)M_PI * i / (BUFFER_SIZE - 1)));
        fftBuf[i] = std::complex<float>(history[i] * window, 0.0f);
    }
    fft(fftBuf, BUFFER_SIZE);

    // Group FFT bins into EQ bands
    float bands[EQ_BANDS];
    const int binsPerBand = (BUFFER_SIZE / 2) / EQ_BANDS;
    for (int b = 0; b < EQ_BANDS; ++b) {
        float sum = 0.0f;
        for (int j = 0; j < binsPerBand; ++j) sum += std::abs(fftBuf[b * binsPerBand + j]);
        bands[b] = std::min(1.0f, (sum / binsPerBand) * 4.0f);   // gain for visual pop, clamp
    }

    // 3. Publish to the render thread
    std::lock_guard<std::mutex> lock(g_audioMutex);
    std::memcpy(g_waveformBuffer, history, sizeof(history));
    std::memcpy(g_fftBands, bands, sizeof(bands));
}

// ============================================================================
//  Renderer: one shader, one VBO, everything drawn as coloured triangles
// ============================================================================
static const char* kVertexShader = R"(#version 140
in vec2 aPos;
in vec4 aColor;
out vec4 vColor;
void main() {
    vColor = aColor;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)";

static const char* kFragmentShader = R"(#version 140
in vec4 vColor;
out vec4 fragColor;
void main() {
    fragColor = vColor;
}
)";

struct Vertex { float x, y; Color c; };

class Renderer {
public:
    bool init() {
        program_ = buildProgram();
        if (!program_) return false;

        glGenVertexArrays(1, &vao_);
        glBindVertexArray(vao_);
        glGenBuffers(1, &vbo_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, x));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, c));
        verts_.reserve(32768);
        return true;
    }

    void shutdown() {
        if (vbo_) glDeleteBuffers(1, &vbo_);
        if (vao_) glDeleteVertexArrays(1, &vao_);
        if (program_) glDeleteProgram(program_);
    }

    // --- primitives (coordinates are normalised device coords, -1..1) ---

    void triangle(Vertex a, Vertex b, Vertex c) {
        verts_.push_back(a); verts_.push_back(b); verts_.push_back(c);
    }

    // Corners in order: bottom-left, bottom-right, top-right, top-left
    void quad(Vertex bl, Vertex br, Vertex tr, Vertex tl) {
        triangle(bl, br, tr);
        triangle(bl, tr, tl);
    }

    void rect(float x0, float y0, float x1, float y1, Color c) {
        quad({x0, y0, c}, {x1, y0, c}, {x1, y1, c}, {x0, y1, c});
    }

    // Vertical gradient rectangle
    void rectGradient(float x0, float y0, float x1, float y1, Color bottom, Color top) {
        quad({x0, y0, bottom}, {x1, y0, bottom}, {x1, y1, top}, {x0, y1, top});
    }

    // A square that stays square on screen, centred at (cx, cy), half-size in pixels
    void squarePx(float cx, float cy, float halfPx, Color c) {
        float hx = halfPx * 2.0f / g_fbWidth, hy = halfPx * 2.0f / g_fbHeight;
        rect(cx - hx, cy - hy, cx + hx, cy + hy, c);
    }

    // Thick line built from two triangles; width is in pixels so it looks the
    // same at any window size (glLineWidth > 1 isn't available in core GL 3.x).
    void line(float x0, float y0, float x1, float y1, float widthPx, Color c0, Color c1) {
        float dxPx = (x1 - x0) * g_fbWidth  * 0.5f;
        float dyPx = (y1 - y0) * g_fbHeight * 0.5f;
        float len = std::sqrt(dxPx * dxPx + dyPx * dyPx);
        if (len < 1e-6f) return;
        float h = widthPx * 0.5f;
        float nx = -dyPx / len * h * 2.0f / g_fbWidth;   // perpendicular, back in NDC
        float ny =  dxPx / len * h * 2.0f / g_fbHeight;
        quad({x0 - nx, y0 - ny, c0}, {x1 - nx, y1 - ny, c1},
             {x1 + nx, y1 + ny, c1}, {x0 + nx, y0 + ny, c0});
    }

    void line(float x0, float y0, float x1, float y1, float widthPx, Color c) {
        line(x0, y0, x1, y1, widthPx, c, c);
    }

    void outline(float x0, float y0, float x1, float y1, float widthPx, Color c) {
        line(x0, y0, x1, y0, widthPx, c);
        line(x1, y0, x1, y1, widthPx, c);
        line(x1, y1, x0, y1, widthPx, c);
        line(x0, y1, x0, y0, widthPx, c);
    }

    // Upload everything queued this frame and draw it in one call
    void flush() {
        if (verts_.empty()) return;
        glUseProgram(program_);
        glBindVertexArray(vao_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        // Re-specifying the whole buffer each frame lets the driver avoid stalls
        glBufferData(GL_ARRAY_BUFFER, verts_.size() * sizeof(Vertex), verts_.data(), GL_STREAM_DRAW);
        glDrawArrays(GL_TRIANGLES, 0, (GLsizei)verts_.size());
        verts_.clear();
    }

private:
    static GLuint compile(GLenum type, const char* src) {
        GLuint s = glCreateShader(type);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetShaderInfoLog(s, sizeof(log), nullptr, log);
            std::cerr << "Shader compile error:\n" << log << "\n";
            glDeleteShader(s);
            return 0;
        }
        return s;
    }

    static GLuint buildProgram() {
        GLuint vs = compile(GL_VERTEX_SHADER, kVertexShader);
        GLuint fs = compile(GL_FRAGMENT_SHADER, kFragmentShader);
        if (!vs || !fs) return 0;

        GLuint p = glCreateProgram();
        glAttachShader(p, vs);
        glAttachShader(p, fs);
        glBindAttribLocation(p, 0, "aPos");      // GLSL 1.40 has no layout(location)
        glBindAttribLocation(p, 1, "aColor");
        glBindFragDataLocation(p, 0, "fragColor");
        glLinkProgram(p);
        glDeleteShader(vs);
        glDeleteShader(fs);

        GLint ok = 0;
        glGetProgramiv(p, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[1024];
            glGetProgramInfoLog(p, sizeof(log), nullptr, log);
            std::cerr << "Shader link error:\n" << log << "\n";
            glDeleteProgram(p);
            return 0;
        }
        return p;
    }

    GLuint program_ = 0, vao_ = 0, vbo_ = 0;
    std::vector<Vertex> verts_;
};

// ============================================================================
//  Oscilloscope & EQ
// ============================================================================
void drawOscilloscope(Renderer& r, const float* wave) {
    // Subtle dividing centre line
    r.line(-1.0f, 0.0f, 1.0f, 0.0f, 1.0f, {0.12f, 0.12f, 0.15f, 1.0f});

    // Waveform in the top half, rainbow left-to-right
    float prevX = 0, prevY = 0;
    Color prevC{};
    for (int i = 0; i < BUFFER_SIZE; ++i) {
        float t = (float)i / (BUFFER_SIZE - 1);
        float x = -1.0f + 2.0f * t;
        float y = wave[i] * 0.45f + 0.5f;
        Color c = rainbow(t);
        if (i > 0) r.line(prevX, prevY, x, y, 3.0f, prevC, c);
        prevX = x; prevY = y; prevC = c;
    }
}

void drawEQGraph(Renderer& r, const float* bands) {
    const float spacing = 0.01f;
    const float barWidth = (2.0f - spacing * (EQ_BANDS + 1)) / EQ_BANDS;

    for (int i = 0; i < EQ_BANDS; ++i) {
        float xLeft  = -1.0f + spacing + i * (barWidth + spacing);
        float xRight = xLeft + barWidth;
        float yBottom = -1.0f;
        float yTop = yBottom + bands[i];

        // Rainbow right-to-left; darker at the base for depth
        Color top = rainbow((float)(EQ_BANDS - 1 - i) / (EQ_BANDS - 1));
        r.rectGradient(xLeft, yBottom, xRight, yTop, scaled(top, 0.4f), top);
    }
}

// ============================================================================
//  VU meters
// ============================================================================

// Scale runs from -20 VU to +3 VU. 0 VU is aligned to VU_REF_DBFS.
const float VU_MIN = -20.0f;
const float VU_MAX = 3.0f;
const float VU_REF_DBFS = -9.0f;
const float VU_SWEEP = 0.8f;   // half-sweep of the needle in radians (~46 degrees)

// Classic VU dials are linear in *amplitude*, not dB, which is why the low end
// is squashed and 0 VU sits about two-thirds of the way across.
float vuToDial(float vu) {
    float a    = std::pow(10.0f, vu / 20.0f);
    float aMin = std::pow(10.0f, VU_MIN / 20.0f);
    float aMax = std::pow(10.0f, VU_MAX / 20.0f);
    return std::clamp((a - aMin) / (aMax - aMin), 0.0f, 1.0f);
}

float rmsToDial(float rms) {
    float dbfs = 20.0f * std::log10(rms + 1e-9f);
    return vuToDial(dbfs - VU_REF_DBFS);
}

// Needle ballistics: quick-ish rise, slower fall, frame-rate independent
void updateVUMeters(float dt) {
    auto step = [dt](float& needle, float target) {
        float tau = (target > needle) ? 0.06f : 0.18f;   // seconds
        needle += (target - needle) * (1.0f - std::exp(-dt / tau));
    };
    step(g_vuNeedleLeft,  rmsToDial(g_rmsLeft.load()));
    step(g_vuNeedleRight, rmsToDial(g_rmsRight.load()));
}

// One analogue-style meter. (cx, bottom) is the centre-bottom of the face.
void drawVUMeter(Renderer& r, float cx, float bottom, float faceW, float faceH, float needle) {
    const float xs = (float)g_fbHeight / g_fbWidth;   // keeps the arc circular
    const float pivotY = bottom + faceH * 0.08f;
    const float R = faceH * 0.80f;
    const float zeroT = vuToDial(0.0f);

    auto dialPoint = [&](float t, float radius, float& x, float& y) {
        float ang = -VU_SWEEP + t * 2.0f * VU_SWEEP;   // 0 = straight up
        x = cx + radius * std::sin(ang) * xs;
        y = pivotY + radius * std::cos(ang);
    };

    const Color scaleGrey{0.75f, 0.75f, 0.80f, 1.0f};
    const Color scaleRed {1.00f, 0.15f, 0.15f, 1.0f};

    float left = cx - faceW * 0.5f, right = cx + faceW * 0.5f, top = bottom + faceH;

    // Face (translucent so the bars show through) and bezel
    r.rect(left, bottom, right, top, {0.05f, 0.05f, 0.07f, 0.78f});
    r.outline(left, bottom, right, top, 2.0f, {0.35f, 0.35f, 0.42f, 1.0f});

    // Scale arc: grey up to 0 VU, red above it
    const int SEGS = 48;
    for (int pass = 0; pass < 2; ++pass) {
        float t0 = pass == 0 ? 0.0f : zeroT;
        float t1 = pass == 0 ? zeroT : 1.0f;
        Color c = pass == 0 ? scaleGrey : scaleRed;
        float px, py;
        dialPoint(t0, R, px, py);
        for (int i = 1; i <= SEGS; ++i) {
            float x, y;
            dialPoint(t0 + (t1 - t0) * i / SEGS, R, x, y);
            r.line(px, py, x, y, 3.0f, c);
            px = x; py = y;
        }
    }

    // Tick marks at the traditional VU positions
    const float ticks[] = { -20, -10, -7, -5, -3, -2, -1, 0, 1, 2, 3 };
    for (float vu : ticks) {
        float t = vuToDial(vu);
        float len = (vu == 0.0f || vu == -20.0f || vu == 3.0f) ? 0.14f : 0.08f;
        float x0, y0, x1, y1;
        dialPoint(t, R, x0, y0);
        dialPoint(t, R * (1.0f - len), x1, y1);
        r.line(x0, y0, x1, y1, 2.0f, vu > 0.0f ? scaleRed : scaleGrey);
    }

    // Needle: warm white, red in the red zone
    bool hot = needle > zeroT;
    float nx, ny;
    dialPoint(needle, R * 1.04f, nx, ny);
    r.line(cx, pivotY, nx, ny, 2.5f,
           hot ? Color{1.0f, 0.3f, 0.25f, 1.0f} : Color{1.0f, 0.92f, 0.75f, 1.0f});

    // Pivot cap
    r.squarePx(cx, pivotY, faceH * 0.04f * g_fbHeight * 0.5f, {0.2f, 0.2f, 0.25f, 1.0f});

    // Peak LED in the top-right corner
    r.squarePx(right - faceW * 0.06f, top - faceH * 0.1f, faceH * 0.05f * g_fbHeight * 0.5f,
               hot ? Color{1.0f, 0.1f, 0.1f, 1.0f} : Color{0.25f, 0.05f, 0.05f, 1.0f});
}

void drawVUMeters(Renderer& r) {
    // Sit over the bar graph (which fills y = -1..0): left channel, right channel
    const float faceW = 0.62f, faceH = 0.48f, bottom = -0.55f;
    drawVUMeter(r, -0.45f, bottom, faceW, faceH, g_vuNeedleLeft);
    drawVUMeter(r,  0.45f, bottom, faceW, faceH, g_vuNeedleRight);
}

// ============================================================================
//  main
// ============================================================================
int main() {
    // ---- 1. Find the desktop audio monitor ----
    ma_context context;
    if (ma_context_init(NULL, 0, NULL, &context) != MA_SUCCESS) {
        std::cerr << "Failed to initialize miniaudio context.\n";
        return -1;
    }

    ma_device_info* pCaptureDeviceInfos;
    ma_uint32 captureDeviceCount;
    if (ma_context_get_devices(&context, NULL, NULL, &pCaptureDeviceInfos, &captureDeviceCount) != MA_SUCCESS) {
        std::cerr << "Failed to retrieve audio devices.\n";
        ma_context_uninit(&context);
        return -1;
    }

    ma_device_id* pSelectedDeviceID = NULL;
    std::cout << "Available Capture Devices:\n";
    for (ma_uint32 i = 0; i < captureDeviceCount; ++i) {
        std::string deviceName(pCaptureDeviceInfos[i].name);
        std::cout << " [" << i << "] " << deviceName << "\n";

        // Linux monitors usually contain "monitor", "Monitor", or "Loopback"
        if (deviceName.find("monitor")  != std::string::npos ||
            deviceName.find("Monitor")  != std::string::npos ||
            deviceName.find("Loopback") != std::string::npos) {
            pSelectedDeviceID = &pCaptureDeviceInfos[i].id;
            std::cout << "   --> Found and auto-selected desktop monitor!\n";
            break;
        }
    }

    // ---- 2. Start audio capture ----
    ma_device_config deviceConfig = ma_device_config_init(ma_device_type_capture);
    deviceConfig.capture.format   = ma_format_f32;
    deviceConfig.capture.channels = 2;
    deviceConfig.sampleRate       = 44100;
    deviceConfig.dataCallback     = audioCallback;

    if (pSelectedDeviceID != NULL) {
        deviceConfig.capture.pDeviceID = pSelectedDeviceID;
    } else {
        std::cout << "No system monitor detected. Falling back to default microphone.\n";
    }

    ma_device device;
    if (ma_device_init(&context, &deviceConfig, &device) != MA_SUCCESS) {
        std::cerr << "Failed to open audio device.\n";
        ma_context_uninit(&context);
        return -1;
    }

    if (ma_device_start(&device) != MA_SUCCESS) {
        std::cerr << "Failed to start audio listening engine.\n";
        ma_device_uninit(&device);
        ma_context_uninit(&context);
        return -1;
    }

    // ---- 3. Window + OpenGL 3.1 context ----
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW.\n";
        ma_device_uninit(&device);
        ma_context_uninit(&context);
        return -1;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_SAMPLES, 4);   // 4x MSAA for smooth lines and arcs

    GLFWwindow* window = glfwCreateWindow(WINDOW_WIDTH, WINDOW_HEIGHT, "Auto-Routed Audio Visualizer", NULL, NULL);
    if (!window) {
        std::cerr << "Failed to create an OpenGL 3.1 window.\n";
        glfwTerminate();
        ma_device_uninit(&device);
        ma_context_uninit(&context);
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);   // vsync

    Renderer renderer;
    if (!loadGLFunctions() || !renderer.init()) {
        std::cerr << "OpenGL 3.1 setup failed.\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        ma_device_uninit(&device);
        ma_context_uninit(&context);
        return -1;
    }
    std::cout << "OpenGL " << glGetString(GL_VERSION) << " on " << glGetString(GL_RENDERER) << "\n";

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    // ---- 4. Main loop ----
    float wave[BUFFER_SIZE];
    float bands[EQ_BANDS];
    double lastTime = glfwGetTime();

    while (!glfwWindowShouldClose(window)) {
        double now = glfwGetTime();
        float dt = (float)(now - lastTime);
        lastTime = now;

        glfwGetFramebufferSize(window, &g_fbWidth, &g_fbHeight);
        if (g_fbWidth == 0 || g_fbHeight == 0) {   // minimised
            glfwPollEvents();
            continue;
        }
        glViewport(0, 0, g_fbWidth, g_fbHeight);

        {   // Snapshot the audio data so the audio thread is never blocked for long
            std::lock_guard<std::mutex> lock(g_audioMutex);
            std::memcpy(wave, g_waveformBuffer, sizeof(wave));
            std::memcpy(bands, g_fftBands, sizeof(bands));
        }
        updateVUMeters(dt);

        glClearColor(0.04f, 0.04f, 0.06f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        drawOscilloscope(renderer, wave);
        drawEQGraph(renderer, bands);
        drawVUMeters(renderer);      // queued last so they sit on top of the bars
        renderer.flush();

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // ---- Cleanup ----
    renderer.shutdown();
    glfwDestroyWindow(window);
    glfwTerminate();
    ma_device_uninit(&device);
    ma_context_uninit(&context);
    return 0;
}
