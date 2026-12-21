// Audio visualizer for the Linux desktop — OpenGL 3.1 + JACK version.
//
// Build:
//   g++ -std=c++17 -O2 vumetresOGL3_1.cxx -o vumetres_jack -lglfw -lGL -ljack -lm -lpthread -ldl
//
// Usage:
//   ./vumetres_jack                   follow whatever is playing to the speakers
//                                     (sources feeding the physical playback ports
//                                     are auto-connected, including ones that
//                                     appear later)
//   ./vumetres_jack --capture         listen to the physical capture ports (mic / line in)
//   ./vumetres_jack PORT [PORT]       connect the given source ports to left / right,
//                                     e.g. ./vumetres_jack "Firefox:output_FL" "Firefox:output_FR"
//   ./vumetres_jack --manual          just create the ports; wire them yourself
//                                     (qjackctl, Carla, qpwgraph, jack_connect ...)
//
// Works with a real JACK server (jackd / jack2) and with PipeWire's JACK layer
// (run it as `pw-jack ./vumetres_jack` if libjack isn't PipeWire's by default).
//
// Audio: the JACK process callback only copies samples into a lock-free ring
// buffer (no locks, no allocation, no FFT on the real-time thread). The render
// thread drains the ring each frame and does the RMS / FFT work itself.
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
#include <string>
#include <cstring>
#include <cstddef>
#include <cerrno>
#include <algorithm>

#define GLFW_INCLUDE_GLEXT          // pulls in <GL/glext.h> for the PFNGL...PROC types
#include <GLFW/glfw3.h>

#include <jack/jack.h>
#include <jack/ringbuffer.h>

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

// JACK client state. The ports and ring are set up before jack_activate()
// and never change afterwards, so the process callback can read them freely.
jack_client_t*     g_jackClient = nullptr;
jack_port_t*       g_inL = nullptr;
jack_port_t*       g_inR = nullptr;
jack_ringbuffer_t* g_ring = nullptr;          // interleaved stereo float frames
std::atomic<bool>  g_jackShutdown{false};     // server went away
std::atomic<bool>  g_graphChanged{false};     // connections changed -> rescan
std::atomic<unsigned> g_droppedPeriods{0};    // ring full (render thread stalled)

// Per-channel RMS for the VU meters, computed on the render thread
float g_rmsLeft  = 0.0f;
float g_rmsRight = 0.0f;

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
//  Audio: FFT + JACK client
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

// ---- JACK real-time thread: copy samples into the ring, nothing else ----
static int jackProcess(jack_nframes_t nframes, void*) {
    const float* L = (const float*)jack_port_get_buffer(g_inL, nframes);
    const float* R = (const float*)jack_port_get_buffer(g_inR, nframes);

    const size_t frameBytes = 2 * sizeof(float);
    if (jack_ringbuffer_write_space(g_ring) < nframes * frameBytes) {
        g_droppedPeriods.fetch_add(1, std::memory_order_relaxed);   // render thread behind
        return 0;
    }

    // Interleave straight into the ring's free space (it may wrap in two parts)
    jack_ringbuffer_data_t vec[2];
    jack_ringbuffer_get_write_vector(g_ring, vec);
    jack_nframes_t done = 0;
    for (int part = 0; part < 2 && done < nframes; ++part) {
        float* dst = (float*)vec[part].buf;
        jack_nframes_t room = (jack_nframes_t)(vec[part].len / frameBytes);
        jack_nframes_t n = std::min(room, nframes - done);
        for (jack_nframes_t i = 0; i < n; ++i) {
            dst[2 * i]     = L[done + i];
            dst[2 * i + 1] = R[done + i];
        }
        done += n;
        // The ring size is a power of two and every write/read moves by whole
        // frames, so no frame ever straddles the wrap point.
    }
    jack_ringbuffer_write_advance(g_ring, done * frameBytes);
    return 0;
}

static void jackShutdown(void*) { g_jackShutdown = true; }

static void jackPortConnect(jack_port_id_t, jack_port_id_t, int, void*) { g_graphChanged = true; }

// ---- Render thread: drain the ring, update RMS, scope history and EQ bands ----
void pullAudio(float dt, float* wave, float* bands) {
    static float history[BUFFER_SIZE] = {};
    static float silentFor = 0.0f;

    float chunk[2 * 1024];
    double sumL = 0.0, sumR = 0.0;
    size_t total = 0;

    size_t avail;
    while ((avail = jack_ringbuffer_read_space(g_ring) / (2 * sizeof(float))) > 0) {
        size_t n = std::min<size_t>(avail, 1024);
        jack_ringbuffer_read(g_ring, (char*)chunk, n * 2 * sizeof(float));

        for (size_t i = 0; i < n; ++i) {
            float l = chunk[2 * i], r = chunk[2 * i + 1];
            sumL += l * l;
            sumR += r * r;
        }

        // Rolling mono history of the most recent BUFFER_SIZE samples
        int keep = (int)std::min<size_t>(n, BUFFER_SIZE);
        std::memmove(history, history + keep, (BUFFER_SIZE - keep) * sizeof(float));
        const float* src = chunk + (n - keep) * 2;
        for (int i = 0; i < keep; ++i)
            history[BUFFER_SIZE - keep + i] = 0.5f * (src[2 * i] + src[2 * i + 1]);

        total += n;
    }

    // 0. RMS for the VU meters. A video frame can land between two JACK periods
    //    and get no samples; keep the last value then, unless the stream has
    //    genuinely stopped (transport idle, client disconnected...)
    if (total > 0) {
        g_rmsLeft  = (float)std::sqrt(sumL / total);
        g_rmsRight = (float)std::sqrt(sumR / total);
        silentFor = 0.0f;
    } else if ((silentFor += dt) > 0.25f) {
        g_rmsLeft = g_rmsRight = 0.0f;
        std::fill(history, history + BUFFER_SIZE, 0.0f);
    }

    std::memcpy(wave, history, sizeof(history));

    // 1. Frequency domain (FFT for the EQ), with a Hann window
    static std::complex<float> fftBuf[BUFFER_SIZE];
    for (int i = 0; i < BUFFER_SIZE; ++i) {
        float window = 0.5f * (1.0f - std::cos(2.0f * (float)M_PI * i / (BUFFER_SIZE - 1)));
        fftBuf[i] = std::complex<float>(history[i] * window, 0.0f);
    }
    fft(fftBuf, BUFFER_SIZE);

    // Group FFT bins into EQ bands
    const int binsPerBand = (BUFFER_SIZE / 2) / EQ_BANDS;
    for (int b = 0; b < EQ_BANDS; ++b) {
        float sum = 0.0f;
        for (int j = 0; j < binsPerBand; ++j) sum += std::abs(fftBuf[b * binsPerBand + j]);
        bands[b] = std::min(1.0f, (sum / binsPerBand) * 4.0f);   // gain for visual pop, clamp
    }
}

// ---- Port wiring ----
static void connectTo(const char* source, jack_port_t* dest) {
    int rc = jack_connect(g_jackClient, source, jack_port_name(dest));
    if (rc == 0)
        std::cout << "  connected " << source << " -> " << jack_port_name(dest) << "\n";
    else if (rc != EEXIST)
        std::cerr << "  could not connect " << source << " -> " << jack_port_name(dest) << "\n";
}

// Connect everything that feeds the physical playback ports (i.e. what you hear)
// to our inputs: playback port 1 -> left, playback port 2 -> right.
static bool followPlayback() {
    const char** playback = jack_get_ports(g_jackClient, nullptr, JACK_DEFAULT_AUDIO_TYPE,
                                           JackPortIsPhysical | JackPortIsInput);
    if (!playback || !playback[0]) {
        if (playback) jack_free(playback);
        return false;
    }

    const std::string ourPrefix = std::string(jack_get_client_name(g_jackClient)) + ":";
    jack_port_t* ours[2] = { g_inL, g_inR };
    bool any = false;
    for (int ch = 0; ch < 2; ++ch) {
        const char* name = playback[ch] ? playback[ch] : playback[0];  // mono output: mirror
        jack_port_t* p = jack_port_by_name(g_jackClient, name);
        if (!p) continue;
        const char** sources = jack_port_get_all_connections(g_jackClient, p);
        if (!sources) continue;
        for (int i = 0; sources[i]; ++i) {
            if (std::strncmp(sources[i], ourPrefix.c_str(), ourPrefix.size()) == 0) continue;
            connectTo(sources[i], ours[ch]);
            any = true;
        }
        jack_free(sources);
    }
    jack_free(playback);
    return any;
}

// Connect the physical capture ports (mic / line in) to our inputs
static bool connectCapture() {
    const char** capture = jack_get_ports(g_jackClient, nullptr, JACK_DEFAULT_AUDIO_TYPE,
                                          JackPortIsPhysical | JackPortIsOutput);
    if (!capture || !capture[0]) {
        if (capture) jack_free(capture);
        return false;
    }
    connectTo(capture[0], g_inL);
    connectTo(capture[1] ? capture[1] : capture[0], g_inR);
    jack_free(capture);
    return true;
}

enum class WiringMode { FollowPlayback, Capture, Explicit, Manual };

static bool startJack(int argc, char** argv, WiringMode& mode) {
    std::vector<std::string> explicitPorts;
    mode = WiringMode::FollowPlayback;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--capture")      mode = WiringMode::Capture;
        else if (a == "--manual")  mode = WiringMode::Manual;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: " << argv[0] << " [--capture | --manual | SOURCE_PORT [SOURCE_PORT]]\n";
            std::exit(0);
        } else explicitPorts.push_back(a);
    }
    if (!explicitPorts.empty()) mode = WiringMode::Explicit;

    jack_status_t status;
    g_jackClient = jack_client_open("vumetres", JackNoStartServer, &status);
    if (!g_jackClient) {
        std::cerr << "Could not connect to a JACK server (status 0x" << std::hex << status << std::dec
                  << "). Is jackd or PipeWire's JACK running? Try: pw-jack " << argv[0] << "\n";
        return false;
    }
    if (status & JackNameNotUnique)
        std::cout << "JACK client name taken, using '" << jack_get_client_name(g_jackClient) << "'\n";

    g_inL = jack_port_register(g_jackClient, "in_L", JACK_DEFAULT_AUDIO_TYPE, JackPortIsInput, 0);
    g_inR = jack_port_register(g_jackClient, "in_R", JACK_DEFAULT_AUDIO_TYPE, JackPortIsInput, 0);
    if (!g_inL || !g_inR) {
        std::cerr << "Could not register JACK input ports.\n";
        return false;
    }

    // ~0.35 s of stereo audio at 48 kHz: plenty of slack for a slow video frame.
    // jack_ringbuffer_create rounds up to a power of two, a multiple of 8 bytes.
    g_ring = jack_ringbuffer_create(16384 * 2 * sizeof(float));
    if (!g_ring) {
        std::cerr << "Could not allocate the audio ring buffer.\n";
        return false;
    }
    jack_ringbuffer_mlock(g_ring);   // keep it out of swap: the RT thread touches it

    jack_set_process_callback(g_jackClient, jackProcess, nullptr);
    jack_set_port_connect_callback(g_jackClient, jackPortConnect, nullptr);
    jack_on_shutdown(g_jackClient, jackShutdown, nullptr);

    if (jack_activate(g_jackClient) != 0) {
        std::cerr << "Could not activate the JACK client.\n";
        return false;
    }
    std::cout << "JACK client '" << jack_get_client_name(g_jackClient) << "' running at "
              << jack_get_sample_rate(g_jackClient) << " Hz, "
              << jack_get_buffer_size(g_jackClient) << " frames/period\n";

    // Ports can only be connected once the client is active
    switch (mode) {
        case WiringMode::Explicit:
            connectTo(explicitPorts[0].c_str(), g_inL);
            connectTo((explicitPorts.size() > 1 ? explicitPorts[1] : explicitPorts[0]).c_str(), g_inR);
            break;
        case WiringMode::Capture:
            if (!connectCapture()) std::cout << "No physical capture ports found.\n";
            break;
        case WiringMode::FollowPlayback:
            if (!followPlayback())
                std::cout << "Nothing is playing to the speakers yet; will connect to new "
                             "sources as they appear.\n";
            break;
        case WiringMode::Manual:
            std::cout << "Manual mode: connect sources to " << jack_port_name(g_inL)
                      << " and " << jack_port_name(g_inR) << " yourself.\n";
            break;
    }
    g_graphChanged = false;   // our own connects fired the callback; nothing new
    return true;
}

static void stopJack() {
    if (g_jackClient) {
        if (!g_jackShutdown) jack_deactivate(g_jackClient);
        jack_client_close(g_jackClient);
        g_jackClient = nullptr;
    }
    if (g_ring) { jack_ringbuffer_free(g_ring); g_ring = nullptr; }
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
        const float WAVE_GAIN = 3.0f;
        float y = std::clamp (wave[i] * WAVE_GAIN, -1.0f, 1.0f) * 0.45f + 0.5f;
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
const float VU_REF_DBFS = -20.0f;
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
    step(g_vuNeedleLeft,  rmsToDial(g_rmsLeft));
    step(g_vuNeedleRight, rmsToDial(g_rmsRight));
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
int main(int argc, char** argv) {
    // ---- 1. JACK client ----
    WiringMode mode;
    if (!startJack(argc, argv, mode)) {
        stopJack();
        return -1;
    }

    // ---- 2. Window + OpenGL 3.1 context ----
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW.\n";
        stopJack();
        return -1;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_SAMPLES, 4);   // 4x MSAA for smooth lines and arcs

    GLFWwindow* window = glfwCreateWindow(WINDOW_WIDTH, WINDOW_HEIGHT, "JACK Audio Visualizer", NULL, NULL);
    if (!window) {
        std::cerr << "Failed to create an OpenGL 3.1 window.\n";
        glfwTerminate();
        stopJack();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);   // vsync

    Renderer renderer;
    if (!loadGLFunctions() || !renderer.init()) {
        std::cerr << "OpenGL 3.1 setup failed.\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        stopJack();
        return -1;
    }
    std::cout << "OpenGL " << glGetString(GL_VERSION) << " on " << glGetString(GL_RENDERER) << "\n";

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    // ---- 3. Main loop ----
    float wave[BUFFER_SIZE];
    float bands[EQ_BANDS];
    double lastTime = glfwGetTime();
    double lastRescan = 0.0;

    while (!glfwWindowShouldClose(window)) {
        if (g_jackShutdown) {
            std::cerr << "JACK server shut down; exiting.\n";
            break;
        }

        double now = glfwGetTime();
        float dt = (float)(now - lastTime);
        lastTime = now;

        // New player started, or routing changed: pick up new speaker sources.
        // Throttled so a burst of connection events causes a single rescan.
        if (mode == WiringMode::FollowPlayback && g_graphChanged && now - lastRescan > 0.3) {
            g_graphChanged = false;
            lastRescan = now;
            followPlayback();
        }

        // Always drain the ring, even when minimised, so it never backs up
        pullAudio(dt, wave, bands);
        updateVUMeters(dt);

        glfwGetFramebufferSize(window, &g_fbWidth, &g_fbHeight);
        if (g_fbWidth == 0 || g_fbHeight == 0) {   // minimised
            glfwWaitEventsTimeout(0.05);
            continue;
        }
        glViewport(0, 0, g_fbWidth, g_fbHeight);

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
    stopJack();
    return 0;
}
