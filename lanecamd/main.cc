// lanecamd: a side / rear "lane camera" turned into a radar-like object list.
//
//   lanecam (ESP32-CAM, JPEG over UDP, lanecam README)  ->  JPEG decode  ->  road-user detector (the BDD100K
//   YOLO11n of signd --lights-road-users, ncnn on the CPU)  ->  flat-ground position of every box in the camera's
//   own frame  ->  tracks with a relative velocity  ->  `objects` messages of the vehicle input API
//   (roadsense docs/VEHICLE_API.md 5.7: kind "camera", x_m along the boresight, y_m to the left, vx/vy relative).
//
// One process per camera. Proof of concept: pinhole camera without lens distortion, flat road, greedy tracker.
// Output: one JSON line per analysed frame on stdout (--print), POSTed to --post http://host:port/path, and the
// newest frame / message in --rundir (lanecam-<name>.jpg, lanecam-<name>.json) for looking at it.
//
//   lanecamd --camera 10.42.0.172 --name lane_l --focal 600 --height 0.9 --pitch 5 --models DIR
//   ... --mount 2.0,0.95,172 --side left   adds the lane guard (key "lane_guard": clear | closing | occupied)
//   lanecamd --image road.jpg ...        one picture instead of the camera (detector check), prints the boxes
//   lanecamd --images DIR ...            a recorded sequence of <timestamp_ns>.jpg through detector and tracker
//   ... --realtime --post URL            the same at the recorded pace, posted like a live camera (integration test)
//
// Build (no CMake target yet), on a phone with the ncnn tree N of roadsense scripts/build-ncnn.sh, B = N/build:
//   g++ -O2 -mcpu=native -std=c++17 -fopenmp -isystem N/src -isystem B/src lanecamd/main.cc -o lanecamd B/src/libncnn.a \
//     -Wl,--start-group B/glslang/SPIRV/libSPIRV.a B/glslang/glslang/lib{glslang,MachineIndependent,GenericCodeGen}.a \
//     B/glslang/glslang/OSDependent/Unix/libOSDependent.a B/glslang/glslang/libglslang-default-resource-limits.a \
//     -Wl,--end-group -ljpeg -ldl -lpthread
// Measured 2026-12-19 on poco2 (SDM845, 2 big cores): camera 30 fps in, 14.7 Hz analysed, 66 ms per frame,
// message 137 ms after capture. Positions and speeds are not validated against a real scene yet.
#include <arpa/inet.h>
#include <dirent.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sched.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <jpeglib.h>

#include "net.h"

namespace {

using Clock = std::chrono::steady_clock;
std::atomic<bool> g_run{true};
void on_signal(int) { g_run = false; }
int64_t mono_us() { return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count(); }

struct Options {
    std::string camera, name = "lane", models = "/var/lib/roadsense/models", image, images, post, rundir = "/run/lanecam", cpus = "4-7";
    int port = 5000, in_w = 640, in_h = 384, threads = 2, fs = 10, q = 10;
    double focal = 600, cx = -1, cy = -1;      // px at the frame the camera sends; cx/cy default to the centre
    double height = 0.9, pitch_deg = 0;        // lens above the road (m), boresight below the horizon (deg)
    double roi_top = -1;                       // first row of the analysed band as a share of the height (-1: centred)
    double thr = 0.30, nms = 0.5, max_hz = 15, max_range = 60;
    bool print = false, verbose = false, realtime = false;
    // Lane guard: the camera's place in the car (ISO 8855: origin under the rear axle, x forward, y left; yaw of the
    // boresight, 180 = straight back) and the adjacent lane it watches.
    double mount_x = 0, mount_y = 0, mount_yaw_deg = 180;
    std::string side;                          // "left" | "right"; empty: no lane guard
    double lane_near = 1.4, lane_far = 5.0;    // the adjacent lane, m from the car's centre line
    double zone_front = 3.0, zone_rear = -6.0; // "occupied": a vehicle between these x (car frame)
    double guard_range = 40, guard_ttc = 4.0;  // "closing": further back, reaching the zone within guard_ttc s
};

// ── JPEG -> RGB ──────────────────────────────────────────────────────────────────────────────────────────────
struct JpegErr { jpeg_error_mgr pub; jmp_buf jb; };
void jpeg_fail(j_common_ptr c) { longjmp(reinterpret_cast<JpegErr *>(c->err)->jb, 1); }
bool decode_rgb(const uint8_t *d, size_t n, std::vector<uint8_t> &rgb, int &w, int &h) {
    jpeg_decompress_struct c;
    JpegErr e;
    c.err = jpeg_std_error(&e.pub);
    e.pub.error_exit = jpeg_fail;
    e.pub.output_message = [](j_common_ptr) {};
    if (setjmp(e.jb)) { jpeg_destroy_decompress(&c); return false; }
    jpeg_create_decompress(&c);
    jpeg_mem_src(&c, d, n);
    jpeg_read_header(&c, TRUE);
    c.out_color_space = JCS_RGB;
    c.dct_method = JDCT_IFAST;
    jpeg_start_decompress(&c);
    w = c.output_width, h = c.output_height;
    rgb.resize(size_t(w) * h * 3);
    while (c.output_scanline < c.output_height) {
        JSAMPROW row = rgb.data() + size_t(c.output_scanline) * w * 3;
        jpeg_read_scanlines(&c, &row, 1);
    }
    jpeg_finish_decompress(&c);
    jpeg_destroy_decompress(&c);
    return true;
}

// ── lanecam UDP subscriber ───────────────────────────────────────────────────────────────────────────────────
#pragma pack(push, 1)
struct LcHdr { uint16_t magic; uint8_t ver, cam; uint32_t seq, len; uint16_t idx, cnt; uint32_t cap_age_us, hello_age_us; uint64_t hello_host_us; };
#pragma pack(pop)

struct Frame { std::vector<uint8_t> jpeg; uint32_t seq = 0; int64_t t_capture_us = 0; double rtt_ms = 0; };

class Lanecam {
public:
    bool open(const std::string &host, int port, int fs, int q) {
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET, hints.ai_socktype = SOCK_DGRAM;
        if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) || !res) return false;
        fd_ = socket(AF_INET, SOCK_DGRAM, 0);
        int rb = 1 << 20;
        setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &rb, sizeof rb);
        const bool ok = connect(fd_, res->ai_addr, res->ai_addrlen) == 0;
        freeaddrinfo(res);
        timeval tv{0, 100000};
        setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        snprintf(opts_, sizeof opts_, " fs=%d q=%d", fs, q);
        return ok;
    }
    // The newest complete frame: blocks up to timeout, then keeps draining what is already queued so that a slow
    // consumer always gets the latest picture.
    bool next(Frame &out, double timeout_s) {
        const int64_t end = mono_us() + int64_t(timeout_s * 1e6);
        bool have = false;
        for (;;) {
            const int64_t now = mono_us();
            if (now - last_hello_ >= 200000) {
                char b[96];
                const int n = snprintf(b, sizeof b, "LCHELLO %lld%s", (long long)now, opts_);
                (void)!send(fd_, b, n, 0);
                last_hello_ = now;
            }
            if (now >= end && !have) return false;
            uint8_t d[2048];
            const ssize_t n = recv(fd_, d, sizeof d, have ? MSG_DONTWAIT : 0);
            if (n < 0) { if (have) return true; continue; }
            if (size_t(n) < sizeof(LcHdr)) continue;
            LcHdr h;
            memcpy(&h, d, sizeof h);
            if (h.magic != 0x434C || !h.cnt || h.len > (4u << 20) || h.idx >= h.cnt) continue;
            if (!cur_ || h.seq != seq_) {
                cur_ = true, seq_ = h.seq, got_ = 0;
                buf_.assign(h.len, 0), seen_.assign(h.cnt, 0);
                const int64_t t = mono_us();
                rtt_ms_ = (t - int64_t(h.hello_host_us) - h.hello_age_us) / 1000.0;
                // Capture time on this host's clock: arrival less the frame's age at sending less half the round trip.
                t_cap_ = t - h.cap_age_us - int64_t(std::max(0.0, std::min(rtt_ms_, 100.0)) * 500);
            }
            const size_t off = size_t(h.idx) * 1400, m = size_t(n) - sizeof(LcHdr);
            if (off + m > buf_.size() || seen_[h.idx]) continue;
            memcpy(buf_.data() + off, d + sizeof(LcHdr), m);
            seen_[h.idx] = 1;
            if (++got_ == h.cnt) {
                out.jpeg = buf_, out.seq = seq_, out.t_capture_us = t_cap_, out.rtt_ms = rtt_ms_;
                have = true, cur_ = false;
                ++frames;
            }
        }
    }
    uint64_t frames = 0;

private:
    int fd_ = -1;
    char opts_[48] = "";
    int64_t last_hello_ = 0, t_cap_ = 0;
    bool cur_ = false;
    uint32_t seq_ = 0;
    uint16_t got_ = 0;
    double rtt_ms_ = 0;
    std::vector<uint8_t> buf_, seen_;
};

// ── detector ─────────────────────────────────────────────────────────────────────────────────────────────────
struct Det { float x0, y0, x1, y1, score; int cls; };
const char *kBdd[] = {"person", "rider", "car", "truck", "bus", "train", "motor", "bike"};
const char *api_class(int c) {  // BDD100K road classes -> the vehicle input API's classes
    switch (c) { case 0: case 1: return "pedestrian"; case 2: return "car"; case 3: case 4: case 5: return "truck";
                 case 6: return "motorcycle"; case 7: return "bicycle"; default: return "unknown"; }
}
float iou(const Det &a, const Det &b) {
    const float w = std::min(a.x1, b.x1) - std::max(a.x0, b.x0), h = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
    if (w <= 0 || h <= 0) return 0;
    const float i = w * h;
    return i / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - i);
}

class Detector {
public:
    bool load(const Options &o) {
        o_ = o;
        net_.opt.num_threads = o.threads;
        net_.opt.use_vulkan_compute = false;
        const std::string base = o.models + "/bdd100k_yolo11n_" + std::to_string(o.in_h) + "x" + std::to_string(o.in_w) + "-ncnn";
        if (net_.load_param((base + ".param").c_str()) || net_.load_model((base + ".bin").c_str())) {
            fprintf(stderr, "lanecamd: cannot load %s.{param,bin}\n", base.c_str());
            return false;
        }
        in_.create(o.in_w, o.in_h, 3);
        return true;
    }
    // Analyses the band [y0, y0 + bh) of the full-width frame, letterboxed into the network input.
    void run(const uint8_t *rgb, int w, int h, std::vector<Det> &out, int *band_y0, int *band_h) {
        const int bh = std::min(h, int(std::lround(double(w) * o_.in_h / o_.in_w)));
        const int y0 = o_.roi_top >= 0 ? std::min(h - bh, int(o_.roi_top * h)) : (h - bh) / 2;
        const double r = std::min(double(o_.in_w) / w, double(o_.in_h) / bh);
        const int nw = std::min(o_.in_w, int(std::lround(w * r))), nh = std::min(o_.in_h, int(std::lround(bh * r)));
        in_.fill(114.f / 255.f);
        for (int y = 0; y < nh; ++y) {   // nearest-neighbour: at r = 1 (VGA into 640x384) it is a copy
            const uint8_t *src = rgb + size_t(y0 + std::min(bh - 1, int(y / r))) * w * 3;
            float *R = in_.channel(0).row(y), *G = in_.channel(1).row(y), *B = in_.channel(2).row(y);
            for (int x = 0; x < nw; ++x) {
                const uint8_t *p = src + size_t(std::min(w - 1, int(x / r))) * 3;
                R[x] = p[0] / 255.f, G[x] = p[1] / 255.f, B[x] = p[2] / 255.f;
            }
        }
        ncnn::Extractor ex = net_.create_extractor();
        ex.input("in0", in_);
        ncnn::Mat box, sc;
        ex.extract("out0", box);
        ex.extract("out1", sc);
        std::vector<Det> cand;
        const int N = box.w, C = std::min(sc.h, 8);
        for (int i = 0; i < N; ++i) {
            int best = -1;
            float bs = float(o_.thr);
            for (int c = 0; c < C; ++c) if (sc.row(c)[i] > bs) bs = sc.row(c)[i], best = c;
            if (best < 0) continue;
            const float cx = box.row(0)[i], cy = box.row(1)[i], bw = box.row(2)[i], bhh = box.row(3)[i];
            Det d{float((cx - bw / 2) / r), float(y0 + (cy - bhh / 2) / r), float((cx + bw / 2) / r), float(y0 + (cy + bhh / 2) / r), bs, best};
            d.x0 = std::max(d.x0, 0.f), d.y0 = std::max(d.y0, 0.f), d.x1 = std::min(d.x1, float(w)), d.y1 = std::min(d.y1, float(h));
            if (d.x1 - d.x0 >= 4 && d.y1 - d.y0 >= 4) cand.push_back(d);
        }
        std::stable_sort(cand.begin(), cand.end(), [](const Det &a, const Det &b) { return a.score > b.score; });
        out.clear();
        for (const Det &d : cand) {
            bool keep = true;
            for (const Det &k : out) if (iou(d, k) > o_.nms) { keep = false; break; }
            if (keep) out.push_back(d);
        }
        *band_y0 = y0, *band_h = bh;
    }

private:
    Options o_;
    ncnn::Net net_;
    ncnn::Mat in_;
};

// ── geometry and tracks ──────────────────────────────────────────────────────────────────────────────────────
// Camera frame of the output: x along the boresight projected on the road, y to the left. A box stands on the road at
// its bottom edge; the ray through the bottom centre meets the flat road at range height / tan(angle below horizon).
struct Ground { bool ok; double x, y, width; };
Ground ground(const Det &d, int w, int h, const Options &o) {
    const double cx = o.cx >= 0 ? o.cx : w / 2.0, cy = o.cy >= 0 ? o.cy : h / 2.0;
    const double u = (d.x0 + d.x1) / 2 - cx, v = d.y1 - cy;
    const double below = std::atan2(v, o.focal) + o.pitch_deg * M_PI / 180;   // angle of the ray below the horizon
    if (below < 0.5 * M_PI / 180 || d.y1 >= h - 2) return {false, 0, 0, 0};  // above the horizon, or cut by the frame
    const double along = o.height / std::tan(below);                          // along the boresight on the road
    const double slant = std::hypot(o.focal, v);
    const double lateral = -u / slant * std::hypot(along, o.height);          // image right = camera's right = -y
    return {along <= o.max_range, along, lateral, (d.x1 - d.x0) / slant * std::hypot(along, o.height)};
}

// A track keeps three things apart, because they have very different quality in one camera:
//   bearing   from the box centre: good at any range                       (alpha-beta filter)
//   size      K = range x box height in px, a constant of the object: learnt from the flat-ground range of the
//             bottom edge, weighted towards the near (accurate) measurements; range = K / height afterwards
//   closing   range rate = -range x d(ln height)/dt from a line fit over the last 0.8 s: the box grows as it nears.
//             Differencing the ground range instead is several times noisier.
struct Track {
    int id, cls, hits = 1, missed = 0;
    Det box;
    double x = 0, y = 0, vx = 0, vy = 0, width = 0, score = 0;
    bool has_pos = false;
    int64_t t_us = 0;
    double bear = 0, bear_rate = 0, K = 0, Kw = 0, range_rate = 0;
    int nbear = 0;
    std::vector<std::pair<double, double>> hist;   // (t s, ln box height) of boxes not cut by the frame
};

class Tracker {
public:
    void update(const std::vector<Det> &dets, int w, int h, const Options &o, int64_t t_us) {
        std::vector<char> used(dets.size(), 0);
        for (Track &t : tracks_) {
            int best = -1;
            float bi = 0.2f;
            for (size_t i = 0; i < dets.size(); ++i) {
                if (used[i]) continue;
                const float v = iou(t.box, dets[i]);
                if (v > bi) bi = v, best = int(i);
            }
            if (best < 0) { ++t.missed; continue; }
            used[best] = 1;
            measure(t, dets[best], w, h, o, t_us);
            t.missed = 0;
            ++t.hits;
        }
        for (size_t i = 0; i < dets.size(); ++i) {
            if (used[i]) continue;
            Track t;
            t.id = next_id_++;
            measure(t, dets[i], w, h, o, t_us);
            tracks_.push_back(t);
        }
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [](const Track &t) { return t.missed > 4; }), tracks_.end());
    }
    const std::vector<Track> &tracks() const { return tracks_; }

private:
    static void measure(Track &t, const Det &d, int w, int h, const Options &o, int64_t t_us) {
        const double dt = t.t_us ? (t_us - t.t_us) / 1e6 : 0, ts = t_us / 1e6;
        const Ground g = ground(d, w, h, o);
        const bool whole = d.y0 > 1 && d.y1 < h - 2;          // top and bottom edge both in the picture
        const double hpx = d.y1 - d.y0;
        t.box = d, t.cls = d.cls, t.score = d.score, t.t_us = t_us;
        if (dt > 1.0) t.nbear = 0, t.hist.clear();
        if (g.ok) {
            const double rg = std::hypot(g.x, g.y), b = std::atan2(g.y, g.x);
            if (!t.nbear) t.bear = b, t.bear_rate = 0;
            else if (dt > 1e-3) {
                const double a = std::max(0.4, 1.0 / (t.nbear + 1)), be = std::max(0.1, 0.5 / (t.nbear + 1));
                const double pb = t.bear + t.bear_rate * dt, res = b - pb;
                t.bear = pb + a * res, t.bear_rate += be * res / dt;
            }
            ++t.nbear;
            const double wk = 1.0 / ((1 + rg * rg / 100) * (1 + rg * rg / 100));   // ground range error grows with range^2
            t.K = (t.K * t.Kw + rg * hpx * wk) / (t.Kw + wk);
            t.Kw = std::min(t.Kw + wk, 3.0);                                      // keeps adapting slowly
            t.width = t.width > 0 ? t.width + 0.3 * (g.width - t.width) : g.width;
        }
        if (whole) {
            t.hist.emplace_back(ts, std::log(hpx));
            while (t.hist.size() > 2 && ts - t.hist.front().first > 0.8) t.hist.erase(t.hist.begin());
        }
        double slope = 0;
        bool have_slope = false;
        if (t.hist.size() >= 4 && t.hist.back().first - t.hist.front().first >= 0.25) {
            double mt = 0, my = 0, stt = 0, sty = 0;
            for (auto &p : t.hist) mt += p.first, my += p.second;
            mt /= t.hist.size(), my /= t.hist.size();
            for (auto &p : t.hist) stt += (p.first - mt) * (p.first - mt), sty += (p.first - mt) * (p.second - my);
            slope = sty / stt, have_slope = true;
        }
        t.has_pos = g.ok && t.Kw > 0 && hpx > 4;
        if (!t.has_pos) return;
        const double r = whole ? t.K / hpx : std::hypot(g.x, g.y);
        t.range_rate = have_slope ? -r * slope : 0;
        const double cb = std::cos(t.bear), sb = std::sin(t.bear);
        t.x = r * cb, t.y = r * sb;
        t.vx = t.range_rate * cb - r * t.bear_rate * sb;
        t.vy = t.range_rate * sb + r * t.bear_rate * cb;
        if (!have_slope) t.hits = std::min(t.hits, 1);   // no velocity yet: not reported
    }
    std::vector<Track> tracks_;
    int next_id_ = 1;
};


// ── lane guard ───────────────────────────────────────────────────────────────────────────────────────────────
// Is the adjacent lane free for a lane change? occupied: a vehicle beside / just behind; closing: one further back
// that reaches that zone within guard_ttc seconds at its present closing speed; clear otherwise. A state is held
// for 0.5 s so that one missed detection does not flicker it.
struct Guard { const char *state = "clear"; int id = 0; double x = 0, y = 0, closing = 0, ttc = -1; };
class LaneGuard {
public:
    Guard update(const Options &o, const std::vector<Track> &tr, int64_t t_us) {
        const double yaw = o.mount_yaw_deg * M_PI / 180, c = std::cos(yaw), sn = std::sin(yaw), sign = o.side == "right" ? -1 : 1;
        Guard g;
        int rank = 0;
        for (const Track &t : tr) {
            if (t.missed || !t.has_pos || t.hits < 3) continue;
            const double X = o.mount_x + t.x * c - t.y * sn, Y = (o.mount_y + t.x * sn + t.y * c) * sign;
            const double VX = t.vx * c - t.vy * sn;                       // > 0: catching up with us
            if (Y < o.lane_near || Y > o.lane_far || X > o.zone_front || X < -o.guard_range) continue;
            int r = 0;
            double ttc = -1;
            if (X >= o.zone_rear) r = 2;
            else if (VX > 0.5 && (ttc = (o.zone_rear - X) / VX) <= o.guard_ttc) r = 1;
            if (r > rank || (r == rank && r && X > g.x)) rank = r, g.id = t.id, g.x = X, g.y = Y * sign, g.closing = VX, g.ttc = ttc;
        }
        if (rank) held_ = g, held_rank_ = rank, held_until_ = t_us + 500000;
        else if (t_us < held_until_) g = held_, rank = held_rank_;
        g.state = rank == 2 ? "occupied" : rank == 1 ? "closing" : "clear";
        return g;
    }

private:
    Guard held_;
    int held_rank_ = 0;
    int64_t held_until_ = 0;
};
std::string guard_json(const Options &o, const Guard &g) {
    char b[240];
    if (!strcmp(g.state, "clear")) snprintf(b, sizeof b, "{\"side\":\"%s\",\"state\":\"clear\"}", o.side.c_str());
    else snprintf(b, sizeof b, "{\"side\":\"%s\",\"state\":\"%s\",\"id\":%d,\"x_m\":%.1f,\"y_m\":%.1f,\"closing_mps\":%.1f,\"ttc_s\":%s}", o.side.c_str(), g.state,
                  g.id, g.x, g.y, g.closing, g.ttc >= 0 ? std::to_string(g.ttc).substr(0, 4).c_str() : "null");
    return b;
}

std::string objects_json(const Options &o, const std::vector<Track> &tr, double age_ms, uint32_t seq, double det_ms, bool with_boxes, const Guard *guard = nullptr) {
    char b[320];
    snprintf(b, sizeof b, "{\"type\":\"objects\",\"sensor\":\"%s\",\"kind\":\"camera\",\"tracked\":true,\"source\":\"lanecamd\",\"age_ms\":%.0f,\"frame_seq\":%u,\"det_ms\":%.1f,\"objects\":[",
             o.name.c_str(), age_ms, seq, det_ms);
    std::string s = b;
    bool first = true;
    for (const Track &t : tr) {
        if (t.missed || !t.has_pos || t.hits < 3) continue;   // a position and a velocity that had time to settle
        snprintf(b, sizeof b, "%s{\"id\":%d,\"x_m\":%.2f,\"y_m\":%.2f,\"vx_mps\":%.2f,\"vy_mps\":%.2f,\"class\":\"%s\",\"prob\":%.2f,\"width_m\":%.2f",
                 first ? "" : ",", t.id, t.x, t.y, t.vx, t.vy, api_class(t.cls), t.score, t.width);
        s += b;
        if (with_boxes) {
            snprintf(b, sizeof b, ",\"box\":[%.0f,%.0f,%.0f,%.0f]", t.box.x0, t.box.y0, t.box.x1, t.box.y1);
            s += b;
        }
        s += "}";
        first = false;
    }
    s += "]";
    if (guard) s += ",\"lane_guard\":" + guard_json(o, *guard);   // extra key: the vehicle input API ignores it
    return s + "}";
}

// ── output ───────────────────────────────────────────────────────────────────────────────────────────────────
class Poster {  // POST <line> to http://host:port/path over one kept-alive connection; failures only cost the line
public:
    bool set(const std::string &url) {
        if (url.rfind("http://", 0)) return false;
        const size_t s = url.find('/', 7);
        const std::string hp = url.substr(7, s == std::string::npos ? std::string::npos : s - 7);
        path_ = s == std::string::npos ? "/" : url.substr(s);
        const size_t c = hp.find(':');
        host_ = hp.substr(0, c), port_ = c == std::string::npos ? "80" : hp.substr(c + 1);
        return !host_.empty();
    }
    void post(const std::string &body) {
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (fd_ < 0 && !dial()) { ++failed; return; }
            char h[256];
            const int n = snprintf(h, sizeof h, "POST %s HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n",
                                   path_.c_str(), host_.c_str(), body.size());
            const std::string req = std::string(h, n) + body;
            char r[1024];
            if (send(fd_, req.data(), req.size(), MSG_NOSIGNAL) == ssize_t(req.size())) {
                const ssize_t k = recv(fd_, r, sizeof r - 1, 0);
                if (k > 12) {
                    r[k] = 0;
                    if (!strncmp(r + 9, "200", 3)) ++ok; else { ++failed; last_error = std::string(r, std::min<ssize_t>(k, 160)); }
                    return;
                }
            }
            close(fd_), fd_ = -1;   // stale connection: once more on a fresh one
        }
        ++failed;
    }
    uint64_t ok = 0, failed = 0;
    std::string last_error;

private:
    bool dial() {
        const int64_t now = mono_us();
        if (now - last_dial_ < 1000000) return false;
        last_dial_ = now;
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET, hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host_.c_str(), port_.c_str(), &hints, &res) || !res) return false;
        fd_ = socket(AF_INET, SOCK_STREAM, 0);
        timeval tv{0, 300000};
        setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        const bool ok_ = connect(fd_, res->ai_addr, res->ai_addrlen) == 0;
        freeaddrinfo(res);
        if (!ok_) close(fd_), fd_ = -1;
        return ok_;
    }
    std::string host_, port_, path_;
    int fd_ = -1;
    int64_t last_dial_ = 0;
};

void write_atomic(const std::string &path, const void *d, size_t n) {
    const std::string tmp = path + ".tmp";
    if (FILE *f = fopen(tmp.c_str(), "wb")) {
        fwrite(d, 1, n, f);
        fclose(f);
        rename(tmp.c_str(), path.c_str());
    }
}

void pin(const std::string &cpus) {
    cpu_set_t set;
    CPU_ZERO(&set);
    int a = 0, b = 0;
    const int k = sscanf(cpus.c_str(), "%d-%d", &a, &b);
    if (k < 1) return;
    for (int c = a; c <= (k == 2 ? b : a); ++c) CPU_SET(c, &set);
    sched_setaffinity(0, sizeof set, &set);
}

}  // namespace

int main(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char * { if (i + 1 >= argc) { fprintf(stderr, "lanecamd: %s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--camera") o.camera = val();
        else if (a == "--port") o.port = atoi(val());
        else if (a == "--name") o.name = val();
        else if (a == "--models") o.models = val();
        else if (a == "--image") o.image = val();
        else if (a == "--images") o.images = val();
        else if (a == "--post") o.post = val();
        else if (a == "--rundir") o.rundir = val();
        else if (a == "--cpus") o.cpus = val();
        else if (a == "--threads") o.threads = atoi(val());
        else if (a == "--in") { if (sscanf(val(), "%dx%d", &o.in_h, &o.in_w) != 2) { fprintf(stderr, "lanecamd: --in HxW\n"); return 2; } }
        else if (a == "--fs") o.fs = atoi(val());
        else if (a == "--q") o.q = atoi(val());
        else if (a == "--focal") o.focal = atof(val());
        else if (a == "--cx") o.cx = atof(val());
        else if (a == "--cy") o.cy = atof(val());
        else if (a == "--height") o.height = atof(val());
        else if (a == "--pitch") o.pitch_deg = atof(val());
        else if (a == "--roi-top") o.roi_top = atof(val());
        else if (a == "--thr") o.thr = atof(val());
        else if (a == "--max-hz") o.max_hz = atof(val());
        else if (a == "--max-range") o.max_range = atof(val());
        else if (a == "--mount") { if (sscanf(val(), "%lf,%lf,%lf", &o.mount_x, &o.mount_y, &o.mount_yaw_deg) != 3) { fprintf(stderr, "lanecamd: --mount x,y,yaw_deg\n"); return 2; } }
        else if (a == "--side") o.side = val();
        else if (a == "--guard-ttc") o.guard_ttc = atof(val());
        else if (a == "--print") o.print = true;
        else if (a == "--realtime") o.realtime = true;
        else if (a == "--verbose") o.verbose = true;
        else { fprintf(stderr, "lanecamd: unknown option %s (see the head of lanecamd/main.cc)\n", a.c_str()); return 2; }
    }
    if (int(!o.camera.empty()) + int(!o.image.empty()) + int(!o.images.empty()) != 1) { fprintf(stderr, "lanecamd: give --camera HOST, --image FILE or --images DIR\n"); return 2; }
    pin(o.cpus);
    Detector det;
    if (!det.load(o)) return 1;
    std::vector<uint8_t> rgb;
    std::vector<Det> dets;
    int w = 0, h = 0, by = 0, bh = 0;

    if (!o.image.empty()) {
        FILE *f = fopen(o.image.c_str(), "rb");
        if (!f) { perror(o.image.c_str()); return 1; }
        std::vector<uint8_t> j;
        uint8_t b[65536];
        for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) j.insert(j.end(), b, b + n);
        fclose(f);
        if (!decode_rgb(j.data(), j.size(), rgb, w, h)) { fprintf(stderr, "lanecamd: not a JPEG\n"); return 1; }
        double best = 1e9;
        for (int k = 0; k < 5; ++k) {
            const auto t0 = Clock::now();
            det.run(rgb.data(), w, h, dets, &by, &bh);
            best = std::min(best, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        printf("{\"image\":[%d,%d],\"band\":[%d,%d],\"det_ms\":%.1f,\"dets\":[", w, h, by, by + bh, best);
        for (size_t i = 0; i < dets.size(); ++i) {
            const Ground g = ground(dets[i], w, h, o);
            printf("%s{\"cls\":\"%s\",\"score\":%.2f,\"box\":[%.0f,%.0f,%.0f,%.0f],\"x_m\":%s,\"y_m\":%s}", i ? "," : "", kBdd[dets[i].cls], dets[i].score,
                   dets[i].x0, dets[i].y0, dets[i].x1, dets[i].y1, g.ok ? std::to_string(g.x).c_str() : "null", g.ok ? std::to_string(g.y).c_str() : "null");
        }
        printf("]}\n");
        return 0;
    }

    if (!o.images.empty()) {   // a recorded sequence: files <timestamp_ns>.jpg; prints "<timestamp_ns>\t<objects message with boxes>"
        std::vector<std::string> names;
        if (DIR *d = opendir(o.images.c_str())) {
            while (dirent *e = readdir(d)) if (strstr(e->d_name, ".jpg")) names.push_back(e->d_name);
            closedir(d);
        }
        std::sort(names.begin(), names.end());
        Tracker tracker;
        LaneGuard lg;
        std::vector<uint8_t> j;
        double det_sum = 0;
        Poster poster;                     // --realtime --post URL: the sequence at its recorded pace into the integrator
        const bool posting = !o.post.empty() && poster.set(o.post);
        const int64_t wall0 = mono_us();
        long long ts0 = 0;
        signal(SIGPIPE, SIG_IGN);
        for (const std::string &nm : names) {
            FILE *f = fopen((o.images + "/" + nm).c_str(), "rb");
            if (!f) continue;
            j.clear();
            uint8_t b[65536];
            for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) j.insert(j.end(), b, b + n);
            fclose(f);
            if (!decode_rgb(j.data(), j.size(), rgb, w, h)) continue;
            const long long ts = atoll(nm.c_str());
            if (!ts0) ts0 = ts;
            if (o.realtime) {
                const int64_t due = wall0 + (ts - ts0) / 1000, now = mono_us();
                if (now > due + 40000) continue;          // behind: this frame is skipped, as a live camera's would be
                if (due > now) usleep(useconds_t(due - now));
            }
            const auto t0 = Clock::now();
            det.run(rgb.data(), w, h, dets, &by, &bh);
            const double det_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            det_sum += det_ms;
            tracker.update(dets, w, h, o, ts / 1000);
            const Guard g = lg.update(o, tracker.tracks(), ts / 1000);
            printf("%lld\t%s\n", ts, objects_json(o, tracker.tracks(), 0, 0, det_ms, true, o.side.empty() ? nullptr : &g).c_str());
            if (posting) poster.post(objects_json(o, tracker.tracks(), det_ms, 0, det_ms, false, o.side.empty() ? nullptr : &g));
        }
        fprintf(stderr, "lanecamd: %zu images, det %.1f ms mean, posted %llu ok / %llu failed\n", names.size(), names.empty() ? 0 : det_sum / names.size(),
                (unsigned long long)poster.ok, (unsigned long long)poster.failed);
        return 0;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);
    Lanecam cam;
    if (!cam.open(o.camera, o.port, o.fs, o.q)) { fprintf(stderr, "lanecamd: cannot reach %s\n", o.camera.c_str()); return 1; }
    Poster poster;
    const bool posting = !o.post.empty() && poster.set(o.post);
    Tracker tracker;
    LaneGuard lg;
    Guard guard;
    Frame fr;
    uint64_t analysed = 0, bad = 0, last_frames = 0, last_analysed = 0;
    double det_sum = 0, age_sum = 0;
    int64_t t_stats = mono_us(), t_files = 0, t_next = 0;
    fprintf(stderr, "lanecamd: %s <- %s:%d, detector %dx%d on %d thread(s) of cpus %s, focal %.0f px, height %.2f m, pitch %.1f deg%s%s\n",
            o.name.c_str(), o.camera.c_str(), o.port, o.in_h, o.in_w, o.threads, o.cpus.c_str(), o.focal, o.height, o.pitch_deg,
            posting ? ", posting to " : "", posting ? o.post.c_str() : "");
    while (g_run) {
        if (!cam.next(fr, 1.0)) {
            if (o.verbose) fprintf(stderr, "lanecamd: no frame from %s\n", o.camera.c_str());
        } else if (mono_us() >= t_next) {
            t_next = mono_us() + int64_t(1e6 / o.max_hz) - 2000;
            if (!decode_rgb(fr.jpeg.data(), fr.jpeg.size(), rgb, w, h)) { ++bad; continue; }
            const auto t0 = Clock::now();
            det.run(rgb.data(), w, h, dets, &by, &bh);
            const double det_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            tracker.update(dets, w, h, o, fr.t_capture_us);
            const double age_ms = (mono_us() - fr.t_capture_us) / 1000.0;
            guard = lg.update(o, tracker.tracks(), fr.t_capture_us);
            const Guard *gp = o.side.empty() ? nullptr : &guard;
            const std::string msg = objects_json(o, tracker.tracks(), age_ms, fr.seq, det_ms, false, gp);
            if (o.print) puts(msg.c_str()), fflush(stdout);
            if (posting) poster.post(msg);
            ++analysed, det_sum += det_ms, age_sum += age_ms;
            if (mono_us() - t_files >= 500000) {   // twice a second: the picture and what was seen in it
                t_files = mono_us();
                write_atomic(o.rundir + "/lanecam-" + o.name + ".jpg", fr.jpeg.data(), fr.jpeg.size());
                const std::string dbg = objects_json(o, tracker.tracks(), age_ms, fr.seq, det_ms, true, gp);
                write_atomic(o.rundir + "/lanecam-" + o.name + ".json", dbg.data(), dbg.size());
            }
        }
        const int64_t now = mono_us();
        if (now - t_stats >= 10000000) {
            const double dt = (now - t_stats) / 1e6;
            const uint64_t n = analysed - last_analysed;
            fprintf(stderr, "lanecamd: camera %.1f fps, analysed %.1f Hz, det %.1f ms, age at output %.0f ms, tracks %zu, guard %s, bad jpeg %llu%s",
                    (cam.frames - last_frames) / dt, n / dt, n ? det_sum / n : 0, n ? age_sum / n : 0, tracker.tracks().size(), o.side.empty() ? "off" : guard.state, (unsigned long long)bad,
                    posting ? "" : "\n");
            if (posting) fprintf(stderr, ", posted %llu ok / %llu failed%s%s\n", (unsigned long long)poster.ok, (unsigned long long)poster.failed,
                                 poster.last_error.empty() ? "" : ": ", poster.last_error.substr(0, 80).c_str());
            t_stats = now, last_frames = cam.frames, last_analysed = analysed, det_sum = age_sum = 0;
        }
    }
    return 0;
}
