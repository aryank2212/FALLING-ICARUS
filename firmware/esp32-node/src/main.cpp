// SKYWATCH ESP32 acoustic node (#48).
//
// INMP441 I2S microphone -> 4 Hz loudness frames -> rolling-median noise floor -> events
// (>= 6 dB above the floor for >= 3 s) -> 8 octave-band levels at the loudness peak ->
// HMAC-SHA256 signed JSON -> POST /api/node/event. Same detector and payload as the phone
// node page, so the server treats both the same.
//
// Raw audio never leaves the device: only time, position, duration, SNR and 8 band levels.
// Time comes from the SKYWATCH server (/api/time, min-RTT of several probes) and is re-synced
// every 10 minutes; NTP is a fallback. See README.md for wiring, configuration and flashing.

#include <Arduino.h>
#include <HTTPClient.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <driver/i2s.h>
#include <esp_random.h>
#include <mbedtls/md.h>
#include <sys/time.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "config.h"   // copy config.example.h to config.h and edit (git-ignored)
#include "payload.h"

namespace {

constexpr int SAMPLE_RATE = 16000;
constexpr int FRAME = SAMPLE_RATE / 4;           // 0.25 s, 4 Hz like the phone node
constexpr int FFT_N = 1024;
constexpr int FLOOR_FRAMES = 240;                // 60 s rolling median
constexpr int WARMUP_FRAMES = 40;
constexpr float THRESH_DB = 6.0f, MIN_EVENT_S = 3.0f;
const float EDGES[9] = {20, 63, 125, 250, 500, 1000, 2000, 4000, 8000};

int32_t raw[FRAME];
float frame[FRAME];
std::vector<float> levels;
double clock_offset = 0.0;                        // server_time - local_time (s)
uint32_t last_sync_ms = 0;
long long seq_no = 0;

struct Pending {
  bool active = false;
  double start = 0, peak_t = 0, end = 0;
  float peak = -200, floor = 0;
  double bands[8] = {0};
} ev;

double local_now() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return tv.tv_sec + tv.tv_usec / 1e6;
}
double now() { return local_now() + clock_offset; }

// ------------------------------------------------------------------ audio
void i2s_start() {
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
  cfg.sample_rate = SAMPLE_RATE;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT;   // INMP441: 24-bit left-justified in 32
  cfg.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;    // L/R pin tied to GND
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.dma_buf_count = 8;
  cfg.dma_buf_len = 512;
  i2s_driver_install(I2S_NUM_0, &cfg, 0, nullptr);
  i2s_pin_config_t pins = {};
  pins.bck_io_num = PIN_I2S_SCK;
  pins.ws_io_num = PIN_I2S_WS;
  pins.data_out_num = I2S_PIN_NO_CHANGE;
  pins.data_in_num = PIN_I2S_SD;
  i2s_set_pin(I2S_NUM_0, &pins);
}

bool read_frame() {
  size_t got = 0, want = sizeof raw;
  uint8_t* p = reinterpret_cast<uint8_t*>(raw);
  while (want) {
    size_t n = 0;
    if (i2s_read(I2S_NUM_0, p, want, &n, portMAX_DELAY) != ESP_OK) return false;
    p += n; want -= n; got += n;
  }
  double mean = 0;
  for (int i = 0; i < FRAME; ++i) { frame[i] = (raw[i] >> 8) / 8388608.0f; mean += frame[i]; }
  mean /= FRAME;
  for (int i = 0; i < FRAME; ++i) frame[i] -= mean;  // remove the INMP441's DC offset
  return true;
}

float level_db() {
  double s = 0;
  for (int i = 0; i < FRAME; ++i) s += frame[i] * frame[i];
  return 10.0f * log10f(s / FRAME + 1e-12f);
}

// in-place radix-2 FFT (re, im of length FFT_N)
void fft(float* re, float* im) {
  for (int i = 1, j = 0; i < FFT_N; ++i) {
    int bit = FFT_N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
  }
  for (int len = 2; len <= FFT_N; len <<= 1) {
    float ang = -2 * PI / len, wr = cosf(ang), wi = sinf(ang);
    for (int i = 0; i < FFT_N; i += len) {
      float cr = 1, ci = 0;
      for (int k = 0; k < len / 2; ++k) {
        int a = i + k, b = a + len / 2;
        float tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        float ncr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = ncr;
      }
    }
  }
}

void band_levels(double out[8]) {
  static float re[FFT_N], im[FFT_N];
  for (int i = 0; i < FFT_N; ++i) {
    float w = 0.5f - 0.5f * cosf(2 * PI * i / (FFT_N - 1));  // Hann
    re[i] = frame[FRAME - FFT_N + i] * w; im[i] = 0;
  }
  fft(re, im);
  const float hz = (float)SAMPLE_RATE / FFT_N;
  for (int b = 0; b < 8; ++b) {
    double s = 0;
    for (int k = (int)ceilf(EDGES[b] / hz); k < FFT_N / 2 && k < EDGES[b + 1] / hz; ++k) s += re[k] * re[k] + im[k] * im[k];
    out[b] = round(10.0 * log10(s + 1e-12) * 10) / 10;
  }
}

// ------------------------------------------------------------------ network
void wifi_up() {
  if (WiFi.status() == WL_CONNECTED) return;
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  for (int i = 0; i < 60 && WiFi.status() != WL_CONNECTED; ++i) delay(500);
}

// server clock offset from the probe with the smallest round trip (like the phone node)
void sync_time() {
  wifi_up();
  double best_rtt = 1e9, best_off = clock_offset;
  for (int i = 0; i < 7; ++i) {
    HTTPClient http;
    double t0 = local_now();
    http.begin(String(SERVER_URL) + "/api/time");
    int code = http.GET();
    double t1 = local_now();
    if (code == 200) {
      String body = http.getString();             // {"t": 1765000000.123}
      int k = body.indexOf(':');
      double ts = body.substring(k + 1).toDouble();
      if (ts > 1e9 && t1 - t0 < best_rtt) { best_rtt = t1 - t0; best_off = ts - (t0 + t1) / 2; }
    }
    http.end();
    delay(150);
  }
  if (best_rtt < 1e9) clock_offset = best_off;
  else { configTime(0, 0, "pool.ntp.org"); clock_offset = 0; }   // fallback: NTP sets the RTC itself
  last_sync_ms = millis();
  Serial.printf("time sync: offset %.3f s, rtt %.0f ms\n", clock_offset, best_rtt * 1000);
}

String hmac_hex(const std::string& msg) {
  uint8_t out[32];
  const mbedtls_md_info_t* info = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
  mbedtls_md_hmac(info, (const uint8_t*)NODE_KEY, strlen(NODE_KEY), (const uint8_t*)msg.data(), msg.size(), out);
  char hex[65];
  for (int i = 0; i < 32; ++i) sprintf(hex + 2 * i, "%02x", out[i]);
  return String(hex);
}

void send_event(const Pending& e) {
  char nonce[33];
  for (int i = 0; i < 4; ++i) sprintf(nonce + 8 * i, "%08lx", (unsigned long)esp_random());
  skywatch::Event p{};
  p.node_id = NODE_ID; p.seq = ++seq_no; p.nonce = nonce;
  p.t = round(e.peak_t * 100) / 100; p.time_source = "server";
  p.lat = NODE_LAT; p.lon = NODE_LON; p.alt_m = NODE_ALT_M; p.pos_acc_m = NODE_POS_ACC_M;
  p.duration_s = round((e.end - e.start) * 10) / 10;
  p.snr_db = round((e.peak - e.floor) * 10) / 10;
  p.rms_dbfs = round(e.peak * 10) / 10;
  for (int i = 0; i < 8; ++i) p.band_db[i] = e.bands[i];
  std::string canon = skywatch::canonical(p);
  std::string body = skywatch::with_sig(canon, hmac_hex(canon).c_str());
  wifi_up();
  HTTPClient http;
  WiFiClientSecure tls;
  if (String(SERVER_URL).startsWith("https")) {
#ifdef SERVER_CA_PEM
    tls.setCACert(SERVER_CA_PEM);
#else
    tls.setInsecure();                              // pin SERVER_CA_PEM in config.h for production
#endif
    http.begin(tls, String(SERVER_URL) + "/api/node/event");
  } else {
    http.begin(String(SERVER_URL) + "/api/node/event");
  }
  http.addHeader("Content-Type", "application/json");
  int code = http.POST(String(body.c_str()));
  Serial.printf("event seq=%lld %.1fs snr=%.1f -> HTTP %d %s\n", p.seq, p.duration_s, p.snr_db, code, http.getString().c_str());
  http.end();
}

}  // namespace

void setup() {
  Serial.begin(115200);
  levels.reserve(FLOOR_FRAMES);
  // seq must keep increasing across reboots: start from the clock, the server rejects repeats
  wifi_up();
  sync_time();
  seq_no = (long long)now();
  i2s_start();
  Serial.printf("SKYWATCH node %s listening\n", NODE_ID);
}

void loop() {
  if (!read_frame()) return;
  float lvl = level_db();
  double t = now();
  levels.push_back(lvl);
  if ((int)levels.size() > FLOOR_FRAMES) levels.erase(levels.begin());
  std::vector<float> sorted(levels);
  std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
  float floor = sorted[sorted.size() / 2];
  if ((int)levels.size() >= WARMUP_FRAMES) {
    if (lvl - floor >= THRESH_DB) {
      if (!ev.active) { ev = Pending(); ev.active = true; ev.start = t; ev.floor = floor; }
      if (lvl > ev.peak) { ev.peak = lvl; ev.peak_t = t - 0.125; band_levels(ev.bands); }
    } else if (ev.active) {
      ev.end = t;
      if (ev.end - ev.start >= MIN_EVENT_S) send_event(ev);
      ev.active = false;
    }
  }
  if (millis() - last_sync_ms > 600000 && !ev.active) sync_time();
}
