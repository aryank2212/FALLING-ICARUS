// Canonical JSON for SKYWATCH node events, byte-identical to the server's
// json.dumps(payload, sort_keys=True, separators=(",", ":")) so the HMAC matches.
// Pure C++ (no Arduino headers): compiled on the host by tests/test_firmware_payload.py.
#pragma once
#include <cstdio>
#include <cstring>
#include <string>

namespace skywatch {

// Shortest decimal that Python's float repr reproduces: fixed `decimals`, then trailing zeros
// stripped, keeping at least one digit after the point (14 -> "14.0", 52.050000 -> "52.05").
// Exact for values with at most 15 significant digits, which covers every field we send.
inline std::string num(double v, int decimals) {
  char buf[48];
  std::snprintf(buf, sizeof buf, "%.*f", decimals, v);
  std::string s(buf);
  if (s == "-0" || s.rfind("-0.", 0) == 0) {  // Python prints -0.0 for negative zero only
    bool allzero = s.find_first_not_of("-0.") == std::string::npos;
    if (allzero) s = s.substr(1);
  }
  size_t dot = s.find('.');
  if (dot == std::string::npos) return s + ".0";
  size_t end = s.find_last_not_of('0');
  if (end == dot) end++;  // keep one zero: "14.0"
  return s.substr(0, end + 1);
}

inline std::string str(const char* v) {  // ids and nonces are [A-Za-z0-9_-]; escape defensively anyway
  std::string o = "\"";
  for (const char* p = v; *p; ++p) {
    if (*p == '"' || *p == '\\') o += '\\';
    o += *p;
  }
  return o + "\"";
}

struct Event {
  const char* node_id;
  long long seq;
  const char* nonce;
  double t;           // unix seconds of the loudness peak (server-synced)
  const char* time_source;
  double lat, lon;
  long alt_m;
  long pos_acc_m;
  double duration_s, snr_db, rms_dbfs;
  double band_db[8];
};

// Keys in sorted order at every level (that is what sort_keys=True produces).
inline std::string canonical(const Event& e) {
  std::string b = "[";
  for (int i = 0; i < 8; ++i) b += (i ? "," : "") + num(e.band_db[i], 1);
  b += "]";
  std::string audio = "{\"band_db\":" + b + ",\"duration_s\":" + num(e.duration_s, 1) +
                      ",\"rms_dbfs\":" + num(e.rms_dbfs, 1) + ",\"snr_db\":" + num(e.snr_db, 1) + "}";
  return "{\"alt_m\":" + std::to_string(e.alt_m) + ",\"audio\":" + audio + ",\"lat\":" + num(e.lat, 6) +
         ",\"lon\":" + num(e.lon, 6) + ",\"node_id\":" + str(e.node_id) + ",\"nonce\":" + str(e.nonce) +
         ",\"pos_acc_m\":" + std::to_string(e.pos_acc_m) + ",\"seq\":" + std::to_string(e.seq) +
         ",\"t\":" + num(e.t, 2) + ",\"time_source\":" + str(e.time_source) + ",\"v\":1}";
}

// The signed message: canonical JSON with "sig" inserted in sorted position (between "seq" and "t").
inline std::string with_sig(const std::string& canon, const char* sig_hex) {
  size_t at = canon.find(",\"t\":");
  return canon.substr(0, at) + ",\"sig\":" + str(sig_hex) + canon.substr(at);
}

}  // namespace skywatch
