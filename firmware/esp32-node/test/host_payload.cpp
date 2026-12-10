// Host build: prints canonical payloads for tests/test_firmware_payload.py to compare with Python.
#include "../include/payload.h"
#include <cstdio>
int main() {
  skywatch::Event cases[] = {
    {"esp32-1", 42, "a1b2-c3d4", 1765000000.12, "server", 52.05, 5.15, 4, 8, 12.5, 14.2, -31.0,
     {-60.1, -55.0, -48.25, -40.0, -42.3, -50.0, -61.0, -70.0}},
    {"esp32-2", 1, "n", 1765000123.0, "ntp", -33.868820, 151.209296, -3, 0, 3.0, 6.0, -0.04,
     {0, 0.05, -0.05, 1e-3, 100, -100, 12.35, 99.95}},
  };
  for (auto& c : cases) std::printf("%s\n", skywatch::canonical(c).c_str());
  std::printf("%s\n", skywatch::with_sig(skywatch::canonical(cases[0]), "deadbeef").c_str());
  return 0;
}
