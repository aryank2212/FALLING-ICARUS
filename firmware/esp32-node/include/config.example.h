// Copy to config.h (git-ignored) and fill in. Never commit config.h: it holds the node key.
#pragma once

#define WIFI_SSID "your-wifi"
#define WIFI_PASS "your-wifi-password"

// SKYWATCH server reachable from the node (https recommended; see README for certificate pinning)
#define SERVER_URL "http://192.168.1.20:8000"

// Printed on the server by: skywatch nodes add esp32-1 --lat <lat> --lon <lon>
#define NODE_ID "esp32-1"
#define NODE_KEY "change-me-to-a-long-random-string"

// Fixed position of the node (decimal degrees, metres). The server fences the node to 500 m around its
// first report, so set this to where the node actually is.
#define NODE_LAT 52.050000
#define NODE_LON 5.150000
#define NODE_ALT_M 5
#define NODE_POS_ACC_M 10

// INMP441 wiring (see README). These are free GPIOs on most ESP32 dev boards.
#define PIN_I2S_SCK 26
#define PIN_I2S_WS 25
#define PIN_I2S_SD 33

// Optional: pin the server certificate for https
// #define SERVER_CA_PEM "-----BEGIN CERTIFICATE-----\n...\n-----END CERTIFICATE-----\n"
