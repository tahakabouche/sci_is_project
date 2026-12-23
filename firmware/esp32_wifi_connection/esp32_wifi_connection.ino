// Esp 32 firmware for wifi connection to the backend server

#include <Wire.h>
#include <MPU6050.h>
#include <WiFi.h>

// ---- WiFi + backend (2.4 GHz network, same one as the PC) ----
const char* WIFI_SSID = "IdoomFibre_ATg2zkZnS";
const char* WIFI_PASS = "MwBUM6bB";
const char* BACKEND_HOST = "192.168.100.2";   // the PC running the backend
const uint16_t BACKEND_PORT = 8888;

WiFiClient client;
unsigned long lastConnectTry = 0, lastWifiTry = 0;

MPU6050 mpu;
int16_t ax_raw, ay_raw, az_raw, gx_raw, gy_raw, gz_raw;
float ax, ay, az, gx, gy, gz;

bool isStreaming = false;
unsigned long sessionStartTime = 0;
float ax_bias = 0, ay_bias = 0, az_bias = 0, gx_bias = 0, gy_bias = 0, gz_bias = 0;
bool imuCalibrated = false;

// Print to USB serial (debug) and to the backend if connected.
// Lines starting with '#' are ignored by the backend.
void say(const String &s) {
  Serial.println(s);
  if (client.connected()) client.println(s);
}

void printHeader() { say("timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps"); }

void readIMU() {
  mpu.getMotion6(&ax_raw, &ay_raw, &az_raw, &gx_raw, &gy_raw, &gz_raw);
  ax = ax_raw / 16384.0; ay = ay_raw / 16384.0; az = az_raw / 16384.0;
  gx = gx_raw / 131.0;   gy = gy_raw / 131.0;   gz = gz_raw / 131.0;
  if (imuCalibrated) {
    ax -= ax_bias; ay -= ay_bias; az -= az_bias;
    gx -= gx_bias; gy -= gy_bias; gz -= gz_bias;
  }
}

void calibrateIMU(int samples = 500) {
  bool wasStreaming = isStreaming;
  isStreaming = false;
  say("# CALIBRATION_STARTED (keep the IMU flat and still)");
  delay(2000);

  float axs = 0, ays = 0, azs = 0, gxs = 0, gys = 0, gzs = 0;
  for (int i = 0; i < samples; i++) {
    mpu.getMotion6(&ax_raw, &ay_raw, &az_raw, &gx_raw, &gy_raw, &gz_raw);
    axs += ax_raw / 16384.0; ays += ay_raw / 16384.0; azs += az_raw / 16384.0;
    gxs += gx_raw / 131.0;   gys += gy_raw / 131.0;   gzs += gz_raw / 131.0;
    delay(5);
  }
  ax_bias = axs / samples; ay_bias = ays / samples; az_bias = azs / samples - 1.0;
  gx_bias = gxs / samples; gy_bias = gys / samples; gz_bias = gzs / samples;
  imuCalibrated = true;
  say("# CALIBRATION_DONE");

  if (wasStreaming) {
    sessionStartTime = millis();
    printHeader();
    isStreaming = true;
  }
}

void handleCommand(String cmd) {
  cmd.trim(); cmd.toLowerCase();
  if (cmd == "start") {
    if (!isStreaming) {
      sessionStartTime = millis();
      printHeader();
      say("# STREAMING_STARTED");
      isStreaming = true;
    }
  } else if (cmd == "stop") {
    if (isStreaming) { isStreaming = false; say("# STREAMING_STOPPED"); }
  } else if (cmd == "calibrate") {
    calibrateIMU();
  }
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);
  Wire.setClock(100000);
  mpu.initialize();
  Serial.println(mpu.testConnection() ? "MPU6050 initialized successfully"
                                      : "ERROR: MPU6050 connection failed");

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                 // lower latency, steadier 50 Hz
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.print("\nIP: "); Serial.println(WiFi.localIP());

  calibrateIMU();                       // keep the cube flat and still at boot
}

void loop() {
  unsigned long now = millis();

  if (WiFi.status() != WL_CONNECTED) {
    if (now - lastWifiTry > 5000) { lastWifiTry = now; WiFi.reconnect(); }
    delay(5);
    return;
  }

  // Backend dropped -> stop streaming, then keep trying to reconnect
  if (!client.connected()) {
    if (isStreaming) isStreaming = false;
    client.stop();
    if (now - lastConnectTry > 2000) {
      lastConnectTry = now;
      if (client.connect(BACKEND_HOST, BACKEND_PORT, 2000)) {   // 2 s timeout
        client.setNoDelay(true);        // send each sample immediately
        Serial.println("connected to backend");
      }
    }
  }

  if (client.connected() && client.available()) handleCommand(client.readStringUntil('\n'));
  if (Serial.available()) handleCommand(Serial.readStringUntil('\n'));

  if (isStreaming) {
    readIMU();
    char buf[96];
    int n = snprintf(buf, sizeof buf, "%lu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                     millis() - sessionStartTime, ax, ay, az, gx, gy, gz);
    if (client.connected()) client.write((const uint8_t*)buf, n);
    delay(20);                          // 50 Hz, same as the training data
  } else {
    delay(5);
  }
}