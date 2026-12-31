/*
  Firmware for the Smart Cube (ESP32 + MPU6050 motion sensor).

  This is the cube side of the project. It reads how the cube is moving and
  sends those readings to the backend on the PC over WiFi. The backend then
  recognizes the gesture and runs the game.

  How it talks to the backend:
  - The cube connects to the backend as a TCP client.
  - The backend sends "start", "stop" or "calibrate".
  - The cube sends one CSV line per sample at about 50 Hz:
        timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps
  - Lines starting with '#' are status messages.
*/

#include <Wire.h>
#include <MPU6050.h>
#include <WiFi.h>

// ---------------------------------------------------------------------------
// WiFi and backend settings (must match the PC running the backend)
// Use a 2.4 GHz network, because the ESP32 cannot use 5 GHz.
// ---------------------------------------------------------------------------
const char* WIFI_SSID = "IdoomFibre_ATg2zkZnS";
const char* WIFI_PASS = "MwBUM6bB";
const char* BACKEND_HOST = "192.168.100.2";   // IP address of the PC running the backend
const uint16_t BACKEND_PORT = 8888;           // same as TCP_PORT in backend/main.py

WiFiClient client;
unsigned long lastConnectTry = 0, lastWifiTry = 0;   // last time we tried to reconnect

// ---------------------------------------------------------------------------
// Sensor values
// Raw values come from the MPU6050 and are converted to g and deg/s.
// ---------------------------------------------------------------------------
MPU6050 mpu;
int16_t ax_raw, ay_raw, az_raw, gx_raw, gy_raw, gz_raw;
float ax, ay, az, gx, gy, gz;

bool isStreaming = false;             // true while the backend wants samples
unsigned long sessionStartTime = 0;   // timestamps are counted from here

// ---------------------------------------------------------------------------
// Calibration
// These offsets are measured once while the cube is flat and still, then
// subtracted from every reading so a resting cube reads zero.
// ---------------------------------------------------------------------------
float ax_bias = 0, ay_bias = 0, az_bias = 0, gx_bias = 0, gy_bias = 0, gz_bias = 0;
bool imuCalibrated = false;

// Print to USB serial (for debugging) and to the backend if connected.
void say(const String &s) {
  Serial.println(s);
  if (client.connected()) client.println(s);
}

void printHeader() { say("timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps"); }

// ---------------------------------------------------------------------------
// Reading the sensor
// ---------------------------------------------------------------------------
void readIMU() {
  mpu.getMotion6(&ax_raw, &ay_raw, &az_raw, &gx_raw, &gy_raw, &gz_raw);
  // Sensor range is +/-2 g and +/-250 deg/s, so these factors convert raw
  // values into g and deg/s.
  ax = ax_raw / 16384.0; ay = ay_raw / 16384.0; az = az_raw / 16384.0;
  gx = gx_raw / 131.0;   gy = gy_raw / 131.0;   gz = gz_raw / 131.0;
  if (imuCalibrated) {
    ax -= ax_bias; ay -= ay_bias; az -= az_bias;
    gx -= gx_bias; gy -= gy_bias; gz -= gz_bias;
  }
}

void calibrateIMU(int samples = 500) {
  // Average 500 readings while the cube lies flat and still.
  // A still gyro should read 0, so its average is the error to subtract.
  // A flat accelerometer should read 1 g on z (gravity), so we subtract that too.
  bool wasStreaming = isStreaming;
  isStreaming = false;                  // pause streaming during calibration
  say("# CALIBRATION_STARTED (keep the IMU flat and still)");
  delay(2000);                          // time for the user to let go of the cube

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
  say("# CALIBRATION_DONE");            // the backend waits for this message

  // If we were streaming before, continue with a fresh timestamp start.
  if (wasStreaming) {
    sessionStartTime = millis();
    printHeader();
    isStreaming = true;
  }
}

// ---------------------------------------------------------------------------
// Commands from the backend (or from the USB serial monitor)
// ---------------------------------------------------------------------------
void handleCommand(String cmd) {
  cmd.trim(); cmd.toLowerCase();
  if (cmd == "start") {
    if (!isStreaming) {
      sessionStartTime = millis();      // timestamps start from 0 for this session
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

// ---------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);                   // sensor wires: SDA = GPIO21, SCL = GPIO22
  Wire.setClock(100000);
  mpu.initialize();
  Serial.println(mpu.testConnection() ? "MPU6050 initialized successfully"
                                      : "ERROR: MPU6050 connection failed");

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                 // keep the WiFi fast and steady for 50 Hz samples
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.print("\nIP: "); Serial.println(WiFi.localIP());

  calibrateIMU();                       // cube must be flat and still at power-on
}

// ---------------------------------------------------------------------------
// Main loop: keep WiFi/backend connected and send samples while streaming
// ---------------------------------------------------------------------------
void loop() {
  unsigned long now = millis();

  // Try to reconnect to WiFi every 5 seconds if it drops.
  if (WiFi.status() != WL_CONNECTED) {
    if (now - lastWifiTry > 5000) { lastWifiTry = now; WiFi.reconnect(); }
    delay(5);
    return;
  }

  // If the backend is gone, stop streaming and try to reconnect every 2 seconds.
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

  // Read any command sent by the backend or typed in the serial monitor.
  if (client.connected() && client.available()) handleCommand(client.readStringUntil('\n'));
  if (Serial.available()) handleCommand(Serial.readStringUntil('\n'));

  // Send one sample every 20 ms (50 samples per second).
  if (isStreaming) {
    readIMU();
    char buf[96];
    int n = snprintf(buf, sizeof buf, "%lu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                     millis() - sessionStartTime, ax, ay, az, gx, gy, gz);
    if (client.connected()) client.write((const uint8_t*)buf, n);
    delay(20);                          // 50 Hz, same rate as the training data
  } else {
    delay(5);
  }
}
