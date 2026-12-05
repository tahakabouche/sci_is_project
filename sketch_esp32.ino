#include <Wire.h>
#include <WiFi.h>

 // Set your Wi-Fi network and the receiving computer’s IP address.
const char* ssid = "IdoomFibre_ATg2zkZnS";
const char* password = "MwBUM6bB";
const char* host = "192.168.100.2";
const uint16_t port = 5000;
const char* CUBE_ID = "CUBE01";

uint32_t lastWifiRetry = 0;
const uint32_t WIFI_RETRY_INTERVAL_MS = 10000;

WiFiClient client;
uint32_t sampleIndex = 0;
uint32_t lastSample = 0;
uint32_t lastReconnectAttempt = 0;
const uint32_t SAMPLE_INTERVAL_MS = 20; // nominal 50 Hz
const uint32_t RECONNECT_INTERVAL_MS = 5000;

// ---- MPU6050 direct register access (replaces Adafruit library) ----
const uint8_t MPU_ADDR = 0x68;
const float ACCEL_LSB_PER_G = 4096.0;      // ±8 g
const float GYRO_LSB_PER_DPS = 65.5;       // ±500 deg/s
const float G_TO_MS2 = 9.80665;
const float DEG_TO_RAD_F = 0.017453292519943295;

void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

bool mpuBegin() {
  Wire.beginTransmission(MPU_ADDR);
  if (Wire.endTransmission() != 0) return false;  // no ACK from sensor

  mpuWrite(0x6B, 0x00);   // wake up
  delay(100);
  mpuWrite(0x1A, 0x04);   // DLPF ~21 Hz
  mpuWrite(0x1B, 0x08);   // gyro ±500 deg/s
  mpuWrite(0x1C, 0x10);   // accel ±8 g
  return true;
}

// Reads accel (m/s^2) and gyro (rad/s) in one burst so all values match in time.
bool mpuRead(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)14) != 14) return false;

  int16_t rax = (Wire.read() << 8) | Wire.read();
  int16_t ray = (Wire.read() << 8) | Wire.read();
  int16_t raz = (Wire.read() << 8) | Wire.read();
  Wire.read(); Wire.read();  // temperature, unused
  int16_t rgx = (Wire.read() << 8) | Wire.read();
  int16_t rgy = (Wire.read() << 8) | Wire.read();
  int16_t rgz = (Wire.read() << 8) | Wire.read();

  ax = rax / ACCEL_LSB_PER_G * G_TO_MS2;
  ay = ray / ACCEL_LSB_PER_G * G_TO_MS2;
  az = raz / ACCEL_LSB_PER_G * G_TO_MS2;
  gx = rgx / GYRO_LSB_PER_DPS * DEG_TO_RAD_F;
  gy = rgy / GYRO_LSB_PER_DPS * DEG_TO_RAD_F;
  gz = rgz / GYRO_LSB_PER_DPS * DEG_TO_RAD_F;
  return true;
}

void setup() {

    Serial.begin(115200);
    Wire.begin(21, 22); // SDA, SCL; check your ESP32 board
    if (!mpuBegin()) {
    Serial.println("MPU6050 not found: check wiring and address.");
    while (true) { delay(100); }
    }
    WiFi.mode(WIFI_STA);
    WiFi.begin(ssid, password);
}

void loop() {

      uint32_t now = millis();
      if (now- lastSample < SAMPLE_INTERVAL_MS) return;
      lastSample = now;

      // Increment even when disconnected, so gaps can be identified.
      uint32_t currentSample = sampleIndex++;
      float ax, ay, az, gx, gy, gz;
      if (!mpuRead(ax, ay, az, gx, gy, gz)) return;
      if (!client.connected() && WiFi.status() == WL_CONNECTED &&
      now- lastReconnectAttempt >= RECONNECT_INTERVAL_MS) {
      lastReconnectAttempt = now;
      client.connect(host, port);
      }

      if (WiFi.status() != WL_CONNECTED) {
      if (now - lastWifiRetry >= WIFI_RETRY_INTERVAL_MS) {
        lastWifiRetry = now;
        WiFi.reconnect();
      }
      return; // samples are not buffered during a disconnection
      }

      if (!client.connected()) return;

      
      // Acceleration: m/s^2; angular velocity: rad/s.
      String data = String(CUBE_ID) + "," + String(currentSample) + "," +
      String(now) + "," + String(ax, 4) + "," +
      String(ay, 4) + "," + String(az, 4) + "," +
      String(gx, 4) + "," + String(gy, 4) + "," +
      String(gz, 4) + "\n";
      client.print(data);
      Serial.print(data);
}