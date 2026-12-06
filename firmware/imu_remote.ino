// ============================================================
// STEP 1 OF THE PIPELINE — Flash this to the ESP32 first.
// This firmware runs on the hardware. It reads the MPU6050
// sensor and streams motion data to your PC over USB serial.
// Both logger.py (data collection) and live_demo.py (AI demo)
// depend on this being uploaded and running on the ESP32.
// ============================================================

#include <Wire.h>
#include <MPU6050.h>

MPU6050 mpu;

int16_t ax_raw, ay_raw, az_raw;
int16_t gx_raw, gy_raw, gz_raw;

float ax, ay, az;
float gx, gy, gz;

bool isStreaming = false;
String command = "";
unsigned long sessionStartTime = 0;

// Bias values found during calibration
float ax_bias = 0.0, ay_bias = 0.0, az_bias = 0.0;
float gx_bias = 0.0, gy_bias = 0.0, gz_bias = 0.0;

bool imuCalibrated = false;

void printHeader() {
  Serial.println("timestamp_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps");
}

void readIMU() {
  mpu.getMotion6(&ax_raw, &ay_raw, &az_raw, &gx_raw, &gy_raw, &gz_raw);

  // Default MPU6050 sensitivity conversion
  ax = ax_raw / 16384.0;
  ay = ay_raw / 16384.0;
  az = az_raw / 16384.0;

  gx = gx_raw / 131.0;
  gy = gy_raw / 131.0;
  gz = gz_raw / 131.0;

  // Apply calibration offsets if available
  if (imuCalibrated) {
    ax -= ax_bias;
    ay -= ay_bias;
    az -= az_bias;
    gx -= gx_bias;
    gy -= gy_bias;
    gz -= gz_bias;
  }
}

void calibrateIMU(int samples = 500) {
  bool wasStreaming = isStreaming;
  isStreaming = false;

  Serial.println("# CALIBRATION_STARTED");
  Serial.println("# Keep the IMU flat and completely still");

  delay(2000);  // time to stop touching the device

  float ax_sum = 0.0, ay_sum = 0.0, az_sum = 0.0;
  float gx_sum = 0.0, gy_sum = 0.0, gz_sum = 0.0;

  int validCount = 0;

  for (int i = 0; i < samples; i++) {
    mpu.getMotion6(&ax_raw, &ay_raw, &az_raw, &gx_raw, &gy_raw, &gz_raw);

    float ax_temp = ax_raw / 16384.0;
    float ay_temp = ay_raw / 16384.0;
    float az_temp = az_raw / 16384.0;

    float gx_temp = gx_raw / 131.0;
    float gy_temp = gy_raw / 131.0;
    float gz_temp = gz_raw / 131.0;

    ax_sum += ax_temp;
    ay_sum += ay_temp;
    az_sum += az_temp;

    gx_sum += gx_temp;
    gy_sum += gy_temp;
    gz_sum += gz_temp;

    validCount++;
    delay(5);
  }

  if (validCount > 0) {
    // Assume flat calibration position:
    // ax ≈ 0 g, ay ≈ 0 g, az ≈ +1 g
    ax_bias = ax_sum / validCount;
    ay_bias = ay_sum / validCount;
    az_bias = (az_sum / validCount) - 1.0;

    // Gyro should be 0 dps when still
    gx_bias = gx_sum / validCount;
    gy_bias = gy_sum / validCount;
    gz_bias = gz_sum / validCount;

    imuCalibrated = true;

    Serial.println("# CALIBRATION_DONE");
    Serial.print("# accel_bias=");
    Serial.print(ax_bias, 4); Serial.print(",");
    Serial.print(ay_bias, 4); Serial.print(",");
    Serial.println(az_bias, 4);

    Serial.print("# gyro_bias=");
    Serial.print(gx_bias, 4); Serial.print(",");
    Serial.print(gy_bias, 4); Serial.print(",");
    Serial.println(gz_bias, 4);
  } else {
    Serial.println("# CALIBRATION_FAILED");
  }

  if (wasStreaming) {
    sessionStartTime = millis();
    printHeader();
    Serial.println("# STREAMING_RESUMED");
    isStreaming = true;
  }
}

void handleCommand(String cmd) {
  cmd.trim();
  cmd.toLowerCase();

  if (cmd == "start") {
    if (!isStreaming) {
      sessionStartTime = millis();
      printHeader();
      Serial.println("# STREAMING_STARTED");
      isStreaming = true;
    }
  }
  else if (cmd == "stop") {
    if (isStreaming) {
      isStreaming = false;
      Serial.println("# STREAMING_STOPPED");
    }
  }
  else if (cmd == "calibrate") {
    calibrateIMU();
  }
}

void setup() {
  Serial.begin(115200);

  Wire.begin(21, 22);
  Wire.setClock(100000);

  mpu.initialize();

  if (mpu.testConnection()) {
    Serial.println("MPU6050 initialized successfully");
  } else {
    Serial.println("ERROR: MPU6050 connection failed");
  }

  Serial.println("Type 'start' to begin streaming");
  Serial.println("Type 'stop' to stop streaming");
  Serial.println("Type 'calibrate' to recalibrate IMU");

  // Optional: auto-calibrate at startup
  calibrateIMU();
}

void loop() {
  if (Serial.available()) {
    command = Serial.readStringUntil('\n');
    handleCommand(command);
  }

  if (isStreaming) {
    readIMU();

    Serial.print(millis() - sessionStartTime);
    Serial.print(",");
    Serial.print(ax, 4); Serial.print(",");
    Serial.print(ay, 4); Serial.print(",");
    Serial.print(az, 4); Serial.print(",");
    Serial.print(gx, 4); Serial.print(",");
    Serial.print(gy, 4); Serial.print(",");
    Serial.println(gz, 4);

    delay(20);  // 50 Hz
  }
}