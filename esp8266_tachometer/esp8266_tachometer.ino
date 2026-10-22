// Falcon Eye tachometer  --  Wemos D1 mini (ESP8266) + ULN2003 + 28BYJ-48
// WiFi (PC hotspot) -> Mosquitto on the PC -> needle 0..180 degrees.
// Library needed: "PubSubClient" (Nick O'Leary).  Board: "LOLIN(WEMOS) D1 R2 & mini".

#include <ESP8266WiFi.h>
#include <PubSubClient.h>

// ---------------- CONFIG: edit these ----------------
const char* WIFI_SSID = "darius";
const char* WIFI_PASS = "darius12";
const char* MQTT_HOST = "192.168.137.1";   // the PC's IP on its own hotspot (check with ipconfig)
const int   MQTT_PORT = 1883;

const char* TOPIC_NEEDLE = "falcon/eye/needle";      // "0".."180"
const char* TOPIC_STATUS = "falcon/eye/tach/status";

// ULN2003 IN1..IN4  ->  Wemos D1 mini pins
const uint8_t PIN_IN1 = D1;   // GPIO5
const uint8_t PIN_IN2 = D2;   // GPIO4
const uint8_t PIN_IN3 = D5;   // GPIO14
const uint8_t PIN_IN4 = D6;   // GPIO12

// ---------------- stepper -> degrees ----------------
// 28BYJ-48: 2048 full steps per output revolution (4096 in half-step mode).
// We use half-stepping (smoother, more torque):
const float STEPS_PER_REV = 4096.0;
const float STEPS_PER_DEG = STEPS_PER_REV / 360.0;   // ~11.378
const float SWEEP_DEG     = 180.0;                   // needle travel: 0..180
const long  MAX_STEPS     = (long)(SWEEP_DEG * STEPS_PER_DEG);   // 2048
const long  CENTER_STEPS  = MAX_STEPS / 2;           // needle = 90 deg
const unsigned long STEP_INTERVAL_US = 1200;         // ~830 steps/s; raise if it skips

// Half-step sequence for IN1..IN4
const uint8_t SEQ[8][4] = {
  {1,0,0,0},{1,1,0,0},{0,1,0,0},{0,1,1,0},
  {0,0,1,0},{0,0,1,1},{0,0,0,1},{1,0,0,1}
};

long currentSteps = CENTER_STEPS;   // needle position, steps from 0-degree end
long targetSteps  = CENTER_STEPS;
uint8_t phase = 0;
unsigned long lastStepUs = 0;
unsigned long lastMoveMs = 0;

WiFiClient wifi;
PubSubClient mqtt(wifi);

long degToSteps(float deg) {
  deg = constrain(deg, 0.0f, SWEEP_DEG);
  return (long)(deg * STEPS_PER_DEG + 0.5f);
}

void coilsOff() {
  digitalWrite(PIN_IN1, LOW); digitalWrite(PIN_IN2, LOW);
  digitalWrite(PIN_IN3, LOW); digitalWrite(PIN_IN4, LOW);
}

void writePhase(uint8_t p) {
  digitalWrite(PIN_IN1, SEQ[p][0]); digitalWrite(PIN_IN2, SEQ[p][1]);
  digitalWrite(PIN_IN3, SEQ[p][2]); digitalWrite(PIN_IN4, SEQ[p][3]);
}

// Non-blocking: called every loop(), takes at most one step when it is due.
void stepperRun() {
  if (currentSteps == targetSteps) {
    if (millis() - lastMoveMs > 500) coilsOff();   // stop heating the motor when idle
    return;
  }
  unsigned long now = micros();
  if (now - lastStepUs < STEP_INTERVAL_US) return;
  lastStepUs = now;
  lastMoveMs = millis();

  if (targetSteps > currentSteps) { phase = (phase + 1) & 7; currentSteps++; }
  else                            { phase = (phase + 7) & 7; currentSteps--; }
  writePhase(phase);
}

void onMessage(char* topic, byte* payload, unsigned int len) {
  char buf[16];
  len = min(len, (unsigned int)(sizeof(buf) - 1));
  memcpy(buf, payload, len);
  buf[len] = 0;
  float deg = atof(buf);                 // 0 = far left, 90 = centre, 180 = far right
  targetSteps = degToSteps(deg);
}

void wifiConnect() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    stepperRun();
    delay(1);
    static unsigned long t = 0;
    if (millis() - t > 500) { t = millis(); Serial.print("."); }
  }
  Serial.print("\nIP: "); Serial.println(WiFi.localIP());
}

void mqttConnect() {
  while (!mqtt.connected()) {
    String id = "falcon_tach_" + String(ESP.getChipId(), HEX);
    if (mqtt.connect(id.c_str(), TOPIC_STATUS, 0, true, "offline")) {
      mqtt.publish(TOPIC_STATUS, "online", true);
      mqtt.subscribe(TOPIC_NEEDLE);
      Serial.println("MQTT connected, subscribed");
    } else {
      Serial.print("MQTT fail rc="); Serial.println(mqtt.state());
      unsigned long t = millis();
      while (millis() - t < 2000) { stepperRun(); delay(1); }
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_IN1, OUTPUT); pinMode(PIN_IN2, OUTPUT);
  pinMode(PIN_IN3, OUTPUT); pinMode(PIN_IN4, OUTPUT);
  coilsOff();
  // The needle has no position sensor: place it at the CENTRE (90 deg) by hand
  // before powering the board. That is what "currentSteps = CENTER_STEPS" assumes.

  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setCallback(onMessage);
  wifiConnect();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) wifiConnect();
  if (!mqtt.connected()) mqttConnect();
  mqtt.loop();
  stepperRun();
}
