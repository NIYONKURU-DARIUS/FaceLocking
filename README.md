# Falcon Eye tachometer

Camera -> face_tracker (falcon_mqtt.py, paho) -> Mosquitto on PC -> ESP8266 -> 28BYJ-48 needle.

## 1. Wiring (Wemos D1 mini -> ULN2003 board)
| ULN2003 | Wemos D1 mini | GPIO |
|---|---|---|
| IN1 | D1 | 5 |
| IN2 | D2 | 4 |
| IN3 | D5 | 14 |
| IN4 | D6 | 12 |
| + (5V) | 5V | |
| - (GND) | G | |
Motor plugs into the white ULN2003 socket. Ground must be common.

## 2. PC
1. Turn on the Windows Mobile Hotspot (2.4 GHz band; ESP8266 can't use 5 GHz). The PC is usually `192.168.137.1` (check `ipconfig`).
2. Start Mosquitto with the included config: `mosquitto -c mosquitto.conf -v`
3. Allow TCP 1883 in Windows Firewall (inbound).
4. `pip install paho-mqtt` (v2.x) and copy `falcon_mqtt.py` into `face-recognition-5pt/src/`.

## 3. ESP8266
Arduino IDE -> install ESP8266 board package + `PubSubClient`. Edit SSID/password/MQTT_HOST at top of the sketch, select *LOLIN(WEMOS) D1 R2 & mini*, upload.
**Set the needle by hand to the centre (90 deg) before powering it.**

## 4. Run
    cd face-recognition-5pt
    python -m src.falcon_mqtt --broker 192.168.137.1
    python -m src.falcon_mqtt --broker 192.168.137.1 --target DariusN   # only follow an enrolled person

Test the needle without the camera:
    mosquitto_pub -h 192.168.137.1 -t falcon/eye/needle -m 0     (far left)
    mosquitto_pub -h 192.168.137.1 -t falcon/eye/needle -m 180   (far right)

## Mapping
- (0,0) = frame centre, +x right, +y up. Image is mirrored by default so your right = needle right.
- angle = atan(x_px / f), f = (W/2)/tan(HFOV/2). Set `--hfov` to your webcam (60 is typical; 70-78 for wide ones).
- needle = 90 + angle/(HFOV/2) * 90, so the frame edges = full sweep (0 / 180).
- Stepper: half-step, 4096 steps/rev -> 11.378 steps per degree -> 2048 steps for 180 deg.