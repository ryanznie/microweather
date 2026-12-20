// MicroWeather, Arduino Mega 2560: actual DHT11 temperature and raw A0/A1 ADC.
// Library: "DHT sensor library" by Adafruit (and its Library Manager dependency).
// Analog Celsius conversion and all calibration offsets are applied by Python.
#include <DHT.h>
#include <math.h>

constexpr uint8_t DHT_PIN = 2;
constexpr uint8_t GROVE_ANALOG_PIN = A0;
constexpr uint8_t KEYES_ANALOG_PIN = A1;
constexpr unsigned long SAMPLE_INTERVAL_MS = 2000UL;
DHT dht(DHT_PIN, DHT11);
unsigned long previousSampleMs = 0;

void setup() {
  Serial.begin(115200);
  analogReference(DEFAULT);  // Mega/AVR default ADC reference; record voltage in YAML.
  dht.begin();
}

void loop() {
  const unsigned long now = millis();
  if (static_cast<unsigned long>(now - previousSampleMs) < SAMPLE_INTERVAL_MS) {
    return;
  }
  previousSampleMs = now;
  const float temperatureC = dht.readTemperature();
  // Discard the first sample after changing ADC channels to allow settling.
  analogRead(GROVE_ANALOG_PIN);
  const int groveRaw = analogRead(GROVE_ANALOG_PIN);
  analogRead(KEYES_ANALOG_PIN);
  const int keyesRaw = analogRead(KEYES_ANALOG_PIN);
  const unsigned long sampledAtMs = millis();

  Serial.print(F("{\"timestamp_ms\":"));
  Serial.print(sampledAtMs);
  Serial.print(F(",\"readings\":{\"S1\":{\"raw_value\":"));
  if (isnan(temperatureC)) {
    Serial.print(F("null,\"valid\":false}"));
  } else {
    Serial.print(temperatureC, 2);
    Serial.print(F(",\"valid\":true}"));
  }
  Serial.print(F(",\"S2\":{\"raw_value\":"));
  Serial.print(groveRaw);
  Serial.print(F(",\"valid\":true},\"S3\":{\"raw_value\":"));
  Serial.print(keyesRaw);
  Serial.println(F(",\"valid\":true}}}"));
}
