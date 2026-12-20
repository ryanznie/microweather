#include <DHT.h>

constexpr uint8_t groveDhtPin = 2;      // S1
constexpr uint8_t groveAnalogPin = A0;  // S2
constexpr uint8_t redAnalogPin = A1;    // S3
constexpr uint8_t threePinDhtPin = 3;   // S4
constexpr unsigned long sampleIntervalMs = 2000;

DHT groveDht(groveDhtPin, DHT11);
DHT threePinDht(threePinDhtPin, DHT11);
unsigned long lastSampleMs;

void printTemperature(float temperatureC) {
  if (isnan(temperatureC)) {
    Serial.print(F("null"));
    return;
  }
  Serial.print(temperatureC, 1);
}

int sampleAdc(uint8_t pin) {
  // Let the ADC input settle when switching from the other thermistor.
  analogRead(pin);
  return analogRead(pin);
}

void setup() {
  Serial.begin(115200);
  groveDht.begin();
  threePinDht.begin();
  lastSampleMs = millis();
}

void loop() {
  const unsigned long timestampMs = millis();
  if (timestampMs - lastSampleMs < sampleIntervalMs) {
    return;
  }
  lastSampleMs = timestampMs;

  // The schedule enforces the interval, so each packet gets a fresh DHT reading.
  const float dhtC = groveDht.readTemperature(/*isFahrenheit=*/false, /*force=*/true);
  const float threePinC = threePinDht.readTemperature(/*isFahrenheit=*/false, /*force=*/true);
  const int groveAdc = sampleAdc(groveAnalogPin);
  const int redAdc = sampleAdc(redAnalogPin);

  // The collector uses YAML to convert the thermistor counts and apply offsets.
  Serial.print(F("{\"timestamp_ms\":"));
  Serial.print(timestampMs);
  Serial.print(F(",\"readings\":{\"S1\":"));
  printTemperature(dhtC);
  Serial.print(F(",\"S4\":"));
  printTemperature(threePinC);
  Serial.print(F("},\"raw_readings\":{\"S1\":"));
  printTemperature(dhtC);
  Serial.print(F(",\"S2\":"));
  Serial.print(groveAdc);
  Serial.print(F(",\"S3\":"));
  Serial.print(redAdc);
  Serial.print(F(",\"S4\":"));
  printTemperature(threePinC);
  Serial.println(F("}}"));
}
