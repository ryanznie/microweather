#include <DHT.h>

DHT groveDht(2, DHT11);
DHT threePinDht(3, DHT11);

void printTemperature(float temperatureC) {
  if (isnan(temperatureC)) {
    Serial.print(F("null"));
    return;
  }
  Serial.print(temperatureC, 1);
}

void setup() {
  Serial.begin(115200);
  groveDht.begin();
  threePinDht.begin();
}

void loop() {
  delay(2000);
  const unsigned long timestampMs = millis();
  const float groveTemperatureC = groveDht.readTemperature();
  const float threePinTemperatureC = threePinDht.readTemperature();
  const int groveAdc = analogRead(A0);
  const int keyesAdc = analogRead(A1);

  Serial.print(F("{\"timestamp_ms\":"));
  Serial.print(timestampMs);
  Serial.print(F(",\"dht11_c\":{\"D2\":"));
  printTemperature(groveTemperatureC);
  Serial.print(F(",\"D3\":"));
  printTemperature(threePinTemperatureC);
  Serial.print(F("},\"analog_adc\":{\"A0\":"));
  Serial.print(groveAdc);
  Serial.print(F(",\"A1\":"));
  Serial.print(keyesAdc);
  Serial.println(F("}}"));
}
