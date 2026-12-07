/*
 ===============================================================================
 SMART MANUFACTURING ACOUSTIC INSPECTION & CRACK DETECTION (VIT-IND-03)
 ARDUINO HIGH-SPEED SENSOR SAMPLING FIRMWARE
 Compatible with: Arduino Uno, Nano, Mega, Pro Mini, and ESP32
 ===============================================================================
 
 Supports Two Inspection Modalities:
 -----------------------------------
 OPTION 1: Non-Contact Acoustic Resonance Testing (Manual Tap / Air Mic)
   - Sensor: MAX4466 Electret Microphone Module (with Gain Trimmer)
   - Wiring:
       VCC  -> Arduino 3.3V or 5V (3.3V gives lower electrical noise)
       GND  -> Arduino GND
       OUT  -> Arduino Analog Pin A0
 
 OPTION 2: Surface-Attached Contact Testing (Structural Surface Waves)
   - Sensor: 27mm / 35mm Piezoelectric Ceramic Disc (PZT Transducer)
   - Wiring:
       Inner Red Wire (+)   -> Arduino Analog Pin A0
       Outer Black Wire (-) -> Arduino GND
       Resistor (1 MΩ)      -> In parallel between A0 and GND (protects ADC & bleeds static charge)
       Mounting             -> Coupled to metal part using small neodymium magnet, acoustic wax, or Blu-Tack.
 
 Sampling Rate: ~9.6 kHz (ATmega ADC Prescaler = 16)
 Baud Rate: 115200 bps
 ===============================================================================
*/

const int SENSOR_PIN = A0;
const int LED_PIN = 13;

// Calibration & Impact Triggering
const int AMBIENT_BIAS = 512;          // Center point for 10-bit ADC (2.5V on 5V scale)
const int TRIGGER_THRESHOLD = 80;      // Amplitude deviation to detect a manual tap strike
const int BURST_SAMPLES = 2048;        // Collect ~200ms - 250ms burst of high-speed ring decay

// Fast ADC Sampling Configuration for ATmega328P (Uno/Nano)
void setupFastADC() {
#if defined(__AVR_ATmega328P__) || defined(__AVR_ATmega168__)
    // Set ADC prescaler to 16 (16MHz / 16 = 1MHz ADC clock -> ~77 kHz conversion rate)
    ADCSRA &= ~(bit(ADPS0) | bit(ADPS1) | bit(ADPS2)); // Clear prescaler bits
    ADCSRA |= bit(ADPS2);                              // Set prescaler to 16 (0b100)
#endif
}

void setup() {
    Serial.begin(115200);
    while (!Serial) {
        ; // Wait for serial port to connect
    }
    
    pinMode(SENSOR_PIN, INPUT);
    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);
    
    setupFastADC();
    
    // Announce ready status to Python Bridge
    Serial.println("STATUS:READY:VIT-IND-03:SENSOR_INITIALIZED");
}

void loop() {
    // Check if Python Bridge requested a manual sample burst or continuous mode
    if (Serial.available() > 0) {
        char cmd = Serial.read();
        if (cmd == 'R' || cmd == 'r') {
            // "Record" trigger commanded by Python
            captureAndStreamBurst();
        } else if (cmd == 'P' || cmd == 'p') {
            // Ping command
            Serial.println("STATUS:PONG");
        }
    }
    
    // Auto-Trigger Mode: Listen for a tap impact
    int val = analogRead(SENSOR_PIN);
    if (abs(val - AMBIENT_BIAS) > TRIGGER_THRESHOLD) {
        digitalWrite(LED_PIN, HIGH);
        captureAndStreamBurst();
        digitalWrite(LED_PIN, LOW);
        delay(200); // Debounce following the ring down
    }
}

// Captures a burst of high-speed samples immediately after impact
void captureAndStreamBurst() {
    Serial.println("START_BURST");
    
    // Transmit BURST_SAMPLES raw analog readings
    for (int i = 0; i < BURST_SAMPLES; i++) {
        int rawVal = analogRead(SENSOR_PIN);
        // Transmit raw 10-bit sample (0 - 1023)
        Serial.println(rawVal);
    }
    
    Serial.println("END_BURST");
}
