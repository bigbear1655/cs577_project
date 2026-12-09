// ============================================================================
//  main.cpp  -  handheld_encoders (PlatformIO), Teensy 4.0 / 4.1
//  4 incremental (A/B quadrature) joint encoders of the handheld gripper -> USB serial
//
//  Encoder  joint                    Teensy pins (A, B)   URDF joint
//  1        평행 grasping             20, 21               grasp      (closing per finger)
//  2        수직 rotation             2, 3                 vertical   (thumb side up / index side down)
//  3        오른쪽 (검지, +Z) 앞뒤     0, 1                 R_tip      (index fingertip fore/aft)
//  4        왼쪽 (엄지, -Z) 앞뒤       22, 23               L_tip      (thumb fingertip fore/aft)
//
//  The firmware sends RAW counts (no sign change). The simulator turns them into joint values and has a
//  per-encoder invert switch for calibration.
//
//  Counts: x4 quadrature (both edges of A and B). 3600 counts per 90 deg = 14400 counts per revolution.
//  Each encoder sits on a module-1, 16-tooth pinion (pitch radius 8 mm):
//      rack travel [mm] = counts * 2*pi/14400 * 8   (= 0.0034907 mm per count, 12.566 mm per 90 deg)
//
//  IMPORTANT: Teensy 4.x pins are 3.3 V only and NOT 5 V tolerant. 5 V push-pull encoder outputs need a
//  level shifter or a divider (e.g. 10k/20k). Open-collector outputs work with the internal pull-ups the
//  Encoder library enables (add 2.2k-4.7k to 3.3 V for long cables / fast motion).
//  Pins 0/1 are Serial1 RX/TX: do not use Serial1 in this firmware.
//
//  On/Off pin: Teensy 4.x switches its own power OFF when On/Off is held LOW for 5 s (SNVS "long press") and back ON
//  0.5 s later if it is still LOW. An On/Off pin that touches GND, or a latching power switch wired to On/Off, makes
//  the board reboot every ~5.8 s and the USB port drop each time. This was measured on the gripper's Teensy 4.0 on
//  2026-11-09: it rebooted 5.3 s after each boot, and 10.3 s after the press time was set to 10 s.
//  Fix the wiring (On/Off must be open, or a momentary push button to GND). Only if On/Off is wired to a latching
//  switch on purpose, build with -D ONOFF_LONGPRESS_OFF=1 (see platformio.ini) to turn the long press off.
//
//  Build: see platformio.ini (env teensy41 or teensy40, USB_SERIAL). The Encoder library comes with the
//  Teensy framework.
//
//  Output (text, one line per sample, default 500 Hz):
//      E,<seq>,<t_us>,<enc1>,<enc2>,<enc3>,<enc4>
//  Info lines start with '#'. Sync marker: S,<seq>,<t_us>
//  The header (sent when the host opens the port) has a "# boot:" line with the reset cause and the uptime, and the
//  CrashReport (as '#' lines) if the last reboot was a crash. seq and the counters restart at 0 after every reboot.
//
//  Commands (send a line ending in CR or LF, case-insensitive):
//      Z        zero all four counters
//      R<hz>    output rate, 1..2000 Hz (e.g. R1000)
//      S        sync: LED on for 100 ms and print an S line (point the GoPro at the LED)
//      P        pause / resume streaming
//      ?        print the info header
// ============================================================================
#include <Arduino.h>
#include <Encoder.h>

static const char *FW = "handheld_encoders v1.1";

#ifndef ONOFF_LONGPRESS_OFF
#define ONOFF_LONGPRESS_OFF 0   // 1 = On/Off held LOW never turns the power off (only for a latching switch on On/Off)
#endif

// ---- pins (A, B) ---------------------------------------------------------------------------------------
static const uint8_t ENC1_A = 20, ENC1_B = 21;   // 1 grasp
static const uint8_t ENC2_A = 2,  ENC2_B = 3;    // 2 vertical
static const uint8_t ENC3_A = 0,  ENC3_B = 1;    // 3 right (index) tip
static const uint8_t ENC4_A = 22, ENC4_B = 23;   // 4 left (thumb) tip

static Encoder enc1(ENC1_A, ENC1_B);
static Encoder enc2(ENC2_A, ENC2_B);
static Encoder enc3(ENC3_A, ENC3_B);
static Encoder enc4(ENC4_A, ENC4_B);

static const int SYNC_LED = LED_BUILTIN;   // pin 13; wire an external LED to another pin if the GoPro must see it
static const uint32_t SYNC_MS = 100;

// ---- state ---------------------------------------------------------------------------------------------
static uint32_t rateHz = 500;
static uint32_t periodUs = 1000000UL / 500;
static elapsedMicros sinceSample;
static elapsedMillis sinceSync;
static bool syncOn = false;
static bool streaming = true;
static bool hostWasOpen = false;
static uint32_t seq = 0;
static uint32_t skipped = 0;          // samples not sent because the USB buffer was full (host not reading)

static char cmd[24];
static uint8_t cmdLen = 0;

static uint32_t bootSRSR = 0;         // SRC_SRSR (reset cause) and SRC_GPR5 (fault marker) read at boot
static uint32_t bootGPR5 = 0;

// ---- helpers -------------------------------------------------------------------------------------------
static const char *resetCause(uint32_t srsr, uint32_t gpr5) {
  if (srsr & SRC_SRSR_LOCKUP_SYSRESETREQ)
    return gpr5 == 0x0BAD00F1 ? "crash (fault auto-reboot)" : "software reboot";
  if (srsr & (SRC_SRSR_WDOG_RST_B | SRC_SRSR_WDOG3_RST_B)) return "watchdog";
  if (srsr & SRC_SRSR_TEMPSENSE_RST_B) return "over-temperature";
  if (srsr & SRC_SRSR_IPP_USER_RESET_B) return "on/off button";
  if (srsr & (SRC_SRSR_JTAG_RST_B | SRC_SRSR_JTAG_SW_RST)) return "JTAG";
  if (srsr & SRC_SRSR_CSU_RESET_B) return "security monitor";
  // On Teensy 4.x an On/Off power cycle also shows up as a plain power-on reset
  if (srsr & SRC_SRSR_IPP_RESET_B) return "power-on (USB plug-in, upload, On/Off held LOW 5 s, or supply dip)";
  return "unknown";
}

class HashPrint : public Print {       // prints through Serial with "# " at the start of every line
 public:
  size_t write(uint8_t b) override {
    if (bol) { Serial.write("# ", 2); bol = false; }
    if (b == '\n') bol = true;
    return Serial.write(b);
  }
 private:
  bool bol = true;
};

static void printInfo() {
  Serial.printf("# %s, rate %lu Hz, counts/rev 14400 (3600 per 90 deg), pinion r 8 mm\n", FW, rateHz);
  Serial.println("# pins: enc1 grasp 20/21, enc2 vertical 2/3, enc3 right(index) 0/1, enc4 left(thumb) 22/23");
  Serial.println("# fields: E,seq,t_us,enc1,enc2,enc3,enc4 (raw counts)");
  Serial.printf("# boot: reset=%s (SRSR 0x%lx), up %lu ms, on/off long-press power-off %s\n",
                resetCause(bootSRSR, bootGPR5), bootSRSR, millis(),
                ONOFF_LONGPRESS_OFF ? "disabled (ONOFF_LONGPRESS_OFF=1)" : "5 s (default)");
  if (CrashReport) {                   // printed once: printing clears it
    HashPrint hp;
    hp.print(CrashReport);
  }
  Serial.printf("# skipped %lu\n", skipped);
}

static void zeroAll() {
  noInterrupts();
  enc1.write(0);
  enc2.write(0);
  enc3.write(0);
  enc4.write(0);
  interrupts();
  Serial.println("# zeroed");
}

static void handleCommand(const char *c) {
  switch (c[0]) {
    case 'z': case 'Z':
      zeroAll();
      break;
    case 'r': case 'R': {
      long hz = atol(c + 1);
      if (hz >= 1 && hz <= 2000) {
        rateHz = (uint32_t)hz;
        periodUs = 1000000UL / rateHz;
        sinceSample = 0;
      }
      Serial.printf("# rate %lu Hz\n", rateHz);
      break;
    }
    case 's': case 'S':
      digitalWriteFast(SYNC_LED, HIGH);
      syncOn = true;
      sinceSync = 0;
      Serial.printf("S,%lu,%lu\n", seq, micros());
      break;
    case 'p': case 'P':
      streaming = !streaming;
      Serial.printf("# streaming %s\n", streaming ? "on" : "off");
      break;
    case '?':
      printInfo();
      break;
    default:
      break;
  }
}

static void readCommands() {
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\n' || ch == '\r') {
      if (cmdLen) {
        cmd[cmdLen] = 0;
        handleCommand(cmd);
        cmdLen = 0;
      }
    } else if (cmdLen < sizeof(cmd) - 1) {
      cmd[cmdLen++] = ch;
    }
  }
}

// ---- Arduino entry points ------------------------------------------------------------------------------
void setup() {
  bootSRSR = SRC_SRSR;
  bootGPR5 = SRC_GPR5;
  SRC_SRSR = bootSRSR;           // write-1-to-clear, so the next boot reports only its own cause
  // On/Off long-press power-off time (SNVS_LPCR BTN_PRESS_TIME: 0 = 5 s default, 3 = off). Written on every boot
  // because the SNVS keeps it while the board has power: a build without the option puts the default back.
  SNVS_LPCR = (SNVS_LPCR & ~SNVS_LPCR_BTN_PRESS_TIME(3)) | SNVS_LPCR_BTN_PRESS_TIME(ONOFF_LONGPRESS_OFF ? 3 : 0);

  pinMode(SYNC_LED, OUTPUT);
  digitalWriteFast(SYNC_LED, LOW);
  Serial.begin(115200);          // USB: the baud value is ignored, it always runs at USB speed
}

void loop() {
  readCommands();

  bool open = Serial.dtr();      // host opened the port -> send the header once
  if (open && !hostWasOpen) {
    printInfo();
  }
  hostWasOpen = open;

  if (syncOn && sinceSync >= SYNC_MS) {
    digitalWriteFast(SYNC_LED, LOW);
    syncOn = false;
  }

  if (sinceSample >= periodUs) {
    sinceSample -= periodUs;
    if (sinceSample > 4 * periodUs) sinceSample = 0;   // fell far behind: resync instead of bursting
    // read all four as close together as possible (each read() is an atomic copy of the counter)
    uint32_t t = micros();
    long c1 = enc1.read();
    long c2 = enc2.read();
    long c3 = enc3.read();
    long c4 = enc4.read();
    seq++;
    if (streaming && open) {
      if (Serial.availableForWrite() >= 64) {
        Serial.printf("E,%lu,%lu,%ld,%ld,%ld,%ld\n", seq, t, c1, c2, c3, c4);
      } else {
        skipped++;               // never block the loop; the host sees the gap in seq
      }
    }
  }
}
