# Embedded IoT & AURA Hardware Reference
- **AURA Scope:** Wearable safety-support wristband (non-diagnostic irregularity detection); **NO** display, GSR, GNSS, haptics, nRF54L15, MAXM86161, or ESP32.

## Seeed XIAO nRF52840 Sense & Arduino Setup
- **MCU:** Nordic nRF52840 (Cortex-M4F @ 64 MHz, 1 MB Flash, 256 KB RAM, 2 MB QSPI), BLE 5.0; **3.3V GPIO only** (not 5V tolerant).
- **Onboard Sense:** 6-axis IMU (`LSM6DS3TR-C`, internal I2C `0x6A`) + PDM mic (`MSM261D3526H1CPM`, local dB level) + SOS button input.
- **Arduino IDE (`nRF52 v2.9.2`):** Select **Seeed XIAO nRF52840 Sense**. Match BLE library to core (`ArduinoBLE` on Seeed mbed vs `bluefruit.h`/`BLEUart` on Adafruit nRF52).
- **UF2 Bootloader Recovery:** If upload hangs or COM port drops, **double-tap RESET** to mount `XIAO-SENSE` UF2 drive and re-flash.

## Sensors & I2C Bus (`D4` SDA / `D5` SCL @ 3.3V)
- **Bus Wiring:** `D4` -> SDA, `D5` -> SCL, `3V3` -> VCC, shared **GND** across XIAO, MAX30102, TMP117, and battery.
- **Pull-Ups:** Target **2.2 kΩ–4.7 kΩ** to **3.3V** (100/400 kHz). When sharing the bus across breakouts, keep parallel resistance `Req >= 1.5 kΩ` (cut duplicate onboard pull-up jumpers if needed).
- **MAX30102 (PPG / SpO2):** Fixed I2C `0x57`; Red (660 nm) + IR (880 nm) LEDs, 18-bit FIFO, open-drain `INT`. IC core is 1.8V via module LDO—verify breakout pulls SDA/SCL to **3.3V**, not 1.8V/5V.
- **TMP117 (Temp):** I2C `0x48` (`ADD0`=GND; `0x49` VCC, `0x4A` SDA, `0x4B` SCL); ±0.1°C (-20 to 50°C), 16-bit (0.0078125°C/LSB), ~3.5 µA @ 1 Hz. Thermally isolate from MCU, LEDs, and charger.
- **Bring-Up Debug:** Multimeter-check 3.3V rail and shorts first; run an I2C scanner expecting **`0x48`** + **`0x57`** before full sensor libraries.

## BLE UART (Nordic UART Service)
- **NUS UUIDs:** Service `6E400001-B5A3-F393-E0A9-E50E24DCCA9E`; RX Write `...0002`, TX Notify `...0003`. Advertised name: **`"AURA band"`**.
- **Framing & Power:** Default ATT MTU = 23B (20B payload); negotiate larger MTU or send compact CSV/binary frames with paced notifications and sleep/advertising duty-cycling.

## Li-Po Battery Safety (~500 mAh 1S)
- **Cell Limits:** 3.7V nominal, **4.20V max charge**, **3.0–3.2V cutoff**; always use a cell with an integrated **PCM** (overcharge, over-discharge, overcurrent, short-circuit protection).
- **XIAO Charging (`BAT+`/`BAT-`):** Onboard BQ25101 defaults to ~50 mA (~100 mA fast charge when `P0.13` = LOW). **Verify polarity with a multimeter** before connecting—reverse polarity destroys the PMIC.
- **Physical Safety:** Never puncture, crush, fold, or solder directly onto pouch tabs; charge only within **0°C–45°C** and stop immediately on swelling or excess heat.
