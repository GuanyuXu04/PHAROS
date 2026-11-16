# Optical Sensor Data Acquisition & LED Multiplexing

Firmware for a **NUCLEO-L432KC** board that

1. reads 7 analog channels (6 **ADPD2211** photodiodes plus one auxiliary channel) through an **AD7175-8** 24-bit ADC in continuous-read mode, and
2. time-multiplexes a daisy chain of 30 **SK9822-EC20** addressable LEDs,

and streams one CSV line per scan to the host PC over the ST-LINK virtual COM port at 2 Mbaud.

This is the firmware version of 2026-10-23 (source: `Optical_Tomography` repository, commit `b61adb3`). It contains the fix for the first-read error described in [`CHANGELOG.md`](CHANGELOG.md). The published dataset was recorded with the version before that fix; see the changelog for what differs.

<img width="362" height="361" alt="image" src="https://github.com/user-attachments/assets/faa30987-2440-4382-b758-cccd1818bfc7" />

<img width="1075" height="958" alt="image" src="https://github.com/user-attachments/assets/d9bf045e-78c8-4ed2-8cc2-aec65b2b5425" />

---

## Hardware

| Part          | Qty | Configuration in this firmware |
| ------------- | --- | ------------------------------ |
| NUCLEO-L432KC | 1   | STM32L432KC, SYSCLK 80 MHz (HSI 16 MHz, PLLM = 1, PLLN = 20, PLLR = 4) |
| AD7175-8      | 1   | 24-bit Σ-Δ ADC; AIN0–AIN6 single-ended against AINCOM; unipolar; internal 2.5 V reference with reference buffers on; analog input buffers off; Sinc5+Sinc1, ODR code 0 |
| ADPD2211      | 6   | Photodiode with current-output amplifier, 100 kΩ load resistor to ground, read on AIN1–AIN6 |
| SK9822-EC20   | 30  | Addressable LEDs in one daisy chain, white (R = G = B = 255), global brightness 20/31 |

## Wiring

### MCU side (taken from the code)

Pin labels in brackets are the NUCLEO-L432KC (Arduino Nano layout) header names. Check them against the board user manual UM1956 before wiring, including the solder bridges that connect some analog header pins to other pins by default.

| MCU pin | Header | Function | Connects to |
| ------- | ------ | -------- | ----------- |
| PA5  | A4  | SPI1_SCK  | SK9822 chain, clock in (CI) of the first LED |
| PA7  | A6  | SPI1_MOSI | SK9822 chain, data in (DI) of the first LED |
| PA6  | A5  | SPI1_MISO | not connected (configured by CubeMX, unused) |
| PB3  | D13 | SPI3_SCK  | AD7175-8 SCLK |
| PB4  | D12 | SPI3_MISO, and EXTI4 between transfers | AD7175-8 DOUT/RDY |
| PB5  | D11 | SPI3_MOSI | AD7175-8 DIN |
| PA12 | D2  | GPIO output | AD7175-8 CS (held low after initialisation) |
| PA2 / PA15 | — | USART2 TX / RX | ST-LINK virtual COM port (USB), no wire needed |
| PA9, PA10, PA11 | D1, D0, D10 | GPIO outputs, driven low | unused, left over from an earlier LED test |
| GND | GND | — | common ground of the ADC board, the photodiodes and the LED supply |

### ADC inputs

| ADC input | Channel name in the data | Signal |
| --------- | ------------------------ | ------ |
| AIN0 | P0 | Auxiliary channel, connected to a [EVAL-ADPD2211](https://www.analog.com/en/resources/evaluation-hardware-and-software/evaluation-boards-kits/eval-adpd2211.html#eb-overview) evaluation board.|
| AIN1–AIN6 | P1–P6 | ADPD2211 outputs.|

---

## Peripheral configuration (CubeMX `.ioc` and `main.c`)

| Peripheral | Setting |
| ---------- | ------- |
| SPI1 (LEDs) | Full-duplex master, 8 bit, prescaler 4 → **20 Mbit/s**, CPOL low / CPHA 1st edge (mode 0) |
| SPI3 (ADC) | Full-duplex master, 8 bit, prescaler 4 → **20 Mbit/s**, CPOL high / CPHA 2nd edge (mode 3, required by the AD7175-8) |
| USART2 (PC) | 2 000 000 baud, 8-N-1, TX by DMA1 channel 7 (normal mode) |
| NVIC | DMA1_Ch7, USART2 and EXTI4 all at priority 0 |

EXTI4 on PB4 is not set up in CubeMX: PB4 is configured there as SPI3_MISO, and `MX_GPIO_Init()` sets up EXTI4 (falling edge) in its `USER CODE BEGIN MX_GPIO_Init_2` section. Keep that block when regenerating code.

### AD7175-8 register setup (`Core/Inc/AD7175_8.h`)

| Register | Setting |
| -------- | ------- |
| IFMODE | DATA_STAT = 1 (status byte appended to every result), CRC off; CONT_READ = 1 set after initialisation |
| ADCMODE | Internal reference enabled, continuous conversion, SING_CYC = 0 |
| CH0–CH6 | Enabled, setup 0, AINx → AINCOM |
| SETUPCON0 | Unipolar, internal 2.5 V reference, reference buffers on, input buffers off |
| FILTCON0 | Sinc5+Sinc1, ODR code 0, enhanced 50/60 Hz filter off |

With 7 channels enabled the ADC cycles through them continuously. One conversion, including the channel switch, takes about 34 µs (measured).

---

## PB4 dual role (SPI ⇄ EXTI)

PB4 is the ADC data output during SPI transfers and the RDY falling-edge interrupt line between them. The firmware switches the pin mode directly:

```c
static inline void rdy_to_exti(void) {          /* PB4 -> input, EXTI4 sees RDY */
    GPIOB->MODER &= ~(0x3u << (4 * 2));
}
static inline void rdy_to_spi(void) {           /* PB4 -> alternate function SPI3_MISO */
    GPIOB->MODER = (GPIOB->MODER & ~(0x3u << (4 * 2))) | (0x2u << (4 * 2));
}
```

After `AD7175_8_Init()` the HAL no longer touches SPI3. `spi3_raw_init()` sets FRXTH and enables the peripheral, and the interrupt handler reads the 4 result bytes by registers (`spi3_read4()`), which is much faster than `HAL_SPI_TransmitReceive()`.

## Runtime flow

1. The ADC runs freely and the RDY interrupt stays enabled all the time. The handler (`HAL_GPIO_EXTI_Callback`) reads **every** conversion: switch PB4 to SPI, read 4 bytes (24-bit result + status byte), clear the edges caused by the data bits, switch PB4 back to EXTI.
2. The main loop walks through 31 slots per scan. Slot 0 is dark (all LEDs off). In slot *k* = 1…30 the previous LED is switched off and LED *k* on, with one SPI1 transfer of the whole chain.
3. After each LED transfer the main loop opens a collection window: the handler discards the next **2** conversions (`SKIP_AFTER_LED`) and then stores one result per channel until all 7 are present. Results with an SPI timeout, an error bit in the status byte, an invalid channel number or a repeated channel mark the slot as invalid. Outside the window, results are read and discarded.
4. After 31 slots the frame is formatted and sent by UART DMA. The firmware waits for the previous DMA transfer to finish before it overwrites the buffer.

One scan takes about 14 ms (about 71 frames per second).

## Serial output format

One ASCII line per scan, comma separated, ending in `\r\n`, 249 fields:

```
t, L0P0..L0P6, L1P0..L1P6, ..., L30P0..L30P6, tag0, tag1, ..., tag30
```

| Field | Meaning |
| ----- | ------- |
| `t` | `HAL_GetTick()` in ms modulo 10000 at the start of the scan |
| `LkPc` | Raw 24-bit ADC code (0 … 16 777 215) of channel *c* in slot *k*; slot 0 is dark, slot *k* ≥ 1 has LED *k* on |
| `tagk` | Diagnostic: the ADC channel (0–6) of the first stored result in slot *k*, or 255 if the slot was invalid |

The first 218 fields have the same layout as the firmware used for the published dataset. The Pharos tools (`tools/interface.py`, `tools/collect_data.py`, `tools/collect_optical.py`, `tools/d2v.py`) accept lines with 218 or 249 fields and use only the first 218; the tags are not saved. The model input uses P1–P6 of slots 1–30 (180 values).

## Before recording

The readings drift for several minutes after power-up as the board warms up (time constant about 11 min; the drift falls below 0.01 % per minute after about 23 min). Leave the sensor powered for **at least 30 minutes** before recording.

---

## Building

The ST-provided libraries (`Drivers/CMSIS` and `Drivers/STM32L4xx_HAL_Driver`) are not part of this repository. To build, open `Optical_Tomography.ioc` in STM32CubeIDE and let it generate them (Project > Generate Code), or copy them from the STM32CubeL4 package. The application code is in `Core/` and the AD717x driver is in `Drivers/AD717x/`. `Optical_Tomography Debug.launch` is the ST-LINK debug configuration used to flash the board.

## References

* **ADPD2211** datasheet (Analog Devices)
* **AD7175-8** datasheet (Analog Devices)
* **SK9822-EC20** datasheet
* **STM32L432** reference manual (RM0394) and NUCLEO-L432KC user manual (UM1956)
