/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.h
  * @brief          : Header for main.c file.
  *                   This file contains the common defines of the application.
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2025 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */

/* Define to prevent recursive inclusion -------------------------------------*/
#ifndef __MAIN_H
#define __MAIN_H

#ifdef __cplusplus
extern "C" {
#endif

/* Includes ------------------------------------------------------------------*/
#include "stm32l4xx_hal.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */

/* USER CODE END Includes */

/* Exported types ------------------------------------------------------------*/
/* USER CODE BEGIN ET */

/* USER CODE END ET */

/* Exported constants --------------------------------------------------------*/
/* USER CODE BEGIN EC */

/* USER CODE END EC */

/* Exported macro ------------------------------------------------------------*/
/* USER CODE BEGIN EM */

/* USER CODE END EM */

/* Exported functions prototypes ---------------------------------------------*/
void Error_Handler(void);

/* USER CODE BEGIN EFP */

/* USER CODE END EFP */

/* Private defines -----------------------------------------------------------*/
#define MCO_Pin GPIO_PIN_0
#define MCO_GPIO_Port GPIOA
#define VCP_TX_Pin GPIO_PIN_2
#define VCP_TX_GPIO_Port GPIOA
#define SWDIO_Pin GPIO_PIN_13
#define SWDIO_GPIO_Port GPIOA
#define SWCLK_Pin GPIO_PIN_14
#define SWCLK_GPIO_Port GPIOA
#define VCP_RX_Pin GPIO_PIN_15
#define VCP_RX_GPIO_Port GPIOA

/* USER CODE BEGIN Private defines */
#define AD7175_8_INIT
#define NUM_PDs				7
#define NUM_LEDs			30
#define MAX_BRIGHTNESS		20

#define MAX_DIGIT_24B		8		/* 0xFFFFFF = 16777215, 8 bytes on UART */
#define TIMESTAMP_DIGITS	4		/* Wrap around at 9999 */
/* Append one first-read channel (0..6, or 255 if invalid) per LED slot. */
#define TX_FRAME_SIZE		(TIMESTAMP_DIGITS + 1 + NUM_PDs * (NUM_LEDs + 1) * (MAX_DIGIT_24B + 1) + (NUM_LEDs + 1) * 4 + 2 + 1)
#define LED_FRAME_SIZE		(4 + NUM_LEDs * 4 + (NUM_LEDs + 15) / 16)

#define AD7175_CS_PORT   	GPIOA
#define AD7175_CS_PIN    	GPIO_PIN_12			/* PA12 for CS */
#define RDY_GPIO          	GPIOB
#define RDY_PIN           	GPIO_PIN_4          /* PB4 for both EXTI and SPI3_MISO */

#define SKIP_AFTER_LED		2		/* conversions dropped after each LED update */
#define SPI3_SPIN_MAX		1000	/* poll limit per SPI3 flag wait (~1 byte = 16 cycles) */

/* USER CODE END Private defines */

#ifdef __cplusplus
}
#endif

#endif /* __MAIN_H */
