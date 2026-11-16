/* USER CODE BEGIN Header */
/**
 ******************************************************************************
 * @file           : Optical_Tomography/main.c
 * @brief          : Main program body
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
/* Includes ------------------------------------------------------------------*/
#include "main.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "AD7175_8.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
//#define ALL_LED_PINS		(GPIO_PIN_9 | GPIO_PIN_10 | GPIO_PIN_11)

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
SPI_HandleTypeDef hspi1;
SPI_HandleTypeDef hspi3;

UART_HandleTypeDef huart2;
DMA_HandleTypeDef hdma_usart2_tx;

/* USER CODE BEGIN PV */
AD7175_8 *adc;
volatile uint32_t PD_readings[NUM_PDs];
uint32_t data[NUM_PDs][NUM_LEDs + 1];

uint8_t led_frame[LED_FRAME_SIZE];

char tx_frame[TX_FRAME_SIZE];
uint16_t tx_len = 0;
volatile bool tx_busy = false;

uint8_t adc_rx[4];
volatile uint8_t got_mask = 0;
volatile uint8_t collecting = 0; /* 1 while the current LED slot stores samples */
volatile uint8_t skip_count = 0; /* conversions still to drop after the LED update */
volatile uint8_t first_read_channel = 255;
volatile uint8_t read_diag_invalid = 0;
uint8_t first_read_by_led[NUM_LEDs + 1];

//static const uint16_t LED_PINS[NUM_LEDs] = { GPIO_PIN_9, GPIO_PIN_10, GPIO_PIN_11 };
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_DMA_Init(void);
static void MX_SPI1_Init(void);
static void MX_USART2_UART_Init(void);
static void MX_SPI3_Init(void);
/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* ---------------------------------------------------------------------------*/
/* Enable the interrupt on PB4                                                */
/* REQUIRE: PB4 already in EXTI mode.                                         */
/*----------------------------------------------------------------------------*/
static inline void rdy_exti_enable() {
	EXTI->PR1 = (1U << 4); /* 1) clear any stale pending flag  */
	EXTI->IMR1 |= (1U << 4); /* 2) un-mask the line              */
	NVIC_ClearPendingIRQ(EXTI4_IRQn);
	NVIC_EnableIRQ(EXTI4_IRQn);

}

/* ---------------------------------------------------------------------------*/
/* Disable the interrupt on PB4                                               */
/* REQUIRE: PB4 already in EXTI mode.                                         */
/*----------------------------------------------------------------------------*/
static inline void rdy_exti_disable() {
	EXTI->IMR1 &= ~(1U << 4); /* mask line-4; PR1 can still set   */
	NVIC_DisableIRQ(EXTI4_IRQn);
}

/*
 * Change PB4 from SPI3_MISO to EXTI
 * Falling edge triggered external interrupt
 * REQUIRE: PB4 in SPI3_MISO mode.
 */
static inline void rdy_to_exti() {
	GPIOB->MODER &= ~(0x3u << (4 * 2)); /* one AHB write   */
}

/*
 * Change PB4 from EXTI to SPI3_MISO
 * REQUIRE: PB4 in EXTI mode
 */
static inline void rdy_to_spi() {
	GPIOB->MODER = (GPIOB->MODER & ~(0x3u << (4 * 2))) | (0x2u << (4 * 2));
}

/*
 * Prepare SPI3 for register-level reads in the ISR:
 * RXNE on every byte (FRXTH = 1), peripheral enabled.
 * REQUIRE: MX_SPI3_Init done, HAL no longer uses SPI3 afterwards.
 */
static void spi3_raw_init(void) {
	SPI3->CR2 |= SPI_CR2_FRXTH;
	SPI3->CR1 |= SPI_CR1_SPE;
	while (SPI3->SR & SPI_SR_RXNE) /* drop stale bytes */
		(void) *(__IO uint8_t*) &SPI3->DR;
}

/*
 * Clock 4 zero bytes out on SPI3 and read 4 bytes back (DIN stays low).
 * Byte-by-byte lockstep, so the RX FIFO never holds more than one byte.
 * Returns false on timeout; the RX FIFO is flushed in that case.
 */
static inline bool spi3_read4(uint8_t *rx) {
	for (uint8_t i = 0; i < 4; i++) {
		uint32_t n = 0;
		while (!(SPI3->SR & SPI_SR_TXE))
			if (++n > SPI3_SPIN_MAX)
				goto timeout;
		*(__IO uint8_t*) &SPI3->DR = 0;
		n = 0;
		while (!(SPI3->SR & SPI_SR_RXNE))
			if (++n > SPI3_SPIN_MAX)
				goto timeout;
		rx[i] = *(__IO uint8_t*) &SPI3->DR;
	}
	return true;

timeout:
	for (uint32_t n = 0; (SPI3->SR & SPI_SR_BSY) && n < SPI3_SPIN_MAX; n++)
		;
	while (SPI3->SR & SPI_SR_RXNE)
		(void) *(__IO uint8_t*) &SPI3->DR;
	return false;
}

/* ========================================================================= */
/*  1.  Unsigned-32-bit → decimal ASCII                                      */
/*      – works for any 0 … 4 294 967 295                                    */
/*      – returns pointer to first digit (string is NUL-terminated)          */
/* ========================================================================= */
static inline char* u32_to_dec(uint32_t v, char *p_end) {
	char *p = p_end;
	*--p = '\0'; /* terminate                          */
	do {
		*--p = (char) ('0' + (v % 10u));
		v /= 10u;
	} while (v);
	return p;
}

/* ========================================================================= */
/*  2.  Build one CSV frame in `tx_frame` and set `tx_len`                   */
/*      Frame:  <tick_ms mod 100000>,d00,d01,…,d(P,N-1)\r\n                  */
/* ========================================================================= */
static void build_tx_frame(uint32_t tick_ms) {
	char *p = tx_frame;

	/* ---------- timestamp (5 decimal digits max) ----------------------- */
	{
		char tmp[11];
		char *s = u32_to_dec(tick_ms % 10000u, &tmp[10]);
		while (*s)
			*p++ = *s++;
		*p++ = ','; /* field separator                    */
	}

	/* ---------- sensor matrix ------------------------------------------ */
	for (uint8_t led = 0; led < NUM_LEDs + 1; ++led) {
		for (uint8_t pd = 0; pd < NUM_PDs; ++pd) {

			/* convert 24-bit code (0…0xFFFFFF) -------------------------- */
			char tmp[12]; /* 8 digits + '\0' + spare            */
			char *s = u32_to_dec(data[pd][led] & 0xFFFFFFu, &tmp[11]);
			while (*s)
				*p++ = *s++;

			/* add comma or line terminator ------------------------------ */
			*p++ = ',';
		}
	}
	/* Diagnostic tail: first ADC channel for dark slot, then LED1..30.
	 * 255 means this round had an SPI/status/channel/duplicate error. */
	for (uint8_t led = 0; led < NUM_LEDs + 1; ++led) {
		char tmp[5];
		char *s = u32_to_dec(first_read_by_led[led], &tmp[4]);
		while (*s)
			*p++ = *s++;
		*p++ = (led == NUM_LEDs) ? '\r' : ',';
	}
	*p++ = '\n';

	/* total length for UART/DMA transfer -------------------------------- */
	tx_len = (uint16_t) (p - tx_frame);
}

static inline void set_pixel(uint8_t idx, uint8_t br, uint8_t g, uint8_t r,
		uint8_t b) {
	uint8_t *p = &led_frame[4 + idx * 4];
	p[0] = 0xE0 | (br & 0x1F);
	p[1] = g;
	p[2] = r;
	p[3] = b;
}

static void init_frame(void) {
	memset(led_frame, 0x00, 4);
	memset(&led_frame[4 + NUM_LEDs * 4], 0xFF, (NUM_LEDs + 15) / 16);
	for (uint8_t i = 0; i < NUM_LEDs; i++)
	{
		set_pixel(i, 0, 0, 0, 0);
	}
}

/* =========================================================================
 *   EXTI-falling on PA8  (DOUT/RDY ↓)  →  start SPI3 DMA read
 * ========================================================================= */
void HAL_GPIO_EXTI_Callback(uint16_t pin) {
	if (pin != RDY_PIN)
		return;

	/* PB4 switch to SPI3_MISO.
	 * Every conversion is read, including those during the LED update, so
	 * that each stored conversion ran while the previous one was read out. */
	rdy_to_spi();
	bool spi_ok = spi3_read4(adc_rx);

	/* PB4 switch to EXTI, hear next falling edge */
	EXTI->PR1 = (1U << 4); /* clear edges caused by the data bits */
	rdy_to_exti();

	/* Outside the collection window: read and discard */
	if (!collecting)
		return;

	/* Patch for our ADC board: a conversion that overlaps SPI traffic reads low,
	 * so drop the conversion(s) that overlapped the LED update */
	if (skip_count) {
		skip_count--;
		return;
	}

	uint8_t ch;
	uint32_t code;
	if (!spi_ok) {
		read_diag_invalid = 1;
		return;
	}
	ad7175_8_unpack(adc_rx, &ch, &code);
	if (adc_rx[3] & 0x70u) /* ADC_ERROR, CRC_ERROR, REG_ERROR */
		read_diag_invalid = 1;
	if (ch < NUM_PDs) {
		if (got_mask == 0)
			first_read_channel = ch;
		if (got_mask & (1u << ch))
			read_diag_invalid = 1; /* stored first sample may be overwritten */
		PD_readings[ch] = code;
		got_mask |= (1u << ch);
		/* All NUM_PDs samples stored: later reads are discarded */
		if (got_mask == (1u << NUM_PDs) - 1u)
			collecting = 0;
	} else {
		read_diag_invalid = 1;
	}
}

/* =========================================================================
 *   UART-DMA complete → release buffer
 * ========================================================================= */
void HAL_UART_TxCpltCallback(UART_HandleTypeDef *huart) {
	if (huart == &huart2)
		tx_busy = false;
}

/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */
  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_DMA_Init();
  MX_SPI1_Init();
  MX_USART2_UART_Init();
  MX_SPI3_Init();
  /* USER CODE BEGIN 2 */
	HAL_GPIO_WritePin(AD7175_CS_PORT, AD7175_CS_PIN, GPIO_PIN_RESET);
	/* PB4 in SPI3_MISO */
	if (AD7175_8_Init(&adc, &hspi3, GPIOA, GPIO_PIN_12) != 0)
		Error_Handler();
	ad7175_8_start_continuous(adc);
	//ad717x_set_adc_mode(adc, STANDBY); // Set ADC to standby mode, see datasheet page 52.
	init_frame();

	spi3_raw_init(); /* ISR reads SPI3 by registers from here on */
	rdy_to_exti();
	rdy_exti_enable(); /* stays enabled: the ISR reads every conversion */
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
	while (1) {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
		uint32_t now = HAL_GetTick();
		for (uint8_t led = 0; led < NUM_LEDs + 1; led++) {

			// Update LED
			if (led > 0){
				uint8_t prev = (led + NUM_LEDs - 2) % NUM_LEDs;
				set_pixel(prev, 0, 0, 0, 0);
				set_pixel(led - 1, MAX_BRIGHTNESS, 255, 255, 255);
				HAL_SPI_Transmit(&hspi1, led_frame, LED_FRAME_SIZE, HAL_MAX_DELAY);
			}
			else{
				set_pixel(NUM_LEDs - 1, 0, 0, 0, 0);
				HAL_SPI_Transmit(&hspi1, led_frame, LED_FRAME_SIZE, HAL_MAX_DELAY);
			}


			/* Open the collection window: drop SKIP_AFTER_LED conversions
			 * (the first one began before the LED transfer ended), then
			 * store the next NUM_PDs. IRQs off so the ISR sees one state. */
			__disable_irq();
			got_mask = 0;
			first_read_channel = 255;
			read_diag_invalid = 0;
			skip_count = SKIP_AFTER_LED;
			collecting = 1;
			__enable_irq();
			while (got_mask != (1u << NUM_PDs) - 1u)
				__WFI(); /* sleep until done */
			/* Tags the first stored channel of this slot */
			first_read_by_led[led] = read_diag_invalid ? 255 : first_read_channel;

			for (uint8_t pd = 0; pd < NUM_PDs; pd++) {
				data[pd][led] = PD_readings[pd];
			}
		}

		while (tx_busy); /* wait previous frame */
		build_tx_frame(now); /* do not overwrite an active DMA buffer */
		tx_busy = true;
		if (HAL_UART_Transmit_DMA(&huart2, (uint8_t*) tx_frame, tx_len) != HAL_OK)
			Error_Handler();
	}
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the main internal regulator output voltage
  */
  if (HAL_PWREx_ControlVoltageScaling(PWR_REGULATOR_VOLTAGE_SCALE1) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 1;
  RCC_OscInitStruct.PLL.PLLN = 20;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV7;
  RCC_OscInitStruct.PLL.PLLQ = RCC_PLLQ_DIV2;
  RCC_OscInitStruct.PLL.PLLR = RCC_PLLR_DIV4;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV1;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_4) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief SPI1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_SPI1_Init(void)
{

  /* USER CODE BEGIN SPI1_Init 0 */

  /* USER CODE END SPI1_Init 0 */

  /* USER CODE BEGIN SPI1_Init 1 */

  /* USER CODE END SPI1_Init 1 */
  /* SPI1 parameter configuration*/
  hspi1.Instance = SPI1;
  hspi1.Init.Mode = SPI_MODE_MASTER;
  hspi1.Init.Direction = SPI_DIRECTION_2LINES;
  hspi1.Init.DataSize = SPI_DATASIZE_8BIT;
  hspi1.Init.CLKPolarity = SPI_POLARITY_LOW;
  hspi1.Init.CLKPhase = SPI_PHASE_1EDGE;
  hspi1.Init.NSS = SPI_NSS_SOFT;
  hspi1.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_4;
  hspi1.Init.FirstBit = SPI_FIRSTBIT_MSB;
  hspi1.Init.TIMode = SPI_TIMODE_DISABLE;
  hspi1.Init.CRCCalculation = SPI_CRCCALCULATION_DISABLE;
  hspi1.Init.CRCPolynomial = 7;
  hspi1.Init.CRCLength = SPI_CRC_LENGTH_DATASIZE;
  hspi1.Init.NSSPMode = SPI_NSS_PULSE_ENABLE;
  if (HAL_SPI_Init(&hspi1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN SPI1_Init 2 */

  /* USER CODE END SPI1_Init 2 */

}

/**
  * @brief SPI3 Initialization Function
  * @param None
  * @retval None
  */
static void MX_SPI3_Init(void)
{

  /* USER CODE BEGIN SPI3_Init 0 */

  /* USER CODE END SPI3_Init 0 */

  /* USER CODE BEGIN SPI3_Init 1 */

  /* USER CODE END SPI3_Init 1 */
  /* SPI3 parameter configuration*/
  hspi3.Instance = SPI3;
  hspi3.Init.Mode = SPI_MODE_MASTER;
  hspi3.Init.Direction = SPI_DIRECTION_2LINES;
  hspi3.Init.DataSize = SPI_DATASIZE_8BIT;
  hspi3.Init.CLKPolarity = SPI_POLARITY_HIGH;
  hspi3.Init.CLKPhase = SPI_PHASE_2EDGE;
  hspi3.Init.NSS = SPI_NSS_SOFT;
  hspi3.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_4;
  hspi3.Init.FirstBit = SPI_FIRSTBIT_MSB;
  hspi3.Init.TIMode = SPI_TIMODE_DISABLE;
  hspi3.Init.CRCCalculation = SPI_CRCCALCULATION_DISABLE;
  hspi3.Init.CRCPolynomial = 7;
  hspi3.Init.CRCLength = SPI_CRC_LENGTH_DATASIZE;
  hspi3.Init.NSSPMode = SPI_NSS_PULSE_DISABLE;
  if (HAL_SPI_Init(&hspi3) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN SPI3_Init 2 */

  /* USER CODE END SPI3_Init 2 */

}

/**
  * @brief USART2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART2_UART_Init(void)
{

  /* USER CODE BEGIN USART2_Init 0 */

  /* USER CODE END USART2_Init 0 */

  /* USER CODE BEGIN USART2_Init 1 */

  /* USER CODE END USART2_Init 1 */
  huart2.Instance = USART2;
  huart2.Init.BaudRate = 2000000;
  huart2.Init.WordLength = UART_WORDLENGTH_8B;
  huart2.Init.StopBits = UART_STOPBITS_1;
  huart2.Init.Parity = UART_PARITY_NONE;
  huart2.Init.Mode = UART_MODE_TX_RX;
  huart2.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart2.Init.OverSampling = UART_OVERSAMPLING_16;
  huart2.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
  huart2.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
  if (HAL_UART_Init(&huart2) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART2_Init 2 */

  /* USER CODE END USART2_Init 2 */

}

/**
  * Enable DMA controller clock
  */
static void MX_DMA_Init(void)
{

  /* DMA controller clock enable */
  __HAL_RCC_DMA1_CLK_ENABLE();

  /* DMA interrupt init */
  /* DMA1_Channel7_IRQn interrupt configuration */
  HAL_NVIC_SetPriority(DMA1_Channel7_IRQn, 0, 0);
  HAL_NVIC_EnableIRQ(DMA1_Channel7_IRQn);

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_9|GPIO_PIN_10|GPIO_PIN_11, GPIO_PIN_RESET);

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_12, GPIO_PIN_SET);

  /*Configure GPIO pins : PA9 PA10 PA11 PA12 */
  GPIO_InitStruct.Pin = GPIO_PIN_9|GPIO_PIN_10|GPIO_PIN_11|GPIO_PIN_12;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

  /* USER CODE BEGIN MX_GPIO_Init_2 */
	/* Set PB4 as an external interrupt triggered on falling edge */
	RCC->AHB2ENR |= RCC_AHB2ENR_GPIOBEN; /* Set AHB clock to enable bank B */
	RCC->APB2ENR |= RCC_APB2ENR_SYSCFGEN; /* Enable SYSCFG clock */

	SYSCFG->EXTICR[1] &= ~SYSCFG_EXTICR2_EXTI4_Msk;
	SYSCFG->EXTICR[1] |= (0x1u << SYSCFG_EXTICR2_EXTI4_Pos); /* Map PB4 to external interrupt 4 */

	EXTI->RTSR1 &= ~EXTI_RTSR1_RT4;
	EXTI->FTSR1 |= EXTI_FTSR1_FT4;
	EXTI->PR1 = EXTI_PR1_PIF4;
	EXTI->IMR1 |= EXTI_IMR1_IM4;

	HAL_NVIC_SetPriority(EXTI4_IRQn, 0, 0);
  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */
#ifdef __GNUC__
#define PUTCHAR_PROTOTYPE int __io_putchar(int ch)
#else
#define PUTCHAR_PROTOTYPE int fputc(int ch, FILE *f)
#endif /* __GNUC__ */
PUTCHAR_PROTOTYPE {
	HAL_UART_Transmit(&huart2, (uint8_t*) &ch, 1, 0xFFFF);
	return ch;
}

/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
	/* User can add his own implementation to report the HAL error return state */
	__disable_irq();
	while (1) {
	}
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
