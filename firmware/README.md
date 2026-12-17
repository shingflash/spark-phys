# 固件说明（星火一号 STM32F407-RT-SPARK）

`main.c` 来自 BSP 示例 `08_sensor_stream`（RT-Thread Studio 的 `STM32F407-RT-SPARK` 板级支持包，本地版本 1.2.0），在其上增加了：
- 板载 19 颗 + 外接 30 颗 WS2812 的灯阵驱动（`drv_neo_pixel` + `drv_matrix_led`，TIM3 PWM + DMA）；
- 自激励 P 相（5 档白光 PRBS，250 ms/步，80 s）；
- 状态 S 循环（10 种灯效，3 s/种）；
- KEY0 触发的 12×8 s 口令（`K` 行 + 蜂鸣器 PB0）；
- 板载红/蓝 LED 的确定性 2-bit 动作通道 `A` 行。

## 需要打开的 BSP 配置（对照 `rtconfig.reference.h`）

```c
#define RT_TICK_PER_SECOND 1000
#define RT_USING_CONSOLE
#define RT_CONSOLE_DEVICE_NAME "uart1"
#define RT_USING_I2C
#define RT_USING_I2C_BITOPS
#define RT_USING_PWM
#define BSP_USING_PWM
#define BSP_USING_PWM3
#define BSP_USING_PWM3_CH2
#define BSP_USING_PWM8
#define BSP_USING_PWM8_CH1
#define BSP_USING_LED_MATRIX
#define BSP_USING_ONBOARD_LED_MATRIX
#define BSP_USING_EXT_LED_MATRIX
#define BSP_EXT_LED_NUMS 30
#define BSP_USING_NEOPIXEL
#define BSP_USING_UART
#define BSP_USING_UART1
#define BSP_USING_I2C
#define BSP_USING_I2C2
#define BSP_I2C2_SCL_PIN 81
#define BSP_I2C2_SDA_PIN 80
#define BSP_USING_I2C3
#define BSP_I2C3_SCL_PIN 64
#define BSP_I2C3_SDA_PIN 65
#define PKG_USING_AP3216C
#define PKG_USING_AP3216C_V200
#define PKG_USING_ICM20608
#define PKG_USING_ICM20608_V100
```

另需在工程里合入软件包 `ap3216c-v2.0.0`、`icm20608-v1.0.0`（RT-Thread 包管理器安装即可），并把 `main.c` 放进 `applications/`。`SConstruct` 里 `RTT_ROOT` 指向 `../../rt-thread`、`libraries_path_prefix` 指向 BSP 自带的 `libraries`（不同 BSP 路径需按实际调整）。

## 引脚（与 main.c 一致）

| 功能 | 引脚 / 外设 |
|---|---|
| 板载红 LED | PF11（低有效） |
| 板载蓝 LED | PF12（低有效） |
| KEY0 | PC0（上拉输入，低有效） |
| 蜂鸣器 | PB0（高有效） |
| 板载 WS2812 ×19 | TIM3_CH2 (PA7) + DMA，`neo_pixel` 索引 0..18 |
| 外接 WS2812 ×30 | TIM3_CH1 (PC6) + DMA，`neo_pixel` 索引 19..48 |
| I2C2 | AP3216C（光感/接近）、ICM20608（六轴） |
| I2C3 | AHT20（温湿度，手写裸驱动，因 aht10 包不等待） |
| 串口控制台 | UART1（ST-Link 虚拟串口，115200 8N1） |

## 串口协议（纯 ASCII 行，每条带 ms 时间戳，自 `g_t0` 起）

```
#SPARK_SENSOR_STREAM v1
#HDR IMU:I,ms,ax,ay,az,gx,gy,gz ...     @100 Hz  加速度 LSB=16384/g，陀螺 131 LSB/dps
#HDR ALS/PS:L,ms,lux*100,ps              @10 Hz  AP3216C
#HDR ACT:A,ms,red,blue (1=on, 300ms hold, xorshift32 seed=0x1234567)
#HDR SEQ:K,ms,seq (KEY0 starts 13 beeps @8s, seq 0..12, PB0 beep)
#HDR STRIP:S,ms,state (WS2812 19 onboard + 30 ext, 3s hold, 0 off 1 onbW16 ... 9 onbB)
#HDR EXC:P,ms,level (onboard white 0/32/64/96/128, 250ms PRBS, seed=0x5EED1234, 320 steps=80s, then 30s state cycle)
#HDR ALS_RAW:R,ms,raw,range (AP3216C raw ALS + range bits, 10Hz; range forced 20661)
#READY
```

与摄像头闭环相关的是 `P,<ms>,<level>`；`S` 是状态循环；`K` 是按键口令；`I/L/T/R/A` 未被本轮实验使用。

## 构建与烧录

- 工具链：`arm-none-eabi-gcc`（任意 >= 10 即可；本实验最后用 PlatformIO 自带 gcc 9.2.1 构建成功；RT-Thread Studio 自带 gcc 10.3.1 亦可）。
- 构建：在工程目录用 RT-Thread 的 `scons`（或 RT-Thread Studio 的 Build 按钮）。注意 `scons.bat` 需要在 `cmd` 下工作（用系统 Python27 的 `scons` 包），构建约 1 分钟。
- 烧录：ST-Link SWD，`STM32_Programmer_CLI -c port=SWD mode=UR -w rt-thread.elf -v -rst`，或用 RT-Thread Studio 的 Download。
- 打开串口验证：115200 8N1，应立刻看到 `#SPARK_SENSOR_STREAM v1`、各 `#HDR`、`#READY`，随后 `P` 行约每 250 ms 一条进入 P 相（上电先 30 s S 循环）。

## 备注

- 固件里 KEY0 口令、`A` 通道、`S` 状态循环都是之前「人做动作 / 板载灯做动作」阶段的遗留，保留以便复现旧实验；摄像头闭环只需要 P 相与 LED 灯阵。
- 旧数据采集里用过的线程（IMU/温湿度/光感）在 `main.c` 中仍会启动，便于同时录多传感器；如果只需要灯与串口，可注释掉对应线程启动。
