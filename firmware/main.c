/*
 * 星火一号 (STM32F407) 多传感器统一时基流式采集
 *   输出 (uart1 -> ST-Link VCP, 115200 8N1), 纯 ASCII 行, 每条带 ms 时间戳
 *   I,<ms>,<ax>,<ay>,<az>,<gx>,<gy>,<gz>   @100Hz  accel/gyro (LSB: 16384/g, 131/dps)
 *   L,<ms>,<lux_x100>,<ps>                 @10Hz   AP3216C on i2c2
 *   T,<ms>,<temp_x100>,<humi_x100>         @1Hz    AHT20 on i2c3
 *   # 开头为注释/状态行
 */

#include <rtthread.h>
#include <rtdevice.h>
#include <board.h>
#include <stdio.h>
#include "ap3216c.h"
#include "icm20608.h"
#include <drv_neo_pixel.h>

#define IMU_PERIOD_MS 10
#define ALS_PERIOD_MS 100
#define TH_PERIOD_MS 1000

/* deterministic LED action channel: 2 bits (red, blue), active low */
#define ACT_PERIOD_MS 300
#define ACT_SEED      0x1234567u
#define PIN_LED_B     GET_PIN(F, 11)
#define PIN_LED_R     GET_PIN(F, 12)
#define LED_ON        (0)
#define LED_OFF       (1)
#define PIN_KEY0      GET_PIN(C, 0)
#define PIN_BEEP      GET_PIN(B, 0)
#define PROTO_SLOT_MS 8000
#define PROTO_SLOTS   12
#define STRIP_NUMS    (19 + 30)
#define STRIP_PERIOD_MS 3000
#define ST_NUM        10
#define EXC_LEVELS    5
#define EXC_STEP_MS   250
#define EXC_STEPS     320

typedef struct
{
    rt_uint8_t onb, ext;
    rt_uint8_t r, g, b;
} strip_state_t;

static const strip_state_t g_strip_states[ST_NUM] =
{
    {0, 0,   0,   0,   0},  /* 0 off */
    {1, 0,  16,  16,  16},  /* 1 onboard white 16 */
    {1, 0,  64,  64,  64},  /* 2 onboard white 64 */
    {1, 0, 128, 128, 128},  /* 3 onboard white 128 */
    {0, 1,  32,  32,  32},  /* 4 ext white 32 */
    {0, 1,  96,  96,  96},  /* 5 ext white 96 */
    {1, 1,  48,  48,  48},  /* 6 both white 48 */
    {1, 0, 128,   0,   0},  /* 7 onboard red 128 */
    {1, 0,   0, 128,   0},  /* 8 onboard green 128 */
    {1, 0,   0,   0, 128},  /* 9 onboard blue 128 */
};

static const rt_uint8_t g_exc_level[EXC_LEVELS] = {0, 32, 64, 96, 128};

static rt_mutex_t g_tx;
static rt_tick_t g_t0;
static struct rt_i2c_bus_device *g_i2c2 = RT_NULL;
static struct rt_i2c_bus_device *g_i2c3 = RT_NULL;

static void tx_line(const char *s)
{
    rt_mutex_take(g_tx, RT_WAITING_FOREVER);
    rt_kprintf("%s", s);
    rt_mutex_release(g_tx);
}

/* ---- AHT20 raw driver (the aht10 pkg does not wait between trigger and read) ---- */
static rt_err_t aht20_cmd(rt_uint8_t c0, rt_uint8_t c1, rt_uint8_t c2)
{
    rt_uint8_t buf[3] = {c0, c1, c2};
    struct rt_i2c_msg msg;

    msg.addr  = 0x38;
    msg.flags = 0;
    msg.buf   = buf;
    msg.len   = 3;
    return (rt_i2c_transfer(g_i2c3, &msg, 1) == 1) ? RT_EOK : -RT_ERROR;
}

static rt_err_t aht20_read(float *temp, float *humi)
{
    rt_uint8_t buf[6];
    struct rt_i2c_msg msg;
    rt_uint32_t raw_h, raw_t;
    int retry;

    if (aht20_cmd(0xAC, 0x33, 0x00) != RT_EOK)
        return -RT_ERROR;

    rt_thread_mdelay(80);

    for (retry = 0; retry < 5; retry++)
    {
        msg.addr  = 0x38;
        msg.flags = RT_I2C_RD;
        msg.buf   = buf;
        msg.len   = 6;
        if (rt_i2c_transfer(g_i2c3, &msg, 1) != 1)
            return -RT_ERROR;
        if ((buf[0] & 0x80) == 0)
            break;
        rt_thread_mdelay(10);
    }
    if (retry == 5)
        return -RT_ETIMEOUT;

    raw_h = ((rt_uint32_t)buf[1] << 12) | ((rt_uint32_t)buf[2] << 4) | ((rt_uint32_t)buf[3] >> 4);
    raw_t = (((rt_uint32_t)buf[3] & 0x0F) << 16) | ((rt_uint32_t)buf[4] << 8) | buf[5];
    *humi = (float)raw_h * 100.0f / 1048576.0f;
    *temp = (float)raw_t * 200.0f / 1048576.0f - 50.0f;
    return RT_EOK;
}

static void imu_entry(void *arg)
{
    icm20608_device_t dev = (icm20608_device_t)arg;
    char buf[96];
    rt_tick_t next = rt_tick_get();
    int errors = 0;

    while (1)
    {
        rt_int16_t ax, ay, az, gx, gy, gz;
        rt_tick_t t = rt_tick_get();

        if (icm20608_get_accel(dev, &ax, &ay, &az) == RT_EOK &&
            icm20608_get_gyro(dev, &gx, &gy, &gz) == RT_EOK)
        {
            rt_snprintf(buf, sizeof(buf), "I,%u,%d,%d,%d,%d,%d,%d\n",
                        (unsigned)(t - g_t0), ax, ay, az, gx, gy, gz);
            tx_line(buf);
            errors = 0;
        }
        else if (++errors <= 3)
        {
            tx_line("#ERR,IMU\n");
        }

        next += IMU_PERIOD_MS;
        {
            rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
            if (wait > 0)
                rt_thread_delay((rt_tick_t)wait);
            else if (wait < -20)
                next = rt_tick_get();
        }
    }
}

/* raw ALS value + range bits straight from AP3216C, for stable analysis */
static rt_err_t als_raw_read(rt_uint8_t *lo, rt_uint8_t *hi, rt_uint8_t *range)
{
    rt_uint8_t reg;
    rt_uint8_t data[2];
    rt_uint8_t cfg;
    struct rt_i2c_msg msgs[2];

    if (g_i2c2 == RT_NULL)
        return -RT_ERROR;

    reg = 0x0C;
    msgs[0].addr  = 0x1E;
    msgs[0].flags = RT_I2C_WR;
    msgs[0].buf   = &reg;
    msgs[0].len   = 1;
    msgs[1].addr  = 0x1E;
    msgs[1].flags = RT_I2C_RD;
    msgs[1].buf   = data;
    msgs[1].len   = 2;
    if (rt_i2c_transfer(g_i2c2, msgs, 2) != 2)
        return -RT_EIO;
    *lo = data[0];
    *hi = data[1];

    reg = 0x10;
    msgs[0].addr  = 0x1E;
    msgs[0].flags = RT_I2C_WR;
    msgs[0].buf   = &reg;
    msgs[0].len   = 1;
    msgs[1].addr  = 0x1E;
    msgs[1].flags = RT_I2C_RD;
    msgs[1].buf   = &cfg;
    msgs[1].len   = 1;
    if (rt_i2c_transfer(g_i2c2, msgs, 2) != 2)
        return -RT_EIO;
    *range = (rt_uint8_t)((cfg >> 4) & 0x03);
    return RT_EOK;
}

static void als_entry(void *arg)
{
    ap3216c_device_t dev = (ap3216c_device_t)arg;
    char buf[96];
    rt_tick_t next = rt_tick_get();

    while (1)
    {
        rt_tick_t t = rt_tick_get();
        float lux = ap3216c_read_ambient_light(dev);
        rt_uint16_t ps = ap3216c_read_ps_data(dev);
        int lux100 = (int)(lux * 100.0f + 0.5f);

        rt_snprintf(buf, sizeof(buf), "L,%u,%d,%u\n", (unsigned)(t - g_t0), lux100, (unsigned)ps);
        tx_line(buf);
        {
            rt_uint8_t lo = 0, hi = 0, rng = 0;
            if (als_raw_read(&lo, &hi, &rng) == RT_EOK)
            {
                rt_snprintf(buf, sizeof(buf), "R,%u,%u,%u\n", (unsigned)(t - g_t0),
                            (unsigned)(lo | ((unsigned)hi << 8)), (unsigned)rng);
                tx_line(buf);
            }
        }

        next += ALS_PERIOD_MS;
        {
            rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
            if (wait > 0)
                rt_thread_delay((rt_tick_t)wait);
            else if (wait < -100)
                next = rt_tick_get();
        }
    }
}

static void th_entry(void *arg)
{
    char buf[96];
    rt_tick_t next = rt_tick_get();
    int errors = 0;

    while (1)
    {
        rt_tick_t t = rt_tick_get();
        float temp, humi;

        if (aht20_read(&temp, &humi) == RT_EOK)
        {
            rt_snprintf(buf, sizeof(buf), "T,%u,%d,%d\n", (unsigned)(t - g_t0),
                        (int)(temp * 100.0f), (int)(humi * 100.0f));
            tx_line(buf);
            errors = 0;
        }
        else if (++errors <= 3)
        {
            tx_line("#ERR,AHT20\n");
        }

        next += TH_PERIOD_MS;
        {
            rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
            if (wait > 0)
                rt_thread_delay((rt_tick_t)wait);
            else if (wait < -200)
                next = rt_tick_get();
        }
    }
}

/* action output: A,<ms>,<red>,<blue> (1 = LED on). Deterministic xorshift32 schedule. */
static void act_entry(void *arg)
{
    char buf[64];
    rt_uint32_t s = ACT_SEED;
    rt_tick_t next = rt_tick_get();
    (void)arg;

    while (1)
    {
        rt_uint8_t r, b;
        rt_tick_t t;

        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        r = (rt_uint8_t)(s & 1u);
        b = (rt_uint8_t)((s >> 1) & 1u);

        rt_pin_write(PIN_LED_R, r ? LED_ON : LED_OFF);
        rt_pin_write(PIN_LED_B, b ? LED_ON : LED_OFF);

        t = rt_tick_get();
        rt_snprintf(buf, sizeof(buf), "A,%u,%u,%u\n",
                    (unsigned)(t - g_t0), (unsigned)r, (unsigned)b);
        tx_line(buf);

        next += ACT_PERIOD_MS;
        {
            rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
            if (wait > 0)
                rt_thread_delay((rt_tick_t)wait);
            else if (wait < -100)
                next = rt_tick_get();
        }
    }
}

/* auto protocol: KEY0 press starts 12 x 8s slots.
 * Emits "K,<ms>,<seq>" (seq 0..12) + 60ms beep on every slot boundary so the
 * action order is fixed by slot index and needs no manual marking. */
static void key_entry(void *arg)
{
    char buf[64];
    (void)arg;

    while (1)
    {
        if (rt_pin_read(PIN_KEY0) == PIN_LOW)
        {
            rt_thread_mdelay(20);
            if (rt_pin_read(PIN_KEY0) == PIN_LOW)
            {
                int k;
                rt_tick_t next = rt_tick_get();

                for (k = 0; k <= PROTO_SLOTS; k++)
                {
                    rt_tick_t t = rt_tick_get();

                    rt_pin_write(PIN_BEEP, PIN_HIGH);
                    rt_snprintf(buf, sizeof(buf), "K,%u,%u\n",
                                (unsigned)(t - g_t0), (unsigned)k);
                    tx_line(buf);
                    rt_thread_mdelay(60);
                    rt_pin_write(PIN_BEEP, PIN_LOW);

                    next += PROTO_SLOT_MS;
                    {
                        rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
                        if (wait > 0)
                            rt_thread_delay((rt_tick_t)wait);
                        else
                            next = rt_tick_get();
                    }
                }
                while (rt_pin_read(PIN_KEY0) == PIN_LOW)
                    rt_thread_mdelay(10);
            }
        }
        rt_thread_mdelay(10);
    }
}

/* self-driven light stimulus on the WS2812 matrix/strip:
 * S,<ms>,<state>; 9 states cycling every 3s (see g_strip_states). */
static void strip_entry(void *arg)
{
    neo_pixel_ops_t *ops = RT_NULL;
    char buf[80];
    int si = 0;
    int exc = 0;
    int left = ST_NUM;
    rt_uint32_t rng = 0x5EED1234u;
    rt_tick_t next = rt_tick_get();
    (void)arg;

    neo_pixel_init(&ops, STRIP_NUMS);
    rt_thread_mdelay(10);
    if (ops == RT_NULL)
    {
        tx_line("#WARN strip init failed\n");
        return;
    }
    while (1)
    {
        rt_uint16_t n;
        rt_tick_t t;

        if (left <= 0)
        {
            exc = !exc;
            left = exc ? EXC_STEPS : ST_NUM;
            if (!exc)
                si = 0;
        }

        if (exc)
        {
            int lvl;
            rt_uint8_t v;

            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            lvl = (int)(rng % EXC_LEVELS);
            v = g_exc_level[lvl];
            for (n = 0; n < STRIP_NUMS; n++)
            {
                if (n < 19)
                    ops->setPixelColorRGB(n, v, v, v);
                else
                    ops->setPixelColorRGB(n, 0, 0, 0);
            }
            ops->show();
            t = rt_tick_get();
            rt_snprintf(buf, sizeof(buf), "P,%u,%u\n",
                        (unsigned)(t - g_t0), (unsigned)lvl);
            tx_line(buf);
            left--;
            next += EXC_STEP_MS;
        }
        else
        {
            const strip_state_t *st = &g_strip_states[si];

            for (n = 0; n < STRIP_NUMS; n++)
            {
                rt_bool_t onb = (n < 19) ? RT_TRUE : RT_FALSE;
                if ((onb && st->onb) || (!onb && st->ext))
                    ops->setPixelColorRGB(n, st->r, st->g, st->b);
                else
                    ops->setPixelColorRGB(n, 0, 0, 0);
            }
            ops->show();
            t = rt_tick_get();
            rt_snprintf(buf, sizeof(buf), "S,%u,%u\n",
                        (unsigned)(t - g_t0), (unsigned)si);
            tx_line(buf);
            si = (si + 1) % ST_NUM;
            left--;
            next += STRIP_PERIOD_MS;
        }
        {
            rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
            if (wait > 0)
                rt_thread_delay((rt_tick_t)wait);
            else if (wait < -100)
                next = rt_tick_get();
        }
    }
}

int main(void)
{
    ap3216c_device_t ap = RT_NULL;
    icm20608_device_t icm = RT_NULL;
    rt_thread_t th;

    g_tx = rt_mutex_create("tx", RT_IPC_FLAG_PRIO);
    g_t0 = rt_tick_get();

    rt_pin_mode(PIN_LED_R, PIN_MODE_OUTPUT);
    rt_pin_mode(PIN_LED_B, PIN_MODE_OUTPUT);
    rt_pin_write(PIN_LED_R, LED_OFF);
    rt_pin_write(PIN_LED_B, LED_OFF);
    rt_pin_mode(PIN_KEY0, PIN_MODE_INPUT_PULLUP);
    rt_pin_mode(PIN_BEEP, PIN_MODE_OUTPUT);
    rt_pin_write(PIN_BEEP, PIN_LOW);

    g_i2c3 = rt_i2c_bus_device_find("i2c3");
    g_i2c2 = rt_i2c_bus_device_find("i2c2");
    if (g_i2c3 != RT_NULL)
    {
        aht20_cmd(0xBE, 0x08, 0x00);   /* AHT20 init */
        rt_thread_mdelay(20);
    }

    rt_thread_mdelay(50);
    ap  = ap3216c_init("i2c2");
    if (ap != RT_NULL)
        ap3216c_set_param(ap, AP3216C_ALS_RANGE, AP3216C_ALS_RANGE_20661);
    icm = icm20608_init("i2c2");

    tx_line("#SPARK_SENSOR_STREAM v1\n");
    tx_line("#HDR IMU:I,ms,ax,ay,az,gx,gy,gz accel=16384LSB/g gyro=131LSB/dps\n");
    tx_line("#HDR ALS/PS:L,ms,lux*100,ps AHT20:T,ms,tempC*100,humi*100\n");
    tx_line("#HDR ACT:A,ms,red,blue (1=on, 300ms hold, xorshift32 seed=0x1234567)\n");
    tx_line("#HDR SEQ:K,ms,seq (KEY0 starts 13 beeps @8s, seq 0..12, PB0 beep)\n");
    tx_line("#HDR STRIP:S,ms,state (WS2812 19 onboard + 30 ext, 3s hold, 0 off 1 onbW16 2 onbW64 3 onbW128 4 extW32 5 extW96 6 bothW48 7 onbR 8 onbG 9 onbB)\n");
    tx_line("#HDR EXC:P,ms,level (WS2812 onboard white 0/32/64/96/128, 250ms PRBS, xorshift32 seed=0x5EED1234, 320 steps=80s, then 30s state cycle)\n");
    tx_line("#HDR ALS_RAW:R,ms,raw,range (AP3216C raw ALS + range bits, 10Hz; range forced 20661)\n");
    if (g_i2c3 == RT_NULL) tx_line("#WARN i2c3 not found\n");
    if (ap == RT_NULL)     tx_line("#WARN ap3216c init failed\n");
    if (icm == RT_NULL)    tx_line("#WARN icm20608 init failed\n");

    if (icm != RT_NULL)
    {
        th = rt_thread_create("imu", imu_entry, icm, 1536, 15, 5);
        if (th != RT_NULL) rt_thread_startup(th);
    }
    if (ap != RT_NULL)
    {
        th = rt_thread_create("als", als_entry, ap, 1536, 16, 5);
        if (th != RT_NULL) rt_thread_startup(th);
    }
    if (g_i2c3 != RT_NULL)
    {
        th = rt_thread_create("aht", th_entry, RT_NULL, 1536, 17, 5);
        if (th != RT_NULL) rt_thread_startup(th);
    }
    th = rt_thread_create("act", act_entry, RT_NULL, 1024, 14, 5);
    if (th != RT_NULL) rt_thread_startup(th);
    th = rt_thread_create("key", key_entry, RT_NULL, 1024, 13, 5);
    if (th != RT_NULL) rt_thread_startup(th);
    th = rt_thread_create("strip", strip_entry, RT_NULL, 1024, 18, 5);
    if (th != RT_NULL) rt_thread_startup(th);

    tx_line("#READY\n");
    return 0;
}
