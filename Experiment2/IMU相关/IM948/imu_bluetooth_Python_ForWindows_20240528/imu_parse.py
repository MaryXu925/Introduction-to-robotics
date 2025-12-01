import asyncio
from bleak import BleakClient, BleakScanner
from bleak.backends.characteristic import BleakGATTCharacteristic
from array import array
import numpy as np

# 设备的Characteristic UUID
par_notification_characteristic = 0x0007
par_write_characteristic = 0x0005

# 存放设备信息
devices_info = [
    {"mac": "50:00:1A:47:19:70", "name": "IMU_1"},
    {"mac": "5b:0b:4c:4d:5e:e4", "name": "IMU_2"}
]



import numpy as np
from array import array

# 解析IMU数据
def parse_imu(buf, device_name):
    scaleAccel = 0.00478515625      # 加速度 [-16g~+16g]    9.8*16/32768
    scaleQuat = 0.000030517578125    # 四元数 [-1~+1]         1/32768
    scaleAngle = 0.0054931640625     # 角度   [-180~+180]     180/32768
    scaleAngleSpeed = 0.06103515625  # 角速度 [-2000~+2000]    2000/32768

    imu_dat = array('f', [0.0 for i in range(0, 34)])

    if buf[0] == 0x11:
        ctl = (buf[2] << 8) | buf[1]
        ms_time = (buf[6] << 24) | (buf[5] << 16) | (buf[4] << 8) | (buf[3] << 0)
        print(f"\n[{device_name}] subscribe tag: 0x{ctl:04x}, ms: {ms_time}")

        L = 7  # Start parsing from the 7th byte based on the subscription tag
        
        # Parse acceleration
        if (ctl & 0x0001) != 0:
            tmpX = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleAccel; L += 2
            tmpY = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleAccel; L += 2
            tmpZ = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleAccel; L += 2
            imu_dat[0], imu_dat[1], imu_dat[2] = float(tmpX), float(tmpY), float(tmpZ)
            print(f"[{device_name}] Acceleration: aX={imu_dat[0]:.3f} m/s², aY={imu_dat[1]:.3f} m/s², aZ={imu_dat[2]:.3f} m/s²")

        # Parse angular velocity
        if (ctl & 0x0004) != 0:
            for i in range(3):  # Assuming 3-axis data
                tmp = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleAngleSpeed
                imu_dat[6+i] = float(tmp)
                L += 2
            print(f"[{device_name}] Gyroscope: GX={imu_dat[6]:.3f} rad/s, GY={imu_dat[7]:.3f} rad/s, GZ={imu_dat[8]:.3f} rad/s")

        # Parse attitude (quaternion)
        if (ctl & 0x0020) != 0:
            w = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleQuat; L += 2
            x = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleQuat; L += 2
            y = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleQuat; L += 2
            z = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleQuat; L += 2

        # Parse angles
        if (ctl & 0x0040) != 0:
            tmpX = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleAngle; L += 2
            tmpY = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleAngle; L += 2
            tmpZ = np.short((np.short(buf[L+1]) << 8) | buf[L]) * scaleAngle; L += 2
            imu_dat[19], imu_dat[20], imu_dat[21] = float(tmpX), float(tmpY), float(tmpZ)
            print(f"[{device_name}] Angles: angleX={tmpX:.3f}°, angleY={tmpY:.3f}°, angleZ={tmpZ:.3f}°")
    else:
        print(f"[{device_name}] [error] data head not defined")


def notification_handler(characteristic, data, device_name):
    parse_imu(data, device_name)



async def connect_to_device(device_info):
    mac_address = device_info['mac']
    device_name = device_info['name']
    
    print(f"Starting scan for {device_name} ({mac_address})...")

    # 基于MAC地址查找设备
    device = await BleakScanner.find_device_by_address(mac_address, cb=dict(use_bdaddr=False))
    if device is None:
        print(f"Could not find device with address '{mac_address}'")
        return

    # 事件定义
    disconnected_event = asyncio.Event()

    # 断开连接事件回调
    def disconnected_callback(client):
        print(f"Device {mac_address} disconnected!")
        disconnected_event.set()

    print(f"Connecting to {device_name} ({mac_address})...")
    async with BleakClient(device, disconnected_callback=disconnected_callback) as client:
        print(f"Connected to {device_name} ({mac_address})")
        await client.start_notify(par_notification_characteristic, lambda c, d: notification_handler(c, d, device_name))

        # 保持连接 0x29
        wakestr = bytes([0x29])
        await client.write_gatt_char(par_write_characteristic, wakestr)
        await asyncio.sleep(0.2)

        # 尝试采用蓝牙高速通信特性 0x46
        fast = bytes([0x46])
        await client.write_gatt_char(par_write_characteristic, fast)
        await asyncio.sleep(0.2)

        # 参数设置
        isCompassOn = 0  # 使用磁场融合姿态
        barometerFilter = 2
        Cmd_ReportTag = 0x0FFF  # 功能订阅标识
        params = bytearray([0x00 for _ in range(0, 11)])
        params[0] = 0x12
        params[1] = 5  # 静止状态加速度阀值
        params[2] = 255  # 静止归零速度(单位cm/s) 0:不归零 255:立即归零
        params[3] = 0  # 动态归零速度(单位cm/s) 0:不归零
        params[4] = ((barometerFilter & 3) << 1) | (isCompassOn & 1)
        params[5] = 60  # 数据主动上报的传输帧率[取值0-250HZ], 0表示0.5HZ
        params[6] = 1  # 陀螺仪滤波系数[取值0-2],数值越大越平稳但实时性越差
        params[7] = 3  # 加速计滤波系数[取值0-4],数值越大越平稳但实时性越差
        params[8] = 5  # 磁力计滤波系数[取值0-9],数值越大越平稳但实时性越差
        params[9] = Cmd_ReportTag & 0xff
        params[10] = (Cmd_ReportTag >> 8) & 0xff
        await client.write_gatt_char(par_write_characteristic, params)
        await asyncio.sleep(0.2)

        notes = bytes([0x19])
        await client.write_gatt_char(par_write_characteristic, notes)

        # 添加一个循环，使程序在接收数据时不会退出
        while not disconnected_event.is_set():
            await asyncio.sleep(1.0)

async def run_multiple_devices(devices_info):
    tasks = []
    for device_info in devices_info:
        tasks.append(connect_to_device(device_info))

    # 并行运行所有设备的连接任务
    await asyncio.gather(*tasks)

# 运行多个设备
asyncio.run(run_multiple_devices(devices_info))
