import asyncio
import math
from bleak import BleakClient, BleakScanner
from bleak.backends.characteristic import BleakGATTCharacteristic
from array import array
import numpy as np
import multiprocessing
import time
import signal
#设备的Characteristic UUID
par_notification_characteristic=0x0007
#设备的Characteristic UUID（具备写属性Write）
par_write_characteristic=0x0005
filter = None  # 用于存储互补滤波器实例
last_time = [None]  # 用列表包裹以便在update内部修改
#par_device_addr="a8:52:8b:4f:a4:9a" #设备的MAC地址 此处需要填入设备的mac地址
par_device_addr="78:4D:EE:A4:E7:0F"

async def _ble_disconnect(client):
    """向设备写入0x26以请求断开，并稍作等待"""
    try:
        if client and client.is_connected:
            await client.write_gatt_char(par_write_characteristic, bytes([0x26]))
            await asyncio.sleep(0.15)
            print("[BLE] sent 0x26 to request disconnect")
    except Exception as e:
        print(f"[BLE] disconnect command failed: {e}")

#监听回调函数，此处为打印消息
def notification_handler(characteristic: BleakGATTCharacteristic, data: bytearray):
    parse_imu(data)


def parse_imu(buf):
    global last_time
    now = time.time()
    if last_time[0] is None:
        last_time[0] = now
    dt = now - last_time[0]
    last_time[0] = now

    scaleAccel       = 0.00478515625      # 加速度 [-16g~+16g]    9.8*16/32768
    scaleQuat        = 0.000030517578125  # 四元数 [-1~+1]         1/32768
    scaleAngle       = 0.0054931640625    # 角度   [-180~+180]     180/32768
    scaleAngleSpeed  = 0.06103515625      # 角速度 [-2000~+2000]    2000/32768
    scaleMag         = 0.15106201171875   # 磁场 [-4950~+4950]   4950/32768
    scaleTemperature = 0.01               # 温度
    scaleAirPressure = 0.0002384185791    # 气压 [-2000~+2000]    2000/8388608
    scaleHeight      = 0.0010728836       # 高度 [-9000~+9000]    9000/8388608

    imu_dat = array('f',[0.0 for i in range(0,35)])  # 增加一个元素用于存储时间戳

    if buf[0] == 0x11:
        ctl = (buf[2] << 8) | buf[1]
        L =7 # 从第7字节开始根据 订阅标识tag来解析剩下的数据
        if ((ctl & 0x0001) != 0):
            tmpX = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAccel; L += 2 
            tmpY = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAccel; L += 2 
            tmpZ = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAccel; L += 2

            imu_dat[0] = float(tmpX)
            imu_dat[1] = float(tmpY)
            imu_dat[2] = float(tmpZ)
        
        if ((ctl & 0x0002) != 0):
            tmpX = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAccel; L += 2
            tmpY = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAccel; L += 2
            tmpZ = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAccel; L += 2

            imu_dat[3] = float(tmpX)
            imu_dat[4] = float(tmpY)
            imu_dat[5] = float(tmpZ)

        if ((ctl & 0x0004) != 0):
            tmpX = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAngleSpeed; L += 2 
            tmpY = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAngleSpeed; L += 2 
            tmpZ = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAngleSpeed; L += 2

            imu_dat[6] = float(tmpX)
            imu_dat[7] = float(tmpY)
            imu_dat[8] = float(tmpZ)

        if ((ctl & 0x0008) != 0):
            tmpX = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleMag; L += 2
            tmpY = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleMag; L += 2
            tmpZ = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleMag; L += 2

            imu_dat[9] = float(tmpX)
            imu_dat[10] = float(tmpY)
            imu_dat[11] = float(tmpZ)
        
        if ((ctl & 0x0010) != 0):
            tmpX = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleTemperature; L += 2

            tmpU32 = np.uint32(((np.uint32(buf[L+2]) << 16) | (np.uint32(buf[L+1]) << 8) | np.uint32(buf[L])))
            if ((tmpU32 & 0x800000) == 0x800000): 
                tmpU32 = (tmpU32 | 0xff000000)      
            tmpY = np.int32(tmpU32) * scaleAirPressure; L += 3

            tmpU32 = np.uint32((np.uint32(buf[L+2]) << 16) | (np.uint32(buf[L+1]) << 8) | np.uint32(buf[L]))
            if ((tmpU32 & 0x800000) == 0x800000): 
                tmpU32 = (tmpU32 | 0xff000000)
            tmpZ = np.int32(tmpU32) * scaleHeight; L += 3 

            imu_dat[12] = float(tmpX)
            imu_dat[13] = float(tmpY)
            imu_dat[14] = float(tmpZ)

        if ((ctl & 0x0020) != 0):
            tmpAbs = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleQuat; L += 2
            tmpX =   np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleQuat; L += 2
            tmpY =   np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleQuat; L += 2
            tmpZ =   np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleQuat; L += 2

            imu_dat[15] = float(tmpAbs)
            imu_dat[16] = float(tmpX)
            imu_dat[17] = float(tmpY)
            imu_dat[18] = float(tmpZ)

        if ((ctl & 0x0040) != 0):
            tmpX = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAngle; L += 2
            tmpY = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAngle; L += 2
            tmpZ = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAngle; L += 2

            imu_dat[19] = float(tmpX)
            imu_dat[20] = float(tmpY)
            imu_dat[21] = float(tmpZ)

        if ((ctl & 0x0080) != 0):
            tmpX = np.short((np.short(buf[L+1])<<8) | buf[L]) / 1000.0; L += 2
            tmpY = np.short((np.short(buf[L+1])<<8) | buf[L]) / 1000.0; L += 2
            tmpZ = np.short((np.short(buf[L+1])<<8) | buf[L]) / 1000.0; L += 2

            imu_dat[22] = float(tmpX)
            imu_dat[23] = float(tmpY)
            imu_dat[24] = float(tmpZ)

        if ((ctl & 0x0100) != 0):
            tmpU32 = ((buf[L+3]<<24) | (buf[L+2]<<16) | (buf[L+1]<<8) | (buf[L]<<0)); L += 4
            tmpU8 = buf[L]; L += 1
            if (tmpU8 & 0x01):
                imu_dat[25] = 100
            else:
                imu_dat[25] = 0
            if (tmpU8 & 0x02):
                imu_dat[26] = 100
            else:
                imu_dat[26] = 0
            if (tmpU8 & 0x04):
                imu_dat[27] = 100
            else:
                imu_dat[27] = 0
            if (tmpU8 & 0x08):
                imu_dat[28] = 100
            else:
                imu_dat[28] = 0

        if ((ctl & 0x0200) != 0):
            tmpX = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAccel; L += 2
            tmpY = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAccel; L += 2
            tmpZ = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleAccel; L += 2
        
            imu_dat[29] = float(tmpX)
            imu_dat[30] = float(tmpY)
            imu_dat[31] = float(tmpZ)
            
        if ((ctl & 0x0400) != 0):
            tmpU16 = ((buf[L+1]<<8) | (buf[L]<<0)); L += 2
            imu_dat[32] = float(tmpU16)

        if ((ctl & 0x0800) != 0):
            tmpU8 = buf[L]; L += 1
            imu_dat[33] = float(tmpU8)

        imu_dat[34] = time.time()  # 添加时间戳

        # 取出加速度、陀螺仪、磁力计
        accel = [imu_dat[0], imu_dat[1], imu_dat[2]]
        gyro = [math.radians(imu_dat[6]), math.radians(imu_dat[7]), math.radians(imu_dat[8])]  # 角速度转弧度/秒
        mag = [imu_dat[9], imu_dat[10], imu_dat[11]]

        #roll, pitch, yaw = filter.update(accel, gyro, mag, dt)

        
        ax, ay, az = imu_dat[3], imu_dat[4], imu_dat[5]
        pitch = math.atan2(-ax, math.sqrt(ay**2 + az**2))
        roll = math.atan2(ay, az)
        mx, my, mz = imu_dat[9], imu_dat[10], imu_dat[11]
        mag_x = mx * math.cos(pitch) + my * math.sin(roll) * math.sin(pitch) + mz * math.cos(roll) * math.sin(pitch)
        mag_y = my * math.cos(roll) - mz * math.sin(roll)

         # 计算yaw
        yaw = math.atan2(-mag_y, mag_x)

        imu_data_queue.put([
                    imu_dat[3], imu_dat[4], imu_dat[5],  # 加速度 XYZ
                    imu_dat[6], imu_dat[7], imu_dat[8],  # 陀螺仪XYZ
                    imu_dat[9], imu_dat[10], imu_dat[11],  # 磁力计 XYZ
                    imu_dat[19], imu_dat[20], imu_dat[21],    # 欧拉角（角度制）
    #                imu_dat[15], imu_dat[16], imu_dat[17], imu_dat[18],  # 四元数
    #                imu_dat[34],  # 时间戳
                ])


    #    print(f"send data: gx {math.radians(imu_dat[6]):.2f},{roll:.2f}; gy{math.radians(imu_dat[7]):.2f},{pitch:.2f};gz {math.radians(imu_dat[8]):.2f},{yaw:.2f} ", flush=True)
    else:
        print("[error] data head not define", flush=True)
    print(f"Pitch(deg): {math.degrees(pitch):.1f}, Roll(deg): {math.degrees(roll):.1f}, Yaw(deg): {math.degrees(yaw):.1f}")


async def main_async(queue):
    global imu_data_queue
    imu_data_queue = queue
    print("starting scan...")

    device = await BleakScanner.find_device_by_address(
        par_device_addr, cb=dict(use_bdaddr=False)
    )
    if device is None:
        print(f"could not find device with address '{par_device_addr}'")
        return

    disconnected_event = asyncio.Event()

    def disconnected_callback(client):
        print("[BLE] Disconnected callback called!")
        disconnected_event.set()

    client = BleakClient(device, disconnected_callback=disconnected_callback)
    try:
        print("[BLE] connecting to device...")
        await client.connect()
        print("[BLE] Connected")

        # 开启通知 & 初始化命令（与你原来一致）
        await client.start_notify(par_notification_characteristic, notification_handler)

        wakestr = bytes([0x29]); await client.write_gatt_char(par_write_characteristic, wakestr); await asyncio.sleep(0.2)
        fast    = bytes([0x46]); await client.write_gatt_char(par_write_characteristic, fast);    await asyncio.sleep(0.2)

        isCompassOn = 0
        barometerFilter = 2
        Cmd_ReportTag = 0x0FFF
        params = bytearray([0x00 for _ in range(11)])
        params[0] = 0x12
        params[1] = 5
        params[2] = 255
        params[3] = 0
        params[4] = ((barometerFilter & 3) << 1) | (isCompassOn & 1)
        params[5] = 60
        params[6] = 1
        params[7] = 3
        params[8] = 5
        params[9] = Cmd_ReportTag & 0xff
        params[10] = (Cmd_ReportTag >> 8) & 0xff
        await client.write_gatt_char(par_write_characteristic, params); await asyncio.sleep(0.2)

        notes = bytes([0x19]); await client.write_gatt_char(par_write_characteristic, notes)

        # 主循环
        try:
            while not disconnected_event.is_set():
                await asyncio.sleep(1.0)
        except (asyncio.CancelledError, KeyboardInterrupt):
            print("[BLE] Cancellation/KeyboardInterrupt -> send 0x26 then disconnect")
            await _ble_disconnect(client)  # 关键：写入 0x26
            raise
        except Exception as e:
            print(f"[BLE] runtime error: {e}")
            raise
        finally:
            # 再次尝试确保写入 0x26（幂等，写失败也忽略）
            try:
                await _ble_disconnect(client)
            except Exception as e:
                print(f"[BLE] final disconnect attempt failed: {e}")

    finally:
        # 退出前真正断开 GATT
        try:
            if client.is_connected:
                await client.disconnect()
                print("[BLE] GATT disconnected")
        except Exception as e:
            print(f"[BLE] disconnect error: {e}")

            
def main(queue):
    import signal
    
    def signal_handler(sig, frame):
        print("KeyboardInterrupt received in subprocess, cancelling tasks...")
        loop = asyncio.get_event_loop()
        for task in asyncio.all_tasks(loop):
            task.cancel()
    
    signal.signal(signal.SIGINT, signal_handler)
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(main_async(queue))
    except KeyboardInterrupt:
        print("KeyboardInterrupt received, cancelling tasks...")
        tasks = asyncio.all_tasks(loop)
        for task in tasks:
            task.cancel()
        loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
    except asyncio.CancelledError:
        print("Asyncio tasks cancelled")
    except Exception as e:
        print(f"Error in main: {e}")
    finally:
        print("Shutting down bluetooth connection...")
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()
        print("Bluetooth connection closed")
        
if __name__ == "__main__":
    queue = multiprocessing.Queue()
    main(queue)