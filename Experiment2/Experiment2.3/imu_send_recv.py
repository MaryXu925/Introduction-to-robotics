import asyncio
from bleak import BleakClient, BleakScanner
from bleak.backends.characteristic import BleakGATTCharacteristic
from array import array
import numpy as np
import multiprocessing
import time
import math
#设备的Characteristic UUID
par_notification_characteristic=0x0007
#设备的Characteristic UUID（具备写属性Write）
par_write_characteristic=0x0005

#par_device_addr="a6:d7:39:d9:61:de" #设备的MAC地址 此处需要填入设备的mac地址

#监听回调函数，此处为打印消息
def notification_handler(characteristic: BleakGATTCharacteristic, data: bytearray):
    parse_imu(data)


def parse_imu(buf):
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
  #          print("\tCX: %.3f"%tmpX); # x磁场CX
            tmpY = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleMag; L += 2
   #         print("\tCY: %.3f"%tmpY); # y磁场CY
            tmpZ = np.short((np.short(buf[L+1])<<8) | buf[L]) * scaleMag; L += 2
   #         print("\tCZ: %.3f"%tmpZ); # z磁场CZ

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


        # 将矫正后的姿态角加入队列
        imu_data_queue.put([
            imu_dat[6], imu_dat[7], imu_dat[8],  # 陀螺仪 XYZ（索引 0-2）
            imu_dat[0], imu_dat[1], imu_dat[2],  # 加速度 XYZ（索引 3-5）
            time.time(),  # 时间戳（索引 6）
            imu_dat[19], imu_dat[20], imu_dat[21],  # roll、pitch、yaw（索引 7-9）
        ])

         

async def main_async(queue, device_addr, stop_event=None):
    global imu_data_queue
    imu_data_queue = queue
    print(f"Starting scan for device: {device_addr}...")

    device = None
    retry_count = 0
    max_retries = 7  # 最大重试次数

    while device is None and retry_count < max_retries:
        device = await BleakScanner.find_device_by_address(
            device_addr, cb=dict(use_bdaddr=False)
        )
        if device is None:
            retry_count += 1
            print(f"Could not find device with address '{device_addr}', retrying ({retry_count}/{max_retries})...")
            await asyncio.sleep(2)  # 等待 2 秒后重试

    if device is None:
        print(f"Failed to find device with address '{device_addr}' after {max_retries} retries.")
        return

    disconnected_event = asyncio.Event()

    def disconnected_callback(client, device_addr):
        print(f"Disconnected from device: {device_addr}")
        if client is not None:
            try:
                # 写入 0x26
                disconnect_cmd = bytes([0x26])
                asyncio.run(client.write_gatt_char(par_write_characteristic, disconnect_cmd))
                print("Sent 0x26 before disconnecting.")
            except Exception as e:
                print(f"Failed to send 0x26: {e}")
        disconnected_event.set()

    print(f"Connecting to device: {device_addr}...")
    async with BleakClient(device, disconnected_callback=disconnected_callback, timeout=60) as client:
        print(f"Connected to device: {device_addr}")
        await client.start_notify(par_notification_characteristic, notification_handler)
        
        wakestr = bytes([0x29])
        await client.write_gatt_char(par_write_characteristic, wakestr)
        await asyncio.sleep(0.2)
        print("------------------------------------------------")
        fast = bytes([0x46])
        await client.write_gatt_char(par_write_characteristic, fast)
        await asyncio.sleep(0.2)

        isCompassOn = 0
        barometerFilter = 2
        Cmd_ReportTag = 0x0FFF
        params = bytearray([0x00 for i in range(0,11)])
        params[0] = 0x12
        params[1] = 5
        params[2] = 255
        params[3] = 0
        params[4] = ((barometerFilter&3)<<1) | (isCompassOn&1)
        params[5] = 60
        params[6] = 1
        params[7] = 3
        params[8] = 5
        params[9] = Cmd_ReportTag&0xff
        params[10] = (Cmd_ReportTag>>8)&0xff
        await client.write_gatt_char(par_write_characteristic, params)
        await asyncio.sleep(0.2)

        notes = bytes([0x19])
        await client.write_gatt_char(par_write_characteristic, notes)
        
        # Modified loop to check for stop_event
        try:
            while not disconnected_event.is_set():
                if stop_event and stop_event.is_set():
                    print(f"Received stop signal for device {device_addr}, disconnecting...")
                    # Send disconnect command
                    disconnect_cmd = bytes([0x26])
                    await client.write_gatt_char(par_write_characteristic, disconnect_cmd)
                    print(f"Sent disconnect command to {device_addr}")
                    break
                await asyncio.sleep(0.1)  # Shorter sleep to be more responsive
        except Exception as e:
            print(f"Error in device {device_addr} loop: {e}")

def main(queue, device_addr, stop_event=None):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(main_async(queue, device_addr, stop_event))
    except KeyboardInterrupt:
        print("KeyboardInterrupt received, cancelling tasks...")
        tasks = asyncio.all_tasks(loop)
        for task in tasks:
            task.cancel()
        loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()
        
if __name__ == "__main__":
    queue = multiprocessing.Queue()
    main(queue, "device_address")