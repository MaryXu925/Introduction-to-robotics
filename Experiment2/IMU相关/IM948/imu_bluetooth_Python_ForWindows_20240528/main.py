import asyncio
from imu_parse import run_imu

async def main():
    # 输入设备信息（MAC地址和IMU名字的数组）
    devices_info = [
        ("50:00:1A:47:19:70", "Device A"),
        # ("50:00:1A:47:19:71", "Device B"),
        # 添加更多设备
    ]

    await run_imu(devices_info)

if __name__ == "__main__":
    asyncio.run(main())