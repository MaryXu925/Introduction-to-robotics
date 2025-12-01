import multiprocessing
import signal
import sys
from imu_send_recv import main as imu_main
from imu_3d_display import main as plot_main

def signal_handler(sig, frame):
    print('You pressed Ctrl+C!')
    sys.exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)  # 捕捉 Ctrl+C 信号，用于中断程序

    # 创建跨进程队列
    queue_imu1 = multiprocessing.Queue()

    imu1_address =  "4A:DE:9E:81:76:EA" # 填写你自己的IMU设备地址，例如imu1_address = "ef:2e:43:aa:1e:05"
    # 1 1E:45:F3:B0:F2:D2
    # 2 A6:D7:39:D9:61:DE
    # 3 4A:DE:9E:81:76:EA
    # 4 FA:BE:AD:A7:DA:DE
    # 5 E3:81:C8:FE:C3:D7
    # 6 78:4D:EE:A4:E7:0F
    # 启动第一个 IMU 蓝牙子进程
    imu_process_1 = multiprocessing.Process(
        target=imu_main,
        args=(queue_imu1, imu1_address)  # 传入队列和设备地址
    )
    imu_process_1.start()

    # 启动绘图功能
    try:
        plot_main(queue_imu1)  # 绘图IMU显示函数
        
    except KeyboardInterrupt:
        print("Exiting...")
    finally:
        imu_process_1.terminate()
        
        imu_process_1.join()
        