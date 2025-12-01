import multiprocessing
import signal
import sys
from imu_send_recv import main as imu_main
#from imu_pyr import main as plot_main
from simulate import pybullet_simulation

def signal_handler(sig, frame):
    print('You pressed Ctrl+C!')
    sys.exit(0)



if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)  # 捕捉 Ctrl+C 信号

    # 创建跨进程队列
    queue_imu1 = multiprocessing.Queue()
    queue_imu2 = multiprocessing.Queue()
    queue_imu3 = multiprocessing.Queue()
    queue_imu4 = multiprocessing.Queue()
    queue_imu5 = multiprocessing.Queue()
    queue_imu6 = multiprocessing.Queue()  # 新增队列
      # 新增队列
    shared_queue = multiprocessing.Queue()  # 用于传递关节角度数据

    # 启动 IMU 蓝牙子进程
    imu_process_1 = multiprocessing.Process(target=imu_main, args=(queue_imu1, "1E:45:F3:B0:F2:D2"))
    imu_process_2 = multiprocessing.Process(target=imu_main, args=(queue_imu2, "A6:D7:39:D9:61:DE"))
    imu_process_5 = multiprocessing.Process(target=imu_main, args=(queue_imu5, "FA:BE:AD:A7:DA:DE"))
    imu_process_3 = multiprocessing.Process(target=imu_main, args=(queue_imu3, "4A:DE:9E:81:76:EA"))
    imu_process_4 = multiprocessing.Process(target=imu_main, args=(queue_imu4, "E3:81:C8:FE:C3:D7"))  # 新增进程
    imu_process_6 = multiprocessing.Process(target=imu_main, args=(queue_imu6, "78:4D:EE:A4:E7:0F"))  # 新增进程

    imu_process_1.start()
    imu_process_2.start()
    imu_process_3.start()
    imu_process_4.start()
    imu_process_5.start()  # 启动新进程
    imu_process_6.start()  # 启动新进程

    connected_devices = 0
    while connected_devices < 6:  # 更新连接设备数量
        connected_devices = 0
        if not queue_imu1.empty():
            connected_devices += 1
        if not queue_imu2.empty():
            connected_devices += 1
        if not queue_imu3.empty():
            connected_devices += 1
        if not queue_imu4.empty():
            connected_devices += 1
        if not queue_imu5.empty():  # 检查新队列
            connected_devices += 1
        if not queue_imu6.empty():
            connected_devices += 1

    # 启动 PyBullet 仿真线程
    pybullet_thread = multiprocessing.Process(
        target=pybullet_simulation, 
        args=(queue_imu1, queue_imu2, queue_imu3, queue_imu4, queue_imu5, queue_imu6)  # 传递新队列
    )
    pybullet_thread.start()

    # 启动绘图功能
    try:
        print("Starting PyBullet simulation...")
        pybullet_thread.join()
        
    except KeyboardInterrupt:
        print("Exiting...")
    finally:
        imu_process_1.terminate()
        imu_process_2.terminate()
        imu_process_3.terminate()
        imu_process_4.terminate()
        imu_process_5.terminate()  # 终止新进程
        imu_process_6.terminate()
        pybullet_thread.terminate()
        imu_process_1.join()
        imu_process_2.join()
        imu_process_3.join()
        imu_process_4.join()
        imu_process_5.join()  # 等待新进程结束
        imu_process_6.join()
        pybullet_thread.join()