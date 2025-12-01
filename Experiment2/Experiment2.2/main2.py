import multiprocessing
import signal
import sys
import time

from imu_send_recv import main as imu_main
import imu_pole_model as u   # 双连杆的绘图函数在子模块中

imu_processes = []
imu_queues = []

# 停止IMU进程
def stop_all():
    for proc, q in zip(imu_processes, imu_queues):
        if proc and proc.is_alive():
            try:
                q.put('exit')
                proc.join(timeout=10.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=10.0)
                if proc.is_alive():
                    proc.kill()
            except Exception as e:
                print(f"Failed to stop IMU process: {e}")

def signal_handler(sig, frame):
    print("You pressed Ctrl+C!")
    stop_all()
    sys.exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)

    # 两个队列
    queue_imu1 = multiprocessing.Queue(maxsize=100)
    queue_imu2 = multiprocessing.Queue(maxsize=100)

    # 两个IMU进程
    imu_process_1 = multiprocessing.Process(
        target=imu_main,
        args=(queue_imu1, "1E:45:F3:B0:F2:D2")
    )
    imu_process_2 = multiprocessing.Process(
        target=imu_main,
        args=(queue_imu2, "A6:D7:39:D9:61:DE")
    )

    imu_process_1.start()
    imu_process_2.start()

    imu_processes.extend([imu_process_1, imu_process_2]) # 进程列表
    imu_queues.extend([queue_imu1, queue_imu2]) # 队列列表

    try:
        # 双连杆可视化显示
        u.imu_display_dual(queue_imu1, queue_imu2, sample_rate_hz=90.0)

        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        signal_handler(None, None)
