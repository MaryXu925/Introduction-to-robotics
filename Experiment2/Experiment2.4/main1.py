# main_comp.py — same as your main.py, but uses the complementary filter module.
import multiprocessing
import signal
import sys
import time
import os
from imu_send_recv1 import main as imu_main
import imu_comp as u  # <-- changed

filter = None
last_time = [None]
imu_process = None

def graceful_stop_child():
    global imu_process
    if not imu_process:
        return
    if not imu_process.is_alive():
        return

    print("[MAIN] Asking BLE process to stop gracefully (SIGINT)...")
    try:
        os.kill(imu_process.pid, signal.SIGINT)
    except Exception:
        imu_process.terminate()

    imu_process.join(timeout=3.0)
    if imu_process.is_alive():
        print("[MAIN] Graceful stop timed out, terminating...")
        imu_process.terminate()
        imu_process.join(timeout=2.0)
    if imu_process.is_alive():
        print("[MAIN] Force killing BLE process...")
        imu_process.kill()

def signal_handler(sig, frame):
    print('You pressed Ctrl+C!')
    graceful_stop_child()
    sys.exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)

    queue = multiprocessing.Queue()
    imu_process = multiprocessing.Process(target=imu_main, args=(queue,))
    imu_process.start()

    try:
        u.imu_display_3d(
            queue,
            sample_rate_hz=40.0,
            gyro_in_dps=True,
            mag_decl_deg=2.0,
            mag_incl_deg=30.0
        )
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("[MAIN] KeyboardInterrupt in UI loop")
    finally:
        graceful_stop_child()
