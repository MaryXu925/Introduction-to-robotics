需安装bleak库 和numpy 库
	可用以下指令安装bleak
		pip install bleak
	可用以下指令安装numpy
		pip install numpy


源码里的第14行 par_device_addr="86:f9:65:e3:bc:20" #传感器的MAC地址 此处需要替换为您传感器的mac地址
执行 imu_send_recv.py 即可

注意，示例连接imu后，直接关闭运行窗口，可能会导致windows系统不自动释放对设备的连接资源(观察imu指示灯会发现隔会儿双闪一下表示被连接了未断开)，此情况再次运行示例时将无法连接imu,可以在windows系统蓝牙管理界面关闭蓝牙开关后重新打开蓝牙开关即可断开对设备的连接。