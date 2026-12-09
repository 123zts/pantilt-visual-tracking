"""接线自检：不接摄像头，只验证「PC -> 串口 -> PCA9685 -> 舵机」这条链。

用法：
    python src/hw_selftest.py --port COM5
    python src/hw_selftest.py --port COM5 --sweep 25    # 摆动 ±25°

它会依次做四步，每一步都会打印提示，你只需要观察舵机：
    1) 水平舵机小幅左右摆（确认信号线接在 0 号口）
    2) 俯仰舵机小幅上下摆（确认信号线接在 1 号口）
    3) 两个舵机同时回中位
    4) 若某一步舵机不动 -> 打印该步最可能的三个原因
"""
import argparse
import time

PAN_CH, TILT_CH = 0, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--sweep", type=float, default=20.0, help="摆动幅度（度）")
    ap.add_argument("--steps", type=int, default=6)
    a = ap.parse_args()

    try:
        import serial
    except ImportError:
        raise SystemExit("缺 pyserial：pip install pyserial")

    print("打开串口 %s ..." % a.port)
    try:
        ser = serial.Serial(a.port, a.baud, timeout=0.5)
    except Exception as e:
        raise SystemExit("串口打不开：%s\n提示：设备管理器看 CH340/CP210x 的端口号；驱动没装就先装驱动。" % e)

    t0 = time.time()
    ready = False
    while time.time() - t0 < 6:
        line = ser.readline().decode(errors="ignore").strip()
        if line:
            print("  板子:", line)
        if line == "READY":
            ready = True
            break
    if not ready:
        print("!! 没收到 READY。检查：固件是否已烧录？波特率是否 115200？串口是否被其它软件占用？")

    def send(pan, tilt):
        ser.write(("P%.2f T%.2f\n" % (pan, tilt)).encode())
        time.sleep(0.25)
        ser.readline()

    print("\n[1/3] 水平舵机左右摆 —— 看 0 号口的舵机")
    for k in range(a.steps):
        send(a.sweep if k % 2 == 0 else -a.sweep, 0)
    send(0, 0)

    print("[2/3] 俯仰舵机上下摆 —— 看 1 号口的舵机")
    for k in range(a.steps):
        send(0, a.sweep if k % 2 == 0 else -a.sweep)
    send(0, 0)

    print("[3/3] 两个舵机同时回中位")
    send(0, 0)
    print("\n完成。如果某一个舵机没动，按这个顺序查：")
    print("  ① 舵机插头是否插在 PCA9685 的对应通道（0=水平, 1=俯仰）")
    print("  ② 舵机线序：棕/黑=GND、红=V+、橙/白=信号（不同品牌颜色不同，插反不烧但不动）")
    print("  ③ PCA9685 的 V+ 是否接了独立 5V 电源（只接逻辑 5V 时舵机不会动）")
    print("  ④ 电源是否共地（主控 GND 与电源 GND 必须连在一起）")
    ser.close()


if __name__ == "__main__":
    main()
