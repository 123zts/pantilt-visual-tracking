"""硬件桥接：把控制器输出的角度增量，发给真机（PCA9685 经串口）；没有硬件时用 --dry-run 跑仿真。

真机用法：
    python src/hw_bridge.py --port COM5 --camera 0
仿真用法（无硬件也能验证整条链路）：
    python src/hw_bridge.py --dry-run
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class SerialBridge:
    """串口 -> Arduino/ESP32 -> PCA9685。角度单位为度（相对机械中位）。"""

    def __init__(self, port, baud=115200, pan_sign=1.0, tilt_sign=1.0):
        import serial  # pyserial
        self.ser = serial.Serial(port, baud, timeout=0.2)
        self.pan_sign = pan_sign
        self.tilt_sign = tilt_sign
        t0 = time.time()
        while time.time() - t0 < 5:
            line = self.ser.readline().decode(errors="ignore").strip()
            if line == "READY":
                break
        self.pan = 0.0
        self.tilt = 0.0

    def step(self, dq_rad):
        self.pan += np.degrees(dq_rad[0]) * self.pan_sign
        self.tilt += np.degrees(dq_rad[1]) * self.tilt_sign
        self.pan = float(np.clip(self.pan, -75, 75))
        self.tilt = float(np.clip(self.tilt, -45, 45))
        self.ser.write(("P%.3f T%.3f\n" % (self.pan, self.tilt)).encode())
        self.ser.readline()

    def state(self):
        return np.radians([self.pan * self.pan_sign, self.tilt * self.tilt_sign])

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass


class MaestroBridge:
    """Pololu Maestro（USB 舵机控制板）——一根 USB 直连电脑，不需要 ESP32/固件。
    协议：ASCII 模式，"{通道} P {四分之一微秒}\n"，us = 500~2500 对应 0~180°。
    """

    def __init__(self, port, baud=115200, pan_sign=1.0, tilt_sign=1.0, pan_ch=0, tilt_ch=1):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.2)
        self.pan_sign, self.tilt_sign = pan_sign, tilt_sign
        self.pan_ch, self.tilt_ch = pan_ch, tilt_ch
        self.pan = self.tilt = 0.0
        self._send(0.0, 0.0)

    def _send(self, pan_deg, tilt_deg):
        for ch, deg in ((self.pan_ch, pan_deg), (self.tilt_ch, tilt_deg)):
            us = 1500.0 + deg / 180.0 * 2000.0        # 中位 1500us，±90° 对应 ±1000us
            us = float(np.clip(us, 500, 2500))
            self.ser.write(("%d P %d\n" % (ch, int(us * 4))).encode())

    def step(self, dq_rad):
        self.pan += np.degrees(dq_rad[0]) * self.pan_sign
        self.tilt += np.degrees(dq_rad[1]) * self.tilt_sign
        self.pan = float(np.clip(self.pan, -75, 75))
        self.tilt = float(np.clip(self.tilt, -45, 45))
        self._send(self.pan, self.tilt)

    def state(self):
        return np.radians([self.pan * self.pan_sign, self.tilt * self.tilt_sign])

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass


class SimBridge:
    """与真机同接口的仿真后端，用于 --dry-run。"""

    def __init__(self, image_size=320):
        from pantilt_env import PanTiltEnv
        self.env = PanTiltEnv(image_size=image_size)
        self.obs = self.env.reset(seed=0)
        self.image_size = image_size

    def capture(self):
        return self.obs["image"]

    def step(self, dq_rad):
        self.obs, _ = self.env.step(dq_rad)

    def state(self):
        return self.obs["angles"]

    def close(self):
        self.env.close()


class CameraBridge:
    """真机摄像头（USB）。"""

    def __init__(self, index=0, width=640, height=480):
        import cv2
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 关自动曝光（部分型号有效）
        if not self.cap.isOpened():
            raise RuntimeError("摄像头打不开：检查 index 或被其它程序占用")

    def capture(self):
        import cv2
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("读帧失败")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backend", choices=["esp32", "maestro"], default="esp32",
                    help="esp32 = 自烧固件的串口桥；maestro = Pololu USB 控制板（零接线）")
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--model", default=str(ROOT / "models/pantilt_bc.pt"))
    ap.add_argument("--policy", choices=["ibvs", "bc"], default="ibvs")
    a = ap.parse_args()

    from pantilt_pid import detect_red
    if a.dry_run:
        sim = SimBridge()
        get_image, get_state, step, size = sim.capture, sim.state, sim.step, sim.image_size
    else:
        cam = CameraBridge(a.camera)
        ser = MaestroBridge(a.port) if a.backend == "maestro" else SerialBridge(a.port)
        get_image, get_state, step = cam.capture, ser.state, ser.step
        size = 480

    ctrl = None
    bc = None
    if a.policy == "ibvs":
        from pantilt_pid import IBVSController
        if a.dry_run:
            ctrl = IBVSController(sim.env, gain=1.0, ki=0.0, lead=1.0)
            ctrl.calibrate()
        else:
            raise SystemExit("真机首次请先跑 docs/03 的标定流程，把 J 填进 IBVSController；"
                             "或直接用 --policy bc 跑学习策略")
    else:
        import torch
        from train_pantilt_bc import ACTION_SCALE, PantiltBC
        ck = torch.load(a.model, map_location="cpu", weights_only=False)
        bc = PantiltBC(width=ck["width"]); bc.load_state_dict(ck["state_dict"]); bc.eval()

    from PIL import Image
    t0 = time.time()
    frames = 0
    while time.time() - t0 < a.seconds:
        img = get_image()
        if bc is not None:
            import torch
            small = np.array(Image.fromarray(img).resize((96, 96), Image.BILINEAR))
            x = torch.from_numpy(small.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                dq = bc(x, torch.from_numpy(get_state()).float().unsqueeze(0)).squeeze(0).numpy() * ACTION_SCALE
        step(np.clip(dq, -0.09, 0.09))
        frames += 1
        time.sleep(max(0.0, 0.02 - (time.time() - t0 - frames * 0.02)))
    print("frames=%d  fps≈%.1f" % (frames, frames / (time.time() - t0)))


if __name__ == "__main__":
    main()
