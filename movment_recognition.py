import struct
import time
import hid
import numpy as np
from ahrs.filters import Madgwick

# מזהי חומרה רשמיים של Nintendo Joy-Con (R)
VENDOR_ID = 0x057E
PRODUCT_ID_R = 0x2007

# מקדמי המרה רשמיים של שבב ה-IMU (LSM6DS3) ב-Joy-Con
ACC_SCALE = 0.000244       # g per LSB (±8g range)
GYRO_TO_RAD = np.radians(0.061035)  # rad/s per LSB (±2000 dps range)


class WandHardwareController:
    def __init__(self, lpf_alpha=0.25):
        self.dev = None
        self.packet_num = 0
        self.lpf_alpha = lpf_alpha

        self.acc_filtered = None
        self.gyro_filtered = None
        self.gyro_bias = np.zeros(3)

        # מצבי משחק ושליטה (נשמרים גם בזמן ניתוק רגעי)
        self.in_combat_mode = False
        self.gyro_aim_enabled = True
        self.last_sr_press = 0.0
        self.prev_buttons = {}

        # חיבור ראשוני
        self._connect_blocking()

    def _connect_blocking(self):
        """ממתין בסבלנות עד שה-Joy-Con זמין ב-Bluetooth ומאתחל אותו מחדש"""
        while True:
            try:
                if self.dev is not None:
                    try:
                        self.dev.close()
                    except Exception:
                        pass

                self.dev = hid.device()
                self.dev.open(VENDOR_ID, PRODUCT_ID_R)
                self.dev.set_nonblocking(False)
                self.packet_num = 0

                # אתחול דיווח מלא (0x30) + הפעלת IMU (0x40)
                self._send_subcmd(0x03, b'\x30')
                time.sleep(0.05)
                self._send_subcmd(0x40, b'\x01')
                time.sleep(0.05)

                # איפוס פילטרים למניעת קפיצה ברגע החיבור מחדש
                self.acc_filtered = None
                self.gyro_filtered = None
                self.prev_buttons = {}

                # שחזור מצב הנורות שהיה לפני הניתוק
                if self.in_combat_mode:
                    mask = 0xF if self.gyro_aim_enabled else 0x3
                    self.set_leds(player_mask=mask, home_on=True)
                else:
                    self.set_leds(player_mask=0x0, home_on=False)

                print("\n[HARDWARE] Joy-Con מחובר ומוכן!")
                return

            except OSError:
                print("\r[HARDWARE] השלט מנותק - ממתין לחיבור מחדש...", end="", flush=True)
                time.sleep(0.5)

    def _send_subcmd(self, subcmd, data):
        buf = bytearray(49)
        buf[0] = 0x01
        buf[1] = self.packet_num & 0x0F
        self.packet_num += 1
        buf[2:10] = b'\x00\x01\x40\x40\x00\x01\x40\x40'
        buf[10] = subcmd
        buf[11:11 + len(data)] = data
        try:
            self.dev.write(bytes(buf))
        except OSError:
            pass

    def set_leds(self, player_mask=0x0, home_on=False):
        try:
            self._send_subcmd(0x30, bytes([player_mask & 0x0F]))
            home_data = b'\x0F\x00\xF0\x00' if home_on else b'\x00\x00\x00\x00'
            self._send_subcmd(0x38, home_data)
        except OSError:
            pass

    def _parse_buttons(self, raw):
        b3 = raw[3]
        b4 = raw[4]
        return {
            "Y": bool(b3 & 0x01),
            "X": bool(b3 & 0x02),
            "B": bool(b3 & 0x04),
            "A": bool(b3 & 0x08),
            "SR": bool(b3 & 0x10),
            "SL": bool(b3 & 0x20),
            "R": bool(b3 & 0x40),
            "ZR": bool(b3 & 0x80),
            "PLUS": bool(b4 & 0x02),
            "R3": bool(b4 & 0x04),
            "HOME": bool(b4 & 0x10),
        }

    def calibrate_bias(self, duration=2.0):
        print("מכייל היסט ג'ירוסקופ (השאר את השלט ללא תזוזה)...")
        raw_gyros = []
        t_end = time.perf_counter() + duration
        while time.perf_counter() < t_end:
            try:
                raw = self.dev.read(49, timeout_ms=100)
                if raw and raw[0] == 0x30 and len(raw) >= 49:
                    for offset in (13, 25, 37):
                        _, _, _, gx, gy, gz = struct.unpack_from('<hhhhhh', bytes(raw), offset)
                        raw_gyros.append([gx, gy, gz])
            except OSError:
                self._connect_blocking()
                t_end = time.perf_counter() + duration
                raw_gyros.clear()

        self.gyro_bias = np.mean(raw_gyros, axis=0)
        self.acc_filtered = None
        self.gyro_filtered = None
        print("הכיול הושלם.")

    def step(self):
        """קורא חבילה אחת ומחזיר (samples, buttons, events). מתחבר אוטומטית במקרה של ניתוק."""
        try:
            raw = self.dev.read(49, timeout_ms=100)
        except OSError:
            print("\n[WARNING] אבד קשר עם השלט (OSError) - מנסה להתחבר מחדש...")
            self._connect_blocking()
            return [], {}, []

        if not raw or raw[0] != 0x30 or len(raw) < 49:
            return [], {}, []

        # 1. פענוח כפתורים וזיהוי שינויים
        buttons = self._parse_buttons(raw)
        events = []
        for btn, is_down in buttons.items():
            was_down = self.prev_buttons.get(btn, False)
            if is_down != was_down:
                events.append((btn, is_down))
        self.prev_buttons = buttons

        # 2. מעבר בין מצב קרב למצב סיור בלחיצה על כפתור HOME (Toggle)
        for btn, is_down in events:
            if btn == "HOME" and is_down:
                self.in_combat_mode = not self.in_combat_mode
                if self.in_combat_mode:
                    mask = 0xF if self.gyro_aim_enabled else 0x3
                    self.set_leds(player_mask=mask, home_on=True)
                    print("\n[MODE] Combat Mode ON (שרביט פעיל - לחץ HOME ליציאה)")
                else:
                    self.set_leds(player_mask=0x0, home_on=False)
                    print("\n[MODE] Exploration Mode (שליטה רגילה)")

        # 3. לחיצה כפולה על SR להחלפת מצב מצלמה
        for btn, is_down in events:
            if btn == "SR" and is_down:
                now = time.perf_counter()
                if now - self.last_sr_press <= 0.35:
                    self.gyro_aim_enabled = not self.gyro_aim_enabled
                    if self.in_combat_mode:
                        self.set_leds(player_mask=(0xF if self.gyro_aim_enabled else 0x3), home_on=True)
                    print(f"\n[AIM] מצב כוונת הוחלף ל: {'Gyro Aim' if self.gyro_aim_enabled else 'Stick Aim'}")
                self.last_sr_press = now

        # 4. חילוץ 3 דגימות IMU (גולמיות ל-ML + מסוננות ל-Madgwick)
        samples = []
        for offset in (13, 25, 37):
            ax, ay, az, gx, gy, gz = struct.unpack_from('<hhhhhh', bytes(raw), offset)
            acc = np.array([ax, ay, az], dtype=np.float64) * ACC_SCALE
            gyr = (np.array([gx, gy, gz], dtype=np.float64) - self.gyro_bias) * GYRO_TO_RAD

            if self.acc_filtered is None:
                self.acc_filtered = acc
                self.gyro_filtered = gyr
            else:
                self.acc_filtered = self.lpf_alpha * acc + (1.0 - self.lpf_alpha) * self.acc_filtered
                self.gyro_filtered = self.lpf_alpha * gyr + (1.0 - self.lpf_alpha) * self.gyro_filtered

            samples.append({
                "raw": (acc, gyr),
                "filtered": (self.acc_filtered.copy(), self.gyro_filtered.copy())
            })

        return samples, buttons, events

    def close(self):
        if self.dev is not None:
            self.set_leds(0x0, False)
            try:
                self.dev.close()
            except Exception:
                pass


def quat_to_euler_deg(q):
    w, x, y, z = q
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x**2 + y**2)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0)))
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2)))
    return roll, pitch, yaw


if __name__ == "__main__":
    wand = WandHardwareController(lpf_alpha=0.25)
    try:
        wand.calibrate_bias(2.0)
        madgwick = Madgwick(frequency=200.0, beta=0.04)
        q = np.array([1.0, 0.0, 0.0, 0.0])

        yaw_center = 0.0
        pitch_center = 0.0

        print("מוכן! לחץ HOME למצב קרב, לחץ פעמיים על SR לכוונת, או החזק ZR:")
        while True:
            samples, buttons, events = wand.step()
            for s in samples:
                acc_f, gyr_f = s["filtered"]
                q = madgwick.updateIMU(q, gyr=gyr_f, acc=acc_f)

            if not samples:
                continue

            roll, pitch, yaw = quat_to_euler_deg(q)

            # איפוס מרכז המצלמה (Recenter) בלחיצה על PLUS
            for btn, is_down in events:
                if btn == "PLUS" and is_down:
                    yaw_center, pitch_center = yaw, pitch
                    print("\n[CAMERA] מרכז המצלמה אופס!")

            rel_yaw = ((yaw - yaw_center + 180) % 360) - 180
            rel_pitch = pitch - pitch_center

            if buttons.get("ZR"):
                cam_status = "FROZEN (Recording Spell...)"
            elif abs(rel_yaw) <= 15.0 and abs(rel_pitch) <= 15.0:
                cam_status = "DEADZONE (0, 0)"
            else:
                cam_status = f"ROTATE (dYaw={rel_yaw:+.1f}°, dPitch={rel_pitch:+.1f}°)"

            print(f"\rCombat:{int(wand.in_combat_mode)} | {cam_status:<30} | Pitch:{pitch:5.1f}°   ", end="", flush=True)

    except KeyboardInterrupt:
        print("\nנסגר.")
    finally:
        wand.close()