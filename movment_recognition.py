import struct
import time
import hid
import numpy as np
from ahrs.filters import Madgwick
from requests import delete

VENDOR_ID = 0x057E
PRODUCT_ID_R = 0x2007

ACC_SCALE = 0.000244               # g per LSB (±8g range)
GYRO_TO_RAD = np.radians(0.061035) # rad/s per LSB (±2000 dps range)


class WandHardwareController:
    def __init__(self, lpf_alpha=0.25):
        self.dev = None
        self.packet_num = 0
        self.lpf_alpha = lpf_alpha

        self.acc_filtered = None
        self.gyro_filtered = None
        self.gyro_bias = np.zeros(3)  # נשמר ביחידות גולמיות (LSB)

        # פרמטרים מכוילים לייצוב רציף בזמן החזקה ביד (Nintendo-style Dynamic ZUPT)
        self.still_counter = 0
        self.STILL_SAMPLES_REQUIRED = 60   # 0.175 שניות ב-200Hz לפני תחילת עדכון
        self.BIAS_EMA_ALPHA = 0.03         # קצב התאמה חלק למניעת קפיצות
        self.GYRO_STILL_THRESH_RAD = 0.035  # מכסה רעידת יד טבעית (~6.8 מעלות/שנייה)
        self.ACC_GRAVITY_TOL = 0.12        # סטייה מותרת מ-1.0g
        self.ACC_JERK_TOL = 0.06           # סף שינוי תאוצה על הנתון המסונן
        self.prev_acc_filtered = None

        # מצבי משחק ושליטה
        self.in_combat_mode = False
        self.gyro_aim_enabled = True
        self.last_sr_press = 0.0
        self.prev_buttons = {}

        self._connect_blocking()

    def _connect_blocking(self):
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

                self._send_subcmd(0x03, b'\x30')
                time.sleep(0.05)
                self._send_subcmd(0x40, b'\x01')
                time.sleep(0.05)

                self.acc_filtered = None
                self.gyro_filtered = None
                self.prev_acc_filtered = None
                self.still_counter = 0
                self.prev_buttons = {}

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
        b3, b4 = raw[3], raw[4]
        return {
            "Y": bool(b3 & 0x01), "X": bool(b3 & 0x02), "B": bool(b3 & 0x04), "A": bool(b3 & 0x08),
            "SR": bool(b3 & 0x10), "SL": bool(b3 & 0x20), "R": bool(b3 & 0x40), "ZR": bool(b3 & 0x80),
            "PLUS": bool(b4 & 0x02), "R3": bool(b4 & 0x04), "HOME": bool(b4 & 0x10),
        }

    def _update_dynamic_bias(self, acc_f, raw_gyro_lsb, is_casting):
        """מזהה רגעי מנוחה (על שולחן או ביד יציבה) ומעדכן את היסט הג'ירוסקופ ברציפות"""
        if is_casting:
            self.still_counter = 0
            self.prev_acc_filtered = acc_f.copy()
            return False

        gyr_corrected_rad = (raw_gyro_lsb - self.gyro_bias) * GYRO_TO_RAD
        gyro_mag = np.linalg.norm(gyr_corrected_rad)
        acc_mag = np.linalg.norm(acc_f)
        acc_jerk = (
            np.linalg.norm(acc_f - self.prev_acc_filtered)
            if self.prev_acc_filtered is not None
            else 0.0
        )
        self.prev_acc_filtered = acc_f.copy()

        is_still = (
            gyro_mag < self.GYRO_STILL_THRESH_RAD
            and abs(acc_mag - 1.0) < self.ACC_GRAVITY_TOL
            and acc_jerk < self.ACC_JERK_TOL
        )

        if is_still:
            self.still_counter += 1
            if self.still_counter >= self.STILL_SAMPLES_REQUIRED:
                self.gyro_bias = (
                    (1.0 - self.BIAS_EMA_ALPHA) * self.gyro_bias
                    + self.BIAS_EMA_ALPHA * raw_gyro_lsb
                )
                return True
        else:
            self.still_counter = 0

        return False

    def calibrate_initial_bias(self, duration=0.5):
        """כיול ראשוני קצר - הייצוב הרציף ימשיך לתקן כל זליגה בהמשך"""
        print("מבצע אתחול ראשוני קצר (0.5 שנ')...")
        raw_gyros = []
        t_end = time.perf_counter() + duration
        while time.perf_counter() < t_end:
            try:
                raw = self.dev.read(49, timeout_ms=100)
                if raw and raw[0] == 0x30 and len(raw) >= 49:
                    for offset in (13, 25, 37):
                        _, _, _, gx, gy, gz = struct.unpack_from('<hhhhhh', bytes(raw), offset)
                        # מערכת צירים ימנית תקנית עם Z חיובי כלפי מעלה: [gy, gx, -gz]
                        raw_gyros.append([gy, gx, -gz])
            except OSError:
                self._connect_blocking()
                t_end = time.perf_counter() + duration
                raw_gyros.clear()

        if raw_gyros:
            self.gyro_bias = np.mean(raw_gyros, axis=0)
        self.acc_filtered = None
        self.gyro_filtered = None
        self.prev_acc_filtered = None
        print("מוכן (ייצוב דינמי פעיל ברקע).")

    #return samples, buttons, events, is_stabilizing
    def step(self) -> (list,dict,list,bool):
        try:
            raw = self.dev.read(49, timeout_ms=100)
        except OSError:
            print("\n[WARNING] אבד קשר עם השלט (OSError) - מנסה להתחבר מחדש...")
            self._connect_blocking()
            return [], {}, [], False

        if not raw or raw[0] != 0x30 or len(raw) < 49:
            return [], {}, [], False

        buttons = self._parse_buttons(raw)
        events = []
        for btn, is_down in buttons.items():
            was_down = self.prev_buttons.get(btn, False)
            if is_down != was_down:
                events.append((btn, is_down))
        self.prev_buttons = buttons

        for btn, is_down in events:
            if btn == "HOME" and is_down:
                self.in_combat_mode = not self.in_combat_mode
                mask = (0xF if self.gyro_aim_enabled else 0x3) if self.in_combat_mode else 0x0
                self.set_leds(player_mask=mask, home_on=self.in_combat_mode)
                print(f"\n[MODE] {'Combat Mode ON' if self.in_combat_mode else 'Exploration Mode'}")

        for btn, is_down in events:
            if btn == "SR" and is_down:
                now = time.perf_counter()
                if now - self.last_sr_press <= 0.35:
                    self.gyro_aim_enabled = not self.gyro_aim_enabled
                    if self.in_combat_mode:
                        self.set_leds(player_mask=(0xF if self.gyro_aim_enabled else 0x3), home_on=True)
                    print(f"\n[AIM] מצב כוונת: {'Gyro Aim' if self.gyro_aim_enabled else 'Stick Aim'}")
                self.last_sr_press = now

        samples = []
        is_stabilizing = False
        is_casting = buttons.get("ZR", False)

        for offset in (13, 25, 37):
            ax_raw, ay_raw, az_raw, gx_raw, gy_raw, gz_raw = struct.unpack_from('<hhhhhh', bytes(raw), offset)

            # מערכת צירים ימנית תקנית: X=ימינה, Y=קדימה (+1g לתקרה), Z=למעלה (+1g בשולחן)
            acc = np.array([ay_raw, ax_raw, -az_raw], dtype=np.float64) * ACC_SCALE
            raw_gyro_lsb = np.array([gy_raw, gx_raw, -gz_raw], dtype=np.float64)

            if self.acc_filtered is None:
                self.acc_filtered = acc.copy()
            else:
                self.acc_filtered = self.lpf_alpha * acc + (1.0 - self.lpf_alpha) * self.acc_filtered

            # עדכון ייצוב רציף מול התאוצה המסוננת
            if self._update_dynamic_bias(self.acc_filtered, raw_gyro_lsb, is_casting):
                is_stabilizing = True

            gyr = (raw_gyro_lsb - self.gyro_bias) * GYRO_TO_RAD

            if self.gyro_filtered is None:
                self.gyro_filtered = gyr.copy()
            else:
                self.gyro_filtered = (
                        self.lpf_alpha * gyr + (1.0 - self.lpf_alpha) * self.gyro_filtered
                )

            samples.append({
                "raw": (acc, gyr),
                "filtered": (self.acc_filtered.copy(), self.gyro_filtered.copy())
            })

        return samples, buttons, events, is_stabilizing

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


def get_wand_elevation_deg(q):
    """
    מחשב את זווית ההרמה האמיתית של אורך השלט (ציר Y המקומי) ביחס לאופק.
    מחזיר: +90° לתקרה, 0° אופקי, -90° לרצפה.
    """
    w, x, y, z = q / np.linalg.norm(q)
    up_dot = 2.0 * (y * z + w * x)
    return np.degrees(np.arcsin(np.clip(up_dot, -1.0, 1.0)))


if __name__ == "__main__":
    wand = WandHardwareController(lpf_alpha=0.25)
    try:
        wand.calibrate_initial_bias(0.5)
        madgwick = Madgwick(frequency=200.0, beta=1.5)  # beta גבוה להתכנסות מיידית בהדלקה
        q = np.array([1.0, 0.0, 0.0, 0.0])

        # Warm-up: 50 חבילות (~0.25 שנ') לנעילה מיידית על כוח הכבידה
        for _ in range(50):
            samples, _, _, _ = wand.step()
            for s in samples:
                acc_f, gyr_f = s["filtered"]
                q = madgwick.updateIMU(q, gyr=gyr_f, acc=acc_f)

        # חובה ליצור מופע חדש כדי ש-beta=0.04 יעדכן את ה-gain הפנימי!
        madgwick = Madgwick(frequency=200.0, beta=0.04)

        yaw_center = 0.0
        elev_center = 0.0

        print("מוכן! החזק את השלט יציב 0.2 שנ' ותראה [STABLE] ונעילת Yaw:")

        mid_cast = False
        protego_active = False
        casting_list = []
        cast_time = None

        while True:
            samples, buttons, events, is_stabilizing = wand.step()
            for s in samples:
                acc_f, gyr_f = s["filtered"]
                q = madgwick.updateIMU(q, gyr=gyr_f, acc=acc_f)

            if not samples:
                continue

            roll, pitch, yaw = quat_to_euler_deg(q)
            elev = get_wand_elevation_deg(q)

            for btn, is_down in events:
                if btn == "PLUS" and is_down:
                    yaw_center, elev_center = yaw, elev
                    print("\n[CAMERA] מרכז המצלמה אופס!")

            rel_yaw = ((yaw - yaw_center + 180) % 360) - 180
            rel_elev = elev - elev_center

            is_protego = buttons.get("R") and elev >= 45

            if buttons.get("ZR"):
                cam_status = "FROZEN (Casting...)"
                #g_elev, g_roll, g_yaw, acc_elev, acc_roll, acc_yaw
                if not mid_cast:
                    mid_cast = True
                    cast_time = time.perf_counter()-0.005

                for s in samples:
                    accs,gyros = s["raw"]
                    gyro_p,gyro_r,gyro_y = gyros
                    acc_p,acc_r,acc_y = accs
                    cast_time += 0.005
                    casting_list.append((cast_time,gyro_p, gyro_r, gyro_y, acc_p, acc_r, acc_y))

            elif is_protego:
                cam_status = "Protego!"
            elif abs(rel_yaw) <= 15.0 and abs(rel_elev) <= 15.0:
                cam_status = "DEADZONE (0, 0)"
            else:
                cam_status = f"ROTATE (dYaw={rel_yaw:+.1f}°, dElev={rel_elev:+.1f}°)"

            if mid_cast and not buttons.get("ZR"):
                mid_cast = False
                #serilize
                casting_list = []
                None

            if is_protego and not protego_active:
                protego_active = True
                #sendUDP update to the mod
            elif not buttons.get("R") and elev < 35.0:
                protego_active = False

            stab_tag = "STABLE" if is_stabilizing else "MOVING"
            print(
                f"\r[{stab_tag}] | {cam_status:<28} | Yaw:{yaw:6.1f}° | Elev:{elev:5.1f}°   ",
                end="",
                flush=True
            )

    except KeyboardInterrupt:
        print("\nנסגר.")
    finally:
        wand.close()