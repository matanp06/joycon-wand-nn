import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from ahrs.filters import Madgwick

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"


def quat_to_rot_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y**2 + z**2), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x**2 + z**2), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x**2 + y**2)]
    ])


def reconstruct_3d_trajectory(raw_data: np.ndarray) -> np.ndarray:
    """
    משחזר את מסלול קצה השרביט (X, Y, Z) מתוך הנתונים הגולמיים (N, 7):
    [timestamp, gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z]
    """
    timestamps = raw_data[:, 0]
    gyros = raw_data[:, 1:4]
    accs = raw_data[:, 4:7]
    n = len(timestamps)

    madgwick = Madgwick(frequency=200.0, beta=0.08)
    # אתחול כבידה מהפריימים הראשונים כדי שהצורה תהיה מיושרת לאופק
    q = np.array([1.0, 0.0, 0.0, 0.0])
    for _ in range(30):
        q = madgwick.updateIMU(q, gyr=np.zeros(3), acc=accs[0])

    # 1. חישוב וקטור ההצבעה של קצה השרביט (ציר Y המקומי) לאורך הזמן
    tip_positions = np.zeros((n, 3))
    linear_accs = np.zeros((n, 3))

    for i in range(n):
        q = madgwick.updateIMU(q, gyr=gyros[i], acc=accs[i])
        R = quat_to_rot_matrix(q)
        tip_positions[i] = R[:, 1]  # קצה השרביט (אורך 1 מטר)

        # קיזוז כוח הכבידה לקבלת תאוצה קווית אמיתית במרחב העולם
        world_acc = R @ accs[i]
        linear_accs[i] = world_acc - np.array([0.0, 0.0, 1.0])

    # 2. יישור תנועת ההתחלה קדימה (ציר Y חיובי) כדי שכל הדגימות ייראו מאותה זווית
    fwd0 = tip_positions[0]
    yaw0 = np.arctan2(fwd0[0], fwd0[1])
    c, s = np.cos(yaw0), np.sin(yaw0)
    R_align = np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ])
    tip_positions = (R_align @ tip_positions.T).T
    linear_accs = (R_align @ linear_accs.T).T

    # 3. הוספת תזוזה קווית (אינטגרציה כפולה מרוסנת + תיקון סחיפה) לזיהוי דקירות/משיכות
    dt = np.diff(timestamps, prepend=timestamps[0])
    dt[0] = 0.005
    vel = np.cumsum(linear_accs * dt[:, None] * 9.81, axis=0)
    # תיקון סחיפת מהירות ליניארית (הנחה שבתחילת ובסוף הקסם המהירות ~0)
    drift = np.linspace(0, 1, n)[:, None] * vel[-1]
    vel_corrected = vel - drift
    lin_pos = np.cumsum(vel_corrected * dt[:, None], axis=0)

    # שילוב תנועת הזווית של קצה השרביט + התנועה הקווית (דקירה/משיכה)
    trajectory = tip_positions + 0.65 * lin_pos
    # מירכוז סביב נקודת ההתחלה (0, 0, 0)
    trajectory -= trajectory[0]
    return trajectory


class SpellInspector:
    def __init__(self, files: list[Path]):
        self.files = files
        self.idx = 0
        self.frame_idx = 0
        self.traj = None
        self.meta = {}

        self.fig = plt.figure(figsize=(9, 7.5))
        self.fig.canvas.manager.set_window_title("3D Spell Trajectory Inspector")
        self.ax = self.fig.add_subplot(111, projection="3d")

        # אלמנטים גרפיים
        (self.full_line,) = self.ax.plot([], [], [], color="#94a3b8", linestyle="--", linewidth=1.2, alpha=0.6, label="Full Path")
        (self.trail_line,) = self.ax.plot([], [], [], color="#3b82f6", linewidth=2.5, label="Trace")
        (self.blue_dot,) = self.ax.plot([], [], [], marker="o", markersize=11, color="#2563eb", markeredgecolor="white", markeredgewidth=1.5, label="Wand Tip")
        (self.start_dot,) = self.ax.plot([], [], [], marker="o", markersize=8, color="#16a34a", label="Start")
        (self.end_dot,) = self.ax.plot([], [], [], marker="X", markersize=9, color="#dc2626", label="End")

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.load_current()

        self.anim = FuncAnimation(self.fig, self.update_anim, interval=15, blit=False, cache_frame_data=False)

    def load_current(self):
        if not self.files:
            self.ax.clear()
            self.ax.set_title("אין דגימות להצגה!", fontsize=14)
            self.fig.canvas.draw_idle()
            return

        self.idx = self.idx % len(self.files)
        filepath = self.files[self.idx]
        data = np.load(filepath)
        raw_data = data["raw_data"]

        self.meta = {
            "name": str(data["spell_name"]),
            "duration": float(data["duration"]),
            "samples": raw_data.shape[0],
            "filename": filepath.name,
        }
        self.traj = reconstruct_3d_trajectory(raw_data)
        self.frame_idx = 0

        # עדכון קווי המסלול והגבולות
        x, y, z = self.traj[:, 0], self.traj[:, 1], self.traj[:, 2]
        self.full_line.set_data_3d(x, y, z)
        self.start_dot.set_data_3d([x[0]], [y[0]], [z[0]])
        self.end_dot.set_data_3d([x[-1]], [y[-1]], [z[-1]])

        max_range = max(np.ptp(x), np.ptp(y), np.ptp(z), 0.4) * 0.65
        mid_x, mid_y, mid_z = np.mean(x), np.mean(y), np.mean(z)
        self.ax.set_xlim(mid_x - max_range, mid_x + max_range)
        self.ax.set_ylim(mid_y - max_range, mid_y + max_range)
        self.ax.set_zlim(mid_z - max_range, mid_z + max_range)

        self.ax.set_xlabel("X (Right / Left)")
        self.ax.set_ylabel("Y (Forward Thrust)")
        self.ax.set_zlabel("Z (Up / Down)")
        self.ax.legend(loc="upper left")
        # זווית מבט כאילו אתה מסתכל מהגב שלך קדימה לעבר השרביט
        self.ax.view_init(elev=18, azim=-85)

        self.ax.set_title(
            f"[{self.idx + 1}/{len(self.files)}] {self.meta['name']} | {self.meta['duration']:.2f}s ({self.meta['samples']} pts)\n"
            f"{self.meta['filename']}  |  [←/→] מעבר  [Space] שידור חוזר  [D/Del] מחיקה",
            fontsize=11,
        )
        self.fig.canvas.draw_idle()

    def update_anim(self, _frame):
        if self.traj is None or len(self.traj) == 0:
            return
        # מתקדם 3 דגימות בכל פריים אנימציה (~15ms) לתנועה חלקה בזמן אמת
        self.frame_idx += 3
        if self.frame_idx >= len(self.traj):
            self.frame_idx = 0

        idx = self.frame_idx
        self.trail_line.set_data_3d(self.traj[:idx + 1, 0], self.traj[:idx + 1, 1], self.traj[:idx + 1, 2])
        self.blue_dot.set_data_3d([self.traj[idx, 0]], [self.traj[idx, 1]], [self.traj[idx, 2]])

    def on_key(self, event):
        if not self.files:
            return
        if event.key == "right":
            self.idx += 1
            self.load_current()
        elif event.key == "left":
            self.idx -= 1
            self.load_current()
        elif event.key == " ":
            self.frame_idx = 0
        elif event.key in ("delete", "d"):
            target = self.files.pop(self.idx)
            os.remove(target)
            print(f"[DELETED] נמחק: {target.name}")
            self.load_current()


def select_files() -> list[Path]:
    if not DATASET_DIR.exists():
        print(f"תיקיית {DATASET_DIR} לא נמצאה. הקלט קודם דגימות עם spells_recorder.py.")
        return []

    folders = sorted([d for d in DATASET_DIR.iterdir() if d.is_dir()])
    if not folders:
        print("לא נמצאו תיקיות קסמים בתוך dataset.")
        return []

    print("\nבחר תיקיית קסם לצפייה:")
    print("  0: כל הקסמים יחד")
    for i, folder in enumerate(folders, start=1):
        count = len(list(folder.glob("*.npz")))
        print(f"  {i}: {folder.name} ({count} דגימות)")

    choice = input("> ").strip()
    if choice == "0":
        return sorted(DATASET_DIR.rglob("*.npz"))
    if choice.isdigit() and 1 <= int(choice) <= len(folders):
        return sorted(folders[int(choice) - 1].glob("*.npz"))
    return []


if __name__ == "__main__":
    npz_files = select_files()
    if npz_files:
        inspector = SpellInspector(npz_files)
        plt.show()