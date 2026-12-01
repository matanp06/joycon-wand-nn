import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from ahrs.filters import Madgwick
from movment_recognition import WandHardwareController


def quat_to_rot_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y**2 + z**2), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x**2 + z**2), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x**2 + y**2)]
    ])


def build_wand_box():
    w, l, h = 0.25, 1.35, 0.14
    vertices = np.array([
        [-w, -l, -h], [w, -l, -h], [w, l, -h], [-w, l, -h],
        [-w, -l,  h], [w, -l,  h], [w, l,  h], [-w, l,  h]
    ])
    faces_idx = [
        [0, 1, 2, 3],  # תחתית
        [4, 5, 6, 7],  # חזית כפתורי ABXY (סגול)
        [1, 2, 6, 5],  # צד מסילה
        [0, 3, 7, 4],  # צד פנימי
        [2, 3, 7, 6],  # קצה השרביט - R/ZR (ירוק)
        [0, 1, 5, 4]   # בסיס הידית (אדום)
    ]
    colors = ['#334155', '#6366f1', '#94a3b8', '#94a3b8', '#22c55e', '#ef4444']
    return vertices, faces_idx, colors


def run_visualizer():
    wand = WandHardwareController(lpf_alpha=0.25)
    try:
        wand.calibrate_initial_bias(0.5)
        madgwick = Madgwick(frequency=200.0, beta=1.5)
        q = np.array([1.0, 0.0, 0.0, 0.0])

        for _ in range(50):
            samples, _, _, _ = wand.step()
            for s in samples:
                acc_f, gyr_f = s["filtered"]
                q = madgwick.updateIMU(q, gyr=gyr_f, acc=acc_f)

        madgwick = Madgwick(frequency=200.0, beta=0.04)

        plt.ion()
        fig = plt.figure(figsize=(8, 7))
        fig.canvas.manager.set_window_title("3D Wand Orientation Visualizer (Press PLUS to Recenter)")
        ax = fig.add_subplot(111, projection='3d')

        base_verts, faces_idx, face_colors = build_wand_box()
        poly = Poly3DCollection([], facecolors=face_colors, edgecolors='#0f172a', linewidths=1.2, alpha=0.92)
        ax.add_collection3d(poly)

        ax.quiver(0, 0, 0, 1.4, 0, 0, color='red', linestyle='--', alpha=0.5, label='X (Right)')
        ax.quiver(0, 0, 0, 0, 1.4, 0, color='green', linewidth=2, label='Y (Forward)')
        ax.quiver(0, 0, 0, 0, 0, 1.4, color='blue', linewidth=2, label='Z (Up)')

        ax.set_xlim([-1.6, 1.6])
        ax.set_ylim([-1.6, 1.6])
        ax.set_zlim([-1.6, 1.6])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend(loc='upper left')
        ax.view_init(elev=22, azim=-55)

        yaw_zero_rad = 0.0
        last_draw = 0.0
        print("\n[VISUALIZER] החלון פתוח! לחץ PLUS (+) ליישור התיבה מול המסך.")

        while plt.fignum_exists(fig.number):
            is_stabilizing = False
            got_data = False

            # ריקון כל החבילות שהצטברו בתור בזמן ציור הפריים הקודם (אפס דיליי)
            while True:
                t0 = time.perf_counter()
                samples, buttons, events, stab = wand.step()
                dt = time.perf_counter() - t0

                if not samples:
                    break

                got_data = True
                is_stabilizing = stab
                for s in samples:
                    acc_f, gyr_f = s["filtered"]
                    q = madgwick.updateIMU(q, gyr=gyr_f, acc=acc_f)

                for btn, is_down in events:
                    if btn == "PLUS" and is_down:
                        fwd = quat_to_rot_matrix(q)[:, 1]
                        yaw_zero_rad = np.arctan2(fwd[0], fwd[1])
                        print("[VISUALIZER] כיוון קדימה אופס!")

                # אם הקריאה חיכתה לחבילה חדשה מהחומרה (>3ms), התור ריק ואפשר לצייר
                if dt > 0.003:
                    break

            if not got_data:
                continue

            now = time.perf_counter()
            if now - last_draw >= 0.02:
                last_draw = now
                R_curr = quat_to_rot_matrix(q)

                # סיבוב אופקי סביב Z בלבד ליישור ה-Yaw מבלי לגעת בזווית הגובה
                c, s_ang = np.cos(yaw_zero_rad), np.sin(yaw_zero_rad)
                R_yaw_cancel = np.array([
                    [c, -s_ang, 0],
                    [s_ang, c,  0],
                    [0,     0,  1]
                ])

                R_display = R_yaw_cancel @ R_curr
                rotated_verts = (R_display @ base_verts.T).T
                faces = [[rotated_verts[idx] for idx in face] for face in faces_idx]
                poly.set_verts(faces)

                tip_vec = R_display[:, 1]
                elev_deg = np.degrees(np.arcsin(np.clip(tip_vec[2], -1.0, 1.0)))
                rel_yaw_deg = np.degrees(np.arctan2(tip_vec[0], tip_vec[1]))
                status = "STABLE" if is_stabilizing else "MOVING"
                ax.set_title(
                    f"[{status}] Yaw={rel_yaw_deg:+.1f}° | Elev={elev_deg:+.1f}° | Tip Z={tip_vec[2]:+.2f}",
                    fontsize=11
                )
                plt.pause(0.001)

    except KeyboardInterrupt:
        print("\nנסגר.")
    finally:
        wand.close()
        plt.close('all')


if __name__ == "__main__":
    run_visualizer()