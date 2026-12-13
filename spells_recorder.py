import time
import numpy as np
import threading
import os
from datetime import datetime
from movment_recognition import WandHardwareController
from enum import IntEnum
from pathlib import Path

# מעגן את הנתיב לתיקייה שבה נמצא הקובץ spell_recorder.py עצמו
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"

class Spell(IntEnum):
    NOISE = 0
    INCENDIO = 1
    CONFRINGO = 2
    AVADA_KEDAVRA = 3
    GLACIUS = 4
    ACCIO = 5
    DEPULSO = 6
    LEVIOSO = 7
    DESCENDO = 8
    DIFFINDO = 9
    EXPELLIARMUS = 10
    TRANSFORMATION = 11
    CRUCIO = 12
    BOMBARDA = 13
    FLIPENDO = 14
    IMPERIO = 15
    ARRESTO_MOMENTUM = 16

spell_lock = threading.Lock()
spell = None

def ask_spell_worker():
    global spell
    try:
        print("\nבחר קסם (הקלד מספר ולחץ Enter):")
        for s in Spell:
            print(f"  {s.value}: {s.name}")
        while True:
            choice = input("> ").strip()
            if choice.isdigit() and int(choice) in [s.value for s in Spell]:
                spell = Spell(int(choice))
                print(f"נבחר: {spell.name}")
                break
    finally:
        # המנעול משתחרר תמיד בסיום, גם אם הייתה שגיאה
        spell_lock.release()


def save_spell_sample(spell: Spell, casting_list: list) -> str | None:
    arr = np.array(casting_list, dtype=np.float64)
    if arr.shape[0] < 15:
        print(f"\n[REJECTED] קצר מדי ({arr.shape[0]} דגימות), לא נשמר.")
        return None

    duration = float(arr[-1, 0] - arr[0, 0])
    if duration < 0.15 or duration > 3.0:
        print(f"\n[REJECTED] משך לא תקין ({duration:.2f}s — נדרש 0.15s–3.0s), לא נשמר.")
        return None

    spell_dir = os.path.join(DATASET_DIR, spell.name)
    os.makedirs(spell_dir, exist_ok=True)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filepath = os.path.join(spell_dir, f"{spell.name}_{timestamp_str}.npz")

    np.savez(
        filepath,
        raw_data=arr,
        spell_name=spell.name,
        label=int(spell.value),
        duration=duration,
    )

    total_count = len([f for f in os.listdir(spell_dir) if f.endswith(".npz")])
    print(f"\n[SAVED] {spell.name} | משך: {duration:.2f}s ({arr.shape[0]} דגימות) | סה\"כ בתיקייה: {total_count}")
    return filepath

def delete_last_sample(last_filepath: str | None) -> None:
    if last_filepath and os.path.exists(last_filepath):
        os.remove(last_filepath)
        print(f"\n[DELETED] נמחקה הדגימה האחרונה: {os.path.basename(last_filepath)}")
        return
    print("\n[DELETE] אין דגימה אחרונה למחיקה.")

if __name__ == "__main__":
    wand = WandHardwareController(lpf_alpha=0.25)
    try:
        wand.calibrate_initial_bias(0.5)

        ended = False
        recording = False
        cast_time = 0.0
        casting_list = []
        last_path = None


        while not ended:
            samples, buttons, events, is_stabilizing = wand.step()
            if not samples: continue

            if spell is None:
                #show select spell
                # מנסה לתפוס את המנעול בלי לחסום את הלולאה; מצליח רק פעם אחת
                if spell_lock.acquire(blocking=False):
                    threading.Thread(target=ask_spell_worker, daemon=True).start()
                continue


            if not recording:
                for btn, is_down in events:
                    #delete last sample
                    if btn == "X" and is_down:
                        delete_last_sample(last_path)
                        last_path = None

                    # change spell
                    elif btn == "A" and is_down:
                        spell = None
                        last_path = None

                    # end session
                    elif btn == "B" and is_down:
                        ended = True

            if buttons.get("ZR") and spell is not None:
                if not recording:
                    recording = True
                    cast_time = time.perf_counter()-0.005
                    print(f"\r🔴 מקליט {spell.name}...", end="", flush=True)

                for s in samples:
                    accs,gyros = s["raw"]
                    gyro_p,gyro_r,gyro_y = gyros
                    acc_p,acc_r,acc_y = accs
                    cast_time += 0.005
                    casting_list.append((cast_time,gyro_p, gyro_r, gyro_y, acc_p, acc_r, acc_y))

            elif recording and not buttons.get("ZR"):
                #end recording
                recording = False
                saved_path = save_spell_sample(spell, casting_list)
                if saved_path:
                    last_path = saved_path

                casting_list = []



    except KeyboardInterrupt:
        print("\nנסגר.")
    finally:
        wand.close()