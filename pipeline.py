import random
import numpy as np
import json
import shutil
from pathlib import Path
from spells_recorder import Spell

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
NN_SAMPLES_DIR = PROJECT_DIR / "nn-samples"
FRAME_TARGET = 64
RANDOM_SEED = 50

def collect_and_split(train_ratio = 0.7, cv_ratio=0.15):

    rnd = random.Random(RANDOM_SEED)
    spells_split = {"train" : [],"cv": [], "test" :[]}
    for s in Spell:
        spell_dir = DATASET_DIR / s.name
        files = sorted(spell_dir.glob("*.npz")) if spell_dir.exists() else []

        n = len(files)
        if n == 0:
            continue

        if n < 3:
            print(f"Not enough files for spell {s.name}")
            continue

        shuffled_files = files.copy()
        rnd.shuffle(shuffled_files)

        spells_split["train"].append((shuffled_files[0],s))
        spells_split["cv"].append((shuffled_files[1],s))
        spells_split["test"].append((shuffled_files[2],s))

        n = n-3

        shuffled_files = shuffled_files[3:]
        n_train = int(n * train_ratio)
        n_cv = int(n * cv_ratio)

        for f in shuffled_files[:n_train]:
            spells_split["train"].append((f,s))
        for f in shuffled_files[n_train:n_train+n_cv]:
            spells_split["cv"].append((f,s))
        for f in shuffled_files[n_train+n_cv:]:
            spells_split["test"].append((f,s))

    return spells_split

#adding rotation for the sensors
def rotate_imu_3d(raw_data: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    rx = np.radians(rng.uniform(-4.0, 4.0))    # Pitch מוגבל (שומר על הפרדה בין דקירות להרמות)
    ry = np.radians(rng.uniform(-20.0, 20.0))  # Roll רחב (מחסן להבדלי אחיזה של פרק כף היד)
    rz = np.radians(rng.uniform(-15.0, 15.0))  # Yaw אופקי (שומר על קוטביות למעלה/למטה)

    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx

    aug = raw_data.copy()
    aug[:, 1:4] = (R @ aug[:, 1:4].T).T  # Gyro (X, Y, Z)
    aug[:, 4:7] = (R @ aug[:, 4:7].T).T  # Acc (X, Y, Z)
    return aug

#augumet of the raw_samples
def augument_raw_sample(raw_data: np.ndarray, rng: np.random.Generator) -> np.ndarray:

    #rotation augment:
    aug = rotate_imu_3d(raw_data, rng)

    #time augumet
    time_scale = float(rng.uniform(low=0.90, high=1.10))
    t0 = raw_data[0,0]
    aug[:,0] = t0 + (aug[:,0] - t0)*time_scale
    aug[:,1:4] = aug[:,1:4]/time_scale

    #intensity augumet
    intesity_scale = float(rng.uniform(low=0.92, high=1.08))
    aug[:,1:4] *= intesity_scale

    #noise scale
    aug[:, 1:4] += rng.normal(0.0, 0.03, size=aug[:, 1:4].shape)
    aug[:, 4:7] += rng.normal(0.0, 0.015, size=aug[:, 4:7].shape)

    return aug


def pre_proccess(raw_data:np.ndarray) -> tuple[np.ndarray | None, float]:
    data = np.asarray(raw_data,dtype=np.float64)
    if data.shape[0] < 15:
        return None, 0.0

    if data.shape[0] > 20:
        data = data[:-3,:]

    timestamps = data[:,0]
    duration = timestamps[-1] - timestamps[0]
    sensors = data[:,1:7]

    if duration <= 1e-6:
        return None, 0.0

    uniform_timeline = np.linspace(timestamps[0], timestamps[-1], FRAME_TARGET)
    resampled = np.zeros((FRAME_TARGET,6),dtype=np.float32)
    for col in range(6):
        resampled[:,col] = np.interp(uniform_timeline,timestamps,sensors[:,col])


    return resampled, duration



def build_NN_semples(augment_factor = 8):
    if NN_SAMPLES_DIR.exists():
        shutil.rmtree(NN_SAMPLES_DIR)

    splits = collect_and_split()
    rng  = np.random.default_rng(RANDOM_SEED)
    final_splits = {"train":[],"cv":[],"test":[]}
    for split_name,list_of_samples in splits.items():
        for file_path,spell in list_of_samples:
            with np.load(file_path) as data:
                raw_data = data["raw_data"]

            seq,dur = pre_proccess(raw_data)
            if seq is None:
                continue

            final_splits[split_name].append({
                "seq":seq,
                "dur":dur,
                "raw_data":raw_data,
                "spell":spell,
                "stem":f"{file_path.stem}_orig",
            })

            if split_name == "train":
                for aug_i in range(1,augment_factor+1):
                    aug_raw = augument_raw_sample(raw_data, rng)
                    aug_seq,aug_dur = pre_proccess(aug_raw)
                    if aug_seq is None:
                        continue
                    final_splits[split_name].append({
                        "seq":aug_seq,
                        "dur":aug_dur,
                        "raw_data":aug_raw,
                        "spell":spell,
                        "stem":f"{file_path.stem}_aug{aug_i:02d}"
                    })
    seq_tensor = np.stack([item["seq"]for item in final_splits["train"]],axis=0)
    seq_mean = np.mean(seq_tensor,axis=(0,1))
    seq_std = np.std(seq_tensor,axis=(0,1))

    NN_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(NN_SAMPLES_DIR/"norm_stats.json","w",encoding="utf-8") as f:
        json.dump({
            "mean":seq_mean.tolist(),
            "std":seq_std.tolist(),
            "target_frame":FRAME_TARGET,
            "classes_number":len(Spell)},f,indent=2)

    for split_name,list_of_samples in final_splits.items():
        for item in list_of_samples:
            seq_norm = ((item["seq"]-seq_mean)/(seq_std + 1e-8)).astype(np.float32)
            output_dir= NN_SAMPLES_DIR/split_name/item["spell"].name
            output_dir.mkdir(parents=True, exist_ok=True)
            np.savez(
                output_dir/f"{item['stem']}.npz",
                seq=seq_norm,
                dur=item["dur"].astype(np.float32),
                label=np.int64(item["spell"].value),
                name=item["spell"].name,
                raw_data=item["raw_data"]
            )





if __name__ == "__main__":
    build_NN_semples()











