# Inception ile İnsan Aktivitesi Tanımı
# Dataset: UCI HAR - 30 bireyden 9 kanallı sensör verisi (128 zaman adımı)
# Aktiviteler: yürüme, merdiven çıkma/inme, oturma, ayakta durma, uzanma

import numpy as np
import os

# segmentlenmiş inertial sinyalleri oku
def load_inertial_signals(folder_path, subset="train"):
    signal_names = [
        "body_acc_x", "body_acc_y", "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z",
        "total_acc_x", "total_acc_y", "total_acc_z"
    ]
    signals_data = []
    for signal in signal_names:
        filename = f"{signal}_{subset}.txt"
        file_path = os.path.join(folder_path, filename)
        data = np.loadtxt(file_path)
        signals_data.append(data)

    # (9, n_samples, 128) -> (n_samples, 128, 9)
    stacked = np.stack(signals_data, axis=0).transpose(1, 2, 0)
    return stacked


if __name__ == "__main__":
    # eğitim seti
    X_train = load_inertial_signals("UCI HAR Dataset/train/Inertial Signals", subset="train")
    y_train = np.loadtxt("UCI HAR Dataset/train/y_train.txt").astype(int) - 1
    print("Train:", X_train.shape, y_train.shape)

    # test seti
    X_test = load_inertial_signals("UCI HAR Dataset/test/Inertial Signals", subset="test")
    y_test = np.loadtxt("UCI HAR Dataset/test/y_test.txt").astype(int) - 1
    print("Test:", X_test.shape, y_test.shape)

    # kaydet
    np.save("X_train_raw.npy", X_train)
    np.save("X_test_raw.npy", X_test)
    np.save("y_train_raw.npy", y_train)
    np.save("y_test_raw.npy", y_test)
    print("Veri kaydedildi.")