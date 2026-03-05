import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from inception_model import build_inception_model


def train_model():
    # verileri yükle
    X_train = np.load("X_train.npy")  # (num_samples, 128, 9)
    y_train = np.load("y_train.npy")  # (num_samples, 6)
    X_test = np.load("X_test.npy")
    y_test = np.load("y_test.npy")

    # inception modeli oluştur
    input_shape = (X_train.shape[1], X_train.shape[2])  # (128, 9)
    num_classes = y_train.shape[1]

    model = build_inception_model(input_shape, num_classes)
    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=0.001),
        metrics=["accuracy"]
    )

    # callbacks (erken durdurma ve model kaydı)
    early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    checkpoint = ModelCheckpoint("best_model.h5", monitor="val_accuracy", save_best_only=True)

    # model eğitimi
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=10,
        batch_size=64,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )

    # eğitim süreci grafikleri
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Eğitim Kaybı")
    plt.plot(history.history["val_loss"], label="Doğrulama Kaybı")
    plt.title("Kayıp Grafiği")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"], label="Eğitim Doğruluğu")
    plt.plot(history.history["val_accuracy"], label="Doğrulama Doğruluğu")
    plt.title("Doğruluk Grafiği")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    train_model()