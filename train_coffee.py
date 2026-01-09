import os
import json
import tensorflow as tf

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10
MODEL_OUT = "trained_model.keras"
CLASS_NAMES_OUT = "class_names.json"


def load_datasets():
    if os.path.isdir('valid'):
        train_ds = tf.keras.utils.image_dataset_from_directory(
            'train',
            labels='inferred',
            label_mode='categorical',
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            shuffle=True,
            seed=1337
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            'valid',
            labels='inferred',
            label_mode='categorical',
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            shuffle=True,
            seed=1337
        )
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            'train',
            labels='inferred',
            label_mode='categorical',
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            shuffle=True,
            validation_split=0.2,
            subset='training',
            seed=1337
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            'train',
            labels='inferred',
            label_mode='categorical',
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            shuffle=True,
            validation_split=0.2,
            subset='validation',
            seed=1337
        )
    return train_ds, val_ds


def build_model(num_classes: int) -> tf.keras.Model:
    cnn = tf.keras.models.Sequential()
    cnn.add(tf.keras.layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)))
    cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, padding='same', activation='relu'))
    cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation='relu'))
    cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))

    cnn.add(tf.keras.layers.Conv2D(filters=64, kernel_size=3, padding='same', activation='relu'))
    cnn.add(tf.keras.layers.Conv2D(filters=64, kernel_size=3, activation='relu'))
    cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))

    cnn.add(tf.keras.layers.Conv2D(filters=128, kernel_size=3, padding='same', activation='relu'))
    cnn.add(tf.keras.layers.Conv2D(filters=128, kernel_size=3, activation='relu'))
    cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))

    cnn.add(tf.keras.layers.Conv2D(filters=256, kernel_size=3, padding='same', activation='relu'))
    cnn.add(tf.keras.layers.Conv2D(filters=256, kernel_size=3, activation='relu'))
    cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))

    cnn.add(tf.keras.layers.Dropout(0.25))
    cnn.add(tf.keras.layers.Flatten())
    cnn.add(tf.keras.layers.Dense(units=1500, activation='relu'))
    cnn.add(tf.keras.layers.Dropout(0.4))
    cnn.add(tf.keras.layers.Dense(units=num_classes, activation='softmax'))

    cnn.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                loss='categorical_crossentropy',
                metrics=['accuracy'])
    return cnn


def main():
    train_ds, val_ds = load_datasets()
    class_names = train_ds.class_names
    num_classes = len(class_names)
    print("Classes:", class_names)

    # Optional: prefetch for performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds_pref = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds_pref = val_ds.prefetch(buffer_size=AUTOTUNE)

    model = build_model(num_classes)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(MODEL_OUT, save_best_only=True, monitor='val_accuracy', mode='max'),
        tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', mode='max', patience=3, restore_best_weights=True)
    ]

    history = model.fit(
        train_ds_pref,
        validation_data=val_ds_pref,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Ensure final save exists
    model.save(MODEL_OUT)

    # Save class names for reference
    with open(CLASS_NAMES_OUT, 'w') as f:
        json.dump(class_names, f)

    print(f"Saved model to {MODEL_OUT} and class names to {CLASS_NAMES_OUT}")


if __name__ == "__main__":
    main()
