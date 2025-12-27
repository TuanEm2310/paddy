# pipeline.py
import os
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

IMG_SIZE = 224
BATCH_SIZE = 16
AUTOTUNE = tf.data.AUTOTUNE

BASE_DIR = "data"
CSV_PATH = os.path.join(BASE_DIR, "train.csv")
IMAGE_DIR = os.path.join(BASE_DIR, "train_images")

def load_metadata():
    df = pd.read_csv(CSV_PATH)
    label_names = sorted(df["label"].unique())
    label2id = {name: idx for idx, name in enumerate(label_names)}
    id2label = {idx: name for name, idx in label2id.items()}
    df["label_id"] = df["label"].map(label2id)
    return df, label_names, label2id, id2label

def preprocess_fn(image_id, label_id, label_names):
    label_name = tf.gather(tf.constant(label_names), label_id)
    image_path = tf.strings.join(
        [tf.constant(IMAGE_DIR), "/", label_name, "/", image_id]
    )

    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0

    label = tf.one_hot(label_id, depth=len(label_names))
    return image, label

def build_dataset(df, label_names, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices(
        (df["image_id"].values, df["label_id"].values)
    )

    ds = ds.map(
        lambda x, y: preprocess_fn(x, y, label_names),
        num_parallel_calls=AUTOTUNE
    )

    if shuffle:
        ds = ds.shuffle(1000)

    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds

def get_datasets():
    df, label_names, label2id, id2label = load_metadata()

    train_df, val_df = train_test_split(
        df, test_size=0.2, stratify=df["label_id"], random_state=42
    )

    train_ds = build_dataset(train_df, label_names, shuffle=True)
    val_ds = build_dataset(val_df, label_names, shuffle=False)

    return train_ds, val_ds, label_names, label2id, id2label
