import tensorflow as tf
import os
import random

IMG_SIZE = (160, 160)

def decode_and_resize(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32)
    return img, label

def build_dataset(paths, labels, batch_size, shuffle=False):
    paths_tensor = tf.constant(paths)
    labels_tensor = tf.constant(labels, dtype=tf.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths_tensor, labels_tensor))
    ds = ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(buffer_size=min(1000, len(paths)))
    ds = ds.batch(batch_size).prefetch(1)
    return ds
