"""Original LSTM architecture, with streaming data adapters."""
import numpy as np
import tensorflow as tf


def build_lstm(seq_len=100, n_features=32, learning_rate=1e-3):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(seq_len, n_features)),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(2),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='mse', metrics=['mae'], jit_compile=False)
    return model


def make_dataset(features, positions, targets, seq_len, batch_size, shuffle, seed):
    """Materialize individual windows on demand, not all overlapping windows."""
    with tf.device('/CPU:0'):
        x = tf.convert_to_tensor(np.asarray(features, dtype=np.float32))
        y = tf.convert_to_tensor(np.asarray(positions, dtype=np.float32))
        dataset = tf.data.Dataset.from_tensor_slices(np.asarray(targets, dtype=np.int64))
        if shuffle:
            dataset = dataset.shuffle(len(targets), seed=seed, reshuffle_each_iteration=True)

        def window(t):
            return tf.ensure_shape(x[t-seq_len:t], (seq_len, features.shape[1])), y[t]

        dataset = dataset.map(window, num_parallel_calls=tf.data.AUTOTUNE)
        options = tf.data.Options()
        options.experimental_deterministic = True
        return dataset.with_options(options).batch(batch_size).prefetch(tf.data.AUTOTUNE)
