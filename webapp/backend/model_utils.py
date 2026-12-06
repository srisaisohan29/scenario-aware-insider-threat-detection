"""
model_utils.py — Custom Keras layers and model loader for ITDSTS.

CRITICAL: SinusoidalTokenEmbedding MUST be registered with
@keras.utils.register_keras_serializable() AND passed in custom_objects
to guarantee .keras model loading on all TF/Keras versions.
"""

import os
import logging
import warnings

# ── Suppress TensorFlow noise BEFORE importing TF ──────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"]      = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"]     = "0"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "false"
os.environ["TF_CPP_MIN_VLOG_LEVEL"]     = "0"
os.environ["CUDA_VISIBLE_DEVICES"]      = "-1"
os.environ["TF_NUM_INTEROP_THREADS"]    = "2"
os.environ["TF_NUM_INTRAOP_THREADS"]    = "2"

warnings.filterwarnings("ignore", category=DeprecationWarning, module="tensorflow")
warnings.filterwarnings("ignore", category=UserWarning,        module="tensorflow")

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import load_model

tf.get_logger().setLevel("ERROR")

# Cap thread pools to reduce resident RAM on CPU-only inference
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(2)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sinusoidal positional encoding  (matches notebook exactly)
# ---------------------------------------------------------------------------

def get_sinusoidal_encoding(max_len: int, d_model: int) -> tf.Tensor:
    positions = np.arange(max_len)[:, np.newaxis]
    dims      = np.arange(d_model)[np.newaxis, :]
    angles    = positions / np.power(10000, (2 * (dims // 2)) / np.float32(d_model))
    angles[:, 0::2] = np.sin(angles[:, 0::2])
    angles[:, 1::2] = np.cos(angles[:, 1::2])
    return tf.cast(angles[np.newaxis, :, :], dtype=tf.float32)


# ---------------------------------------------------------------------------
# Custom Keras layer — registered globally so .keras files deserialise cleanly
# ---------------------------------------------------------------------------

@keras.utils.register_keras_serializable(package="itdsts")
class SinusoidalTokenEmbedding(layers.Layer):
    """
    Token embedding + sinusoidal positional encoding.

    Matches the notebook:
        self.token_emb    = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_encoding = get_sinusoidal_encoding(max_len, embed_dim)

    call(x):
        tokens  = self.token_emb(x)
        tokens += self.pos_encoding[:, :seq_len, :]
        return tokens
    """

    def __init__(self, max_len: int, vocab_size: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.max_len      = max_len
        self.vocab_size   = vocab_size
        self.embed_dim    = embed_dim
        self.token_emb    = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_encoding = get_sinusoidal_encoding(max_len, embed_dim)

    def build(self, input_shape):
        self.token_emb.build(input_shape)
        super().build(input_shape)

    def call(self, x):
        seq_len = tf.shape(x)[1]
        tokens  = self.token_emb(x)
        tokens += tf.cast(self.pos_encoding[:, :seq_len, :], dtype=tokens.dtype)
        return tokens

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "max_len":    self.max_len,
            "vocab_size": self.vocab_size,
            "embed_dim":  self.embed_dim,
        })
        return cfg


# Pass as explicit dict too — belt-and-suspenders for all TF/Keras versions
CUSTOM_OBJECTS = {"SinusoidalTokenEmbedding": SinusoidalTokenEmbedding}


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATHS = {
    "data_leakage":    os.path.join(_BASE_DIR, "models", "best_data_leakage.keras"),
    "identity_theft":  os.path.join(_BASE_DIR, "models", "best_identity_theft.keras"),
    "privilege_abuse": os.path.join(_BASE_DIR, "models", "best_privilege_abuse.keras"),
}

_models:       dict = {}
_load_errors:  dict = {}


def load_all_models() -> dict:
    """
    Load all 3 Keras models at startup.
    Missing / corrupt files are logged; the server continues in degraded mode.
    """
    for name, path in MODEL_PATHS.items():
        if not os.path.exists(path):
            msg = f"Model file not found: {path}. Place .keras files in backend/models/."
            logger.error(msg)
            _load_errors[name] = "file_not_found"
            continue
        try:
            logger.info("Loading model '%s' …", name)
            _models[name] = load_model(path, custom_objects=CUSTOM_OBJECTS)
            logger.info("Model '%s' loaded OK.", name)
        except Exception as exc:
            logger.exception("Failed to load model '%s': %s", name, exc)
            _load_errors[name] = str(exc)

    return _models


def get_models() -> dict:
    return _models


def get_load_errors() -> dict:
    return _load_errors
