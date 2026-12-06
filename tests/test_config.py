"""test config loading"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import load_config


def test_load_train_config():
    cfg = load_config(str(Path(__file__).parent.parent / "configs" / "train.yaml"))
    assert cfg.model.image_size == 256
    assert cfg.model.channels == 3
    assert cfg.model.attention_from == 3
    assert cfg.training.num_timesteps == 1000
    # optimizer section must exist (previously missing)
    assert cfg.optimizer.type == "adamw"
    assert len(cfg.optimizer.betas) == 2
    assert cfg.sampling.num_steps > 0
    # Verify training config
    assert cfg.training.num_steps == 50000
    assert cfg.training.batch_size == 4
    # Verify class conditioning
    assert cfg.model.num_classes == 10


def test_load_config_data_path():
    cfg = load_config(str(Path(__file__).parent.parent / "configs" / "train.yaml"))
    assert cfg.training.batch_size > 0
    assert cfg.data.path is not None
