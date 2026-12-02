"""Explicit architecture and objective defaults; CLI/YAML use the same schema."""

from dataclasses import dataclass, field, fields


@dataclass
class Network:
    width: int
    layers: int
    heads: int
    ffn: int


@dataclass
class ModelConfig:
    tokenizer: Network = field(default_factory=lambda: Network(128, 2, 4, 256))
    root: Network = field(default_factory=lambda: Network(512, 3, 16, 1024))
    body: Network = field(default_factory=lambda: Network(1024, 8, 16, 1024))
    fps: int = 25
    patch: int = 4
    latent_dim: int = 64
    levels: int = 64
    diffusion_steps: int = 10
    text_dim: int = 4096
    contact_distance: float = 0.03
    contact_speed: float = 0.05
    decoder_representation: str = "joint_fk_v1"
    coordinate_frame: str = "z_up"
    contact_head: str = "raw_mse"

    @property
    def local(self):
        return self.decoder_representation == "joint_local_v2"

    @property
    def encoder_dim(self):
        return 33 if self.local else 385

    @property
    def explicit_dim(self):
        return 74 if self.local else 390

    @property
    def decoded_dim(self):
        return 37 if self.local else 137

    def validate_tokenizer(self, tokenizer_config):
        keys = ("tokenizer", "fps", "patch", "latent_dim", "levels", "contact_distance",
                "contact_speed", "decoder_representation", "coordinate_frame", "contact_head")
        if any(getattr(self, key) != getattr(tokenizer_config, key) for key in keys):
            raise ValueError("Generator and frozen Tokenizer contracts differ")

    @classmethod
    def from_dict(cls, data):
        values = dict(data)
        for key in ("tokenizer", "root", "body"):
            if key in values:
                values[key] = Network(**values[key])
        unknown = values.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown model settings: {sorted(unknown)}")
        result = cls(**values)
        if result.coordinate_frame != "z_up":
            raise ValueError("Only z_up coordinate_frame is supported")
        if result.contact_head not in ("raw_mse", "logit_bce"):
            raise ValueError("Unknown contact_head")
        if result.contact_head == "logit_bce" and not result.local:
            raise ValueError("logit_bce requires joint_local_v2")
        if result.decoder_representation not in ("joint_fk_v1", "joint_local_v2"):
            raise ValueError("Expected joint_fk_v1 or joint_local_v2")
        return result

    @classmethod
    def from_checkpoint(cls, data):
        if data.get("coordinate_frame") != "z_up" or "contact_head" not in data:
            raise ValueError("Checkpoint needs explicit z_up coordinate_frame and contact_head; retrain old weights")
        if data.get("decoder_representation") not in ("joint_fk_v1", "joint_local_v2"):
            raise ValueError("Checkpoint is not joint_fk_v1; retrain the joint-output Tokenizer")
        return cls.from_dict(data)


@dataclass
class LossConfig:
    joint: float = 1.0
    heading: float = 0.0
    joint_seam: float = 0.0
    root_rotation: float = 1.0
    fk_position: float = 0.5
    fk_rotation: float = 0.5
    velocity: float = 0.1
    acceleration: float = 0.01
    velocity_consistency: float = 0.1
    sliding: float = 0.01
    penetration: float = 0.01
    auxiliary_warmup: int = 1000
    joint_velocity: float = 0.1
    anchor_position: float = 0.0
    anchor_rotation: float = 0.0
