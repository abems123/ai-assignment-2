from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from ers.dl.data_preprocessing import DISTRICT_COUNT, INPUT_SIZE, DataPreprocessor
from ers.dl.model import DemandModel
from ers.dl.training import train_model
from ers.dl.validation import read_validation_days, validate_model


class ModelTrainer:
    def __init__(self, model: DemandModel, preprocessor: DataPreprocessor):
        self.model = model
        self.preprocessor = preprocessor
        self.loss_function = nn.MSELoss()
        self.checkpoint_metadata: dict = {}

    @property
    def checkpoint_training_scenarios(self) -> frozenset[str]:
        return frozenset(self.checkpoint_metadata.get("training_scenarios", ()))

    @property
    def checkpoint_training_mse(self) -> float | None:
        return self.checkpoint_metadata.get("final_training_mse")

    @classmethod
    def from_checkpoint(cls, path: Path,
                        preprocessor: DataPreprocessor | None = None, *,
                        city_graph: dict | None = None) -> tuple["ModelTrainer", dict]:
        """Restore the trained model and return its saved configuration."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        # Older checkpoints left the default model sizes implicit.
        input_size = config.setdefault("input_size", INPUT_SIZE)
        config.setdefault("output_size", DISTRICT_COUNT)
        if preprocessor is None:
            if city_graph is None:
                raise ValueError("Provide a city graph or an existing data preprocessor.")
            preprocessor = DataPreprocessor(city_graph, history_size=input_size // 2)

        model = DemandModel(hidden_size=config["hidden_size"], input_size=input_size)
        model.load_state_dict(checkpoint["model_state_dict"])
        trainer = cls(model, preprocessor)
        trainer.checkpoint_metadata = {key: value for key, value in checkpoint.items()
                                       if key != "model_state_dict"}
        return trainer, config

    def prepare_data(self, incident_days: Iterable[Iterable[dict]],
                     prediction_window: float) -> tuple[torch.Tensor, torch.Tensor]:
        return self.preprocessor.build_dataset(incident_days, prediction_window)

    def prepare_validation_data(self, scenarios_dir: Path,
                                prediction_window: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Build validation tensors from the held-out days listed in splits.csv."""
        incident_days = read_validation_days(scenarios_dir, self.checkpoint_training_scenarios)
        return self.prepare_data(incident_days, prediction_window)

    def train(self, X_train: torch.Tensor, y_train: torch.Tensor, epochs: int = 10, *,
              learning_rate: float = 0.001, batch_size: int = 32, seed: int = 42,
              verbose: bool = True) -> None:
        train_model(
            self.model, self.loss_function, X_train, y_train, epochs=epochs,
            learning_rate=learning_rate, batch_size=batch_size, seed=seed, verbose=verbose,
        )

    def validate(self, X_val: torch.Tensor, y_val: torch.Tensor) -> tuple[float, float]:
        """Return the mean squared and mean absolute errors on prepared examples."""
        return validate_model(self.model, self.loss_function, X_val, y_val)

    def save_model(self, path: Path, metadata: dict) -> None:
        """Save the model weights and run metadata as one checkpoint."""
        checkpoint = {**metadata, "model_state_dict": self.model.state_dict()}
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary_checkpoint = Path(directory) / path.name
            torch.save(checkpoint, temporary_checkpoint)
            temporary_checkpoint.replace(path)
