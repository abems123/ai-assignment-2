from pathlib import Path

import torch

from ers.dl.data_preprocessing import DAY_SECONDS
from ers.dl.model_trainer import ModelTrainer


class DemandPredictor:

    def __init__(self, checkpoint_path: Path, city_graph: dict):
        # Restore the trained model and its incident history size together.
        trainer, config = ModelTrainer.from_checkpoint(checkpoint_path, city_graph=city_graph)
        self.preprocessor = trainer.preprocessor
        self.model = trainer.model
        self.prediction_window = config["prediction_window"]
        self.model.eval()

    def predict(
        self,
        released_incidents: list[dict],
        now: float
    ) -> list[float] | None:

        if now + self.prediction_window > DAY_SECONDS:
            return None

        features = self.preprocessor.build_input(released_incidents, now)

        if features is None:
            return None

        # Forecasting only needs the model's output.
        with torch.no_grad():
            predictions = self.model(features)

        return predictions.tolist()