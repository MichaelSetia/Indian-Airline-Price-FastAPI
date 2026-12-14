import json
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent/ "Model"

print(MODEL_DIR)

class InvalidErrorInput(ValueError):
     """Error ketika ga sesuai"""
     
class Predictor:
    def __init__(self, model_dir : Path = MODEL_DIR) -> None:
         self.metadata = json.loads((model_dir/"model_metadata.json").read_text())
         self.model = joblib.load(model_dir/"airline_price_model.joblib")
         self.model.named_steps["model"].n_jobs=1
         
    def validate(self,feature: dict) -> None:
        missing = set(self.metadata["feature_cols"])-feature.keys()
        if missing :
            raise InvalidErrorInput(f"Missing Feature {sorted(missing)}")
        
        for name, allowed in self.metadata["categories"].items():
            if feature[name] not in allowed:
                raise InvalidErrorInput(f"Unknown {name}: {feature[name]!r}. Allowed: {allowed}")

        
        for name in ('duration','days_left'):
            low,high = self.metadata[f"{name}_range"]
            if not low<=feature[name] <=high:
                raise InvalidErrorInput(f"{name} must be between {low} and {high}")
        
        if feature['source_city']== feature['destination_city']:
            raise InvalidErrorInput("source_city and destination_city must differ")
    
    def predict(self,features:dict) ->float:
        self.validate(features)
        frame = pd.DataFrame([features],columns=self.metadata['feature_cols'])
        predict = self.model.predict(frame)[0]
        return float(predict)