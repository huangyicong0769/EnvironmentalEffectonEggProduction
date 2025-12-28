# Environmental Effect on Egg Production

A course task for *System and Management Engineering*.

## Dataset

[Environmental Effect on Egg Production](https://www.kaggle.com/datasets/faysal1998/environmental-effect-on-egg-production) by **Md Anowar Hossen Faysal** in Kaggle.

## Installation

Make sure you have installed uv.
```python
pip install uv
```

Clone and cd to directory.
```bash
git clone https://github.com/huangyicong0769/EnvironmentalEffectonEggProduction.git
cd EnvironmentalEffectonEggProduction
```

Install required packages.
```bash
uv sync
```

## Usage

First, download the dataset.
```bash
uv run getData.py
```
Or just go to Kaggle and download the dataset manually.

Then, run feature engineering.
```bash
uv run ./feature.py -f ./Egg_Production.csv -o ./results/ --annot
```

run cov.py to visualize correlation matrix.
```bash
uv run ./cov.py -f ./results/Egg_Production_process.csv -o ./results/Egg_Productivity/ --annot
uv run ./cov.py -f ./results/Egg_Production_process.csv -o ./results/Egg_Production_per_chicken/ --annot --normalize zscore
```

run analysis.py for MLR and PLS regression.
```bash
uv run analysis.py -f ./results/Egg_Production_process.csv -y Egg_productivity -x Amount_of_chicken,Amount_of_Feeding,Ammonia,Temperature,Humidity,Light_Intensity,Noise,Temperature_deviation,Humidity_deviation,Light_Intensity_deviation -o results/Egg_Productivity/ --plot
uv run analysis.py -f ./results/Egg_Production_process.csv -y Egg_production_per_chicken -x Amount_of_chicken,Amount_of_Feeding,Ammonia,Temperature,Humidity,Light_Intensity,Noise,Temperature_deviation,Humidity_deviation,Light_Intensity_deviation -o results/Egg_Production_per_chicken/ --plot
```

run mlp.py for MLP regression.
```bash
uv run mlp.py -f ./results/Egg_Production_process.csv -y Egg_productivity -x Amount_of_chicken,Amount_of_Feeding,Ammonia,Temperature,Humidity,Light_Intensity,Noise -o ./results/Egg_Productivity/ --plot --max_iter=10000 --hidden_layers=49,7
uv run mlp.py -f ./results/Egg_Production_process.csv -y Egg_production_per_chicken -x Amount_of_chicken,Amount_of_Feeding,Ammonia,Temperature_deviation,Humidity_deviation,Light_Intensity_deviation,Noise -o ./results/Egg_Production_per_chicken/ --plot --max_iter=10000 --hidden_layers=49,7
```

run transformer_regressor.py for Transformer regression.
```bash
uv run transformer_regressor.py -f ./results/Egg_Production_process.csv -y Egg_productivity -x Amount_of_chicken,Amount_of_Feeding,Ammonia,Temperature,Humidity,Light_Intensity,Noise -o results/Egg_Productivity/ --plot --device 0
uv run transformer_regressor.py -f ./results/Egg_Production_process.csv -y Egg_production_per_chicken -x Amount_of_chicken,Amount_of_Feeding,Ammonia,Temperature,Humidity,Light_Intensity,Noise -o ./results/Egg_Production_per_chicken/ --plot --device 0 --verbose
```

run feature_contribution.py for feature contribution analysis.
```bash
uv run ./feature_contributions.py --model mlr --pred-file ./results/Egg_Production_per_chicken/mlr_predictions.csv --out-dir ./results/Egg_Production_per_chicken/ --features-file ./results/Egg_Production_process_normalized_zscore.csv
uv run ./feature_contributions.py --model pls --pred-file ./results/Egg_Production_per_chicken/pls_n5_predictions.csv --out-dir ./results/Egg_Production_per_chicken/ --features-file ./results/Egg_Production_process_normalized_zscore.csv 
uv run ./feature_contributions.py --model mlp --pred-file ./results/Egg_Production_per_chicken/mlp_predictions.csv --out-dir ./results/Egg_Production_per_chicken/ --features-file ./results/Egg_Production_process_normalized_zscore.csv
uv run ./feature_contributions.py --model transformer --pred-file ./results/Egg_Production_per_chicken/transformer_predictions.csv --out-dir ./results/Egg_Production_per_chicken/ --features-file ./results/Egg_Production_process_normalized_zscore.csv
```

grid_search_mlp.py and grid_search_transformer.py are used for hyperparameter tuning.