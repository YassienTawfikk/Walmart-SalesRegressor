import argparse
import sys
import pandas as pd
from pathlib import Path

# Add project root to sys.path to allow imports from retail_regressor
# This allows running the script from anywhere as long as the project structure is maintained
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from retail_regressor.data import (
    download_dataset, load_dataset, add_date_features, merge_datasets,
    reorder_data_frame, split_data, save_data
)
from retail_regressor.model import return_rf_model, save_model
from retail_regressor.paths import raw_data_dir, processed_data_dir, curated_data_dir

class TrainingCLI:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Smart Retail Regressor Training CLI")
        self._setup_arguments()

    def _setup_arguments(self):
        # Command
        self.parser.add_argument('command', choices=['fit'], help="Action to perform")

        # Data arguments
        self.parser.add_argument('--data.split_date', type=str, default="2012-04-13", help="Date to split train/validation")

        # Model arguments (Random Forest)
        self.parser.add_argument('--model.max_depth', type=int, default=21, help="Max depth of the tree")
        self.parser.add_argument('--model.n_estimators', type=int, default=212, help="Number of trees in the forest")
        self.parser.add_argument('--model.random_state', type=int, default=42, help="Random state for reproducibility")
        self.parser.add_argument('--model.max_features', type=float, default=1.0, help="Max features to consider")
        self.parser.add_argument('--model.min_samples_leaf', type=int, default=1, help="Min samples per leaf")
        self.parser.add_argument('--model.min_samples_split', type=int, default=5, help="Min samples to split")
        self.parser.add_argument('--model.max_samples', type=float, default=0.7504873126518792, help="Max samples for bootstrap")
        
        # Trainer/Hardware arguments (placeholder for compatibility/future use)
        self.parser.add_argument('--trainer.accelerator', type=str, default='cpu', help="Accelerator (cpu/gpu)")

    def run(self):
        args = self.parser.parse_args()
        
        if args.command == 'fit':
            self.fit(args)

    def fit(self, args):
        print("🚀 Starting Training Pipeline...")

        # 1. Download Data
        print(f"⬇️ Checking/Downloading Data...")
        download_dataset()

        # 2. Load Raw Datasets
        print(f"📂 Loading Raw Datasets...")
        raw_train_df = load_dataset(raw_data_dir / "train.csv")
        raw_store_df = load_dataset(raw_data_dir / "stores.csv")

        # 3. Process Data
        print(f"⚙️ Processing Data...")
        processed_data_df = add_date_features(raw_train_df)
        processed_data_df = merge_datasets(processed_data_df, raw_store_df, on="Store")
        processed_data_df = pd.get_dummies(processed_data_df, columns=["Type"], prefix="Type")
        processed_data_df = reorder_data_frame(processed_data_df)

        # 4. Split Data
        print(f"✂️ Splitting Data (Split Date: {args.data_split_date})...")
        train_df, test_df = split_data(processed_data_df, onDate=args.data_split_date)

        # 5. Save Processed Data
        print(f"💾 Saving Processed Data...")
        # Ensure directories exist
        processed_data_dir.mkdir(parents=True, exist_ok=True)
        curated_data_dir.mkdir(parents=True, exist_ok=True)
        
        save_data(processed_data_df, processed_data_dir / "processed_data.csv")
        save_data(train_df, curated_data_dir / "train.csv")
        save_data(test_df, curated_data_dir / "test.csv")

        # 6. Train Model
        print(f"🧠 Training Model (n_estimators={args.model_n_estimators}, max_depth={args.model_max_depth})...")
        
        features = train_df.drop(columns=["Weekly_Sales"])
        labels = train_df["Weekly_Sales"]

        # Instantiate model with CLI args
        # Note: argparse converts '--model.max_depth' to 'model_max_depth'
        rf_model = return_rf_model(
            max_depth=args.model_max_depth,
            n_estimators=args.model_n_estimators,
            random_state=args.model_random_state,
            max_features=args.model_max_features,
            min_samples_leaf=args.model_min_samples_leaf,
            min_samples_split=args.model_min_samples_split,
            max_samples=args.model_max_samples,
            n_jobs=-1 # Always use all cores
        )
        
        rf_model.fit(features, labels)

        # 7. Save Model
        save_model(rf_model)
        print("✅ Training Complete.")

if __name__ == "__main__":
    cli = TrainingCLI()
    cli.run()
