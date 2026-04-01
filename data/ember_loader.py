"""
EMBER Dataset Loader: Windows PE malware feature vectors.
2,381 features per sample across 100 families.

Download: https://github.com/elastic/ember
Citation: Demetrio et al. 2020
"""

import torch
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class EMBERDataLoader:
    """
    Load and preprocess EMBER dataset for malware classification.
    """

    def __init__(self, data_path: str = "data/ember2018", feature_dim: int = 2381):
        """
        Args:
            data_path: Path to EMBER dataset (where X_train.npy, y_train.npy exist)
            feature_dim: Feature dimension (default 2381 for EMBER)
        """
        self.data_path = Path(data_path)
        self.feature_dim = feature_dim
        self.scaler = None
        self.is_fitted = False

    def load_raw(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load raw EMBER data from disk.

        Expected files:
        - X_train.npy: [n_samples, 2381] numpy array
        - y_train.npy: [n_samples] class labels (0-99)

        Returns:
            (X, y): Features and labels
        """
        X_path = self.data_path / "X_train.npy"
        y_path = self.data_path / "y_train.npy"

        if not X_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"EMBER data not found at {self.data_path}. "
                "Please download from https://github.com/elastic/ember"
            )

        X = np.load(str(X_path))
        y = np.load(str(y_path))

        print(f"Loaded EMBER: {X.shape}, {y.shape}")

        return X, y

    def fit_scaler(self, X: np.ndarray) -> None:
        """
        Fit StandardScaler on training data.
        IMPORTANT: Only fit once on Task 1 data. Never refit on new tasks.

        Args:
            X: Training data [n_samples, feature_dim]
        """
        if self.is_fitted:
            print("Scaler already fitted. Skipping.")
            return

        self.scaler = StandardScaler()
        self.scaler.fit(X)
        self.is_fitted = True
        print(f"Fitted scaler on {X.shape[0]} samples")

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply fitted scaler.

        Args:
            X: Data to transform [n_samples, feature_dim]

        Returns:
            X_transformed: Standardized data
        """
        if not self.is_fitted:
            print("Warning: Scaler not fitted. Applying identity transform.")
            return X

        return self.scaler.transform(X)

    def get_task_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        family_ids: list,
        val_split: float = 0.1,
        test_split: float = 0.1,
        random_state: int = 42,
    ) -> Dict:
        """
        Create train/val/test splits for a task.

        Args:
            X: Full feature matrix [n_total, feature_dim]
            y: Full label vector [n_total]
            family_ids: List of family IDs for this task
            val_split: Validation split ratio
            test_split: Test split ratio
            random_state: Random seed

        Returns:
            Dict with keys: X_train, y_train, X_val, y_val, X_test, y_test (numpy)
        """
        # Filter data for this task's families
        mask = np.isin(y, family_ids)
        X_task = X[mask]
        y_task = y[mask]

        # Stratified split: train/val/test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_task,
            y_task,
            test_size=test_split,
            random_state=random_state,
            stratify=y_task,
        )

        # Further split temp into train/val
        val_size_adjusted = val_split / (1 - test_split)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp,
            y_temp,
            test_size=val_size_adjusted,
            random_state=random_state,
            stratify=y_temp,
        )

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
        }

    def to_tensors(self, data_dict: Dict) -> Dict:
        """
        Convert numpy arrays to PyTorch tensors.

        Args:
            data_dict: Dict with numpy arrays

        Returns:
            Dict with torch tensors
        """
        return {
            key: torch.from_numpy(val).float() if val.dtype in [np.float32, np.float64] else torch.from_numpy(val).long()
            for key, val in data_dict.items()
        }

    def get_family_counts(self, y: np.ndarray) -> Dict[int, int]:
        """
        Get sample count per family.

        Args:
            y: Label vector

        Returns:
            Dict mapping family_id -> count
        """
        unique_families, counts = np.unique(y, return_counts=True)
        return dict(zip(unique_families, counts))
