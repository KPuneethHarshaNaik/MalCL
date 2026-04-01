"""
Continual Learning Evaluation Metrics
- Mean Accuracy
- Min Accuracy
- Average Forgetting
- Backward Transfer (BWT)
- Forward Transfer (FWT)
"""

import numpy as np
import torch
from typing import Dict, List


class ContinualLearningMetrics:
    """
    Compute evaluation metrics for continual learning.
    
    R[i][j] = test accuracy on task j after training task i
    """

    def __init__(self):
        """Initialize metric tracker."""
        self.R = []  # Accuracy matrix: [n_tasks, n_tasks]

    def update_matrix(self, task_id: int, accuracies: List[float]) -> None:
        """
        Update accuracy matrix row.

        Args:
            task_id: Task index (0-indexed)
            accuracies: List of accuracies on tasks 0:task_id+1
        """
        # Ensure matrix is large enough
        while len(self.R) <= task_id:
            self.R.append([])

        # Fill row with accuracies, pad with zeros for future tasks
        self.R[task_id] = accuracies + [0.0] * (task_id - len(accuracies) + 1)

    def mean_accuracy(self) -> float:
        """
        Mean Accuracy: Average accuracy across all tasks after final task.
        
        M = 1/N * Σ_j R[N-1, j]
        
        Returns:
            Float value between 0 and 1
        """
        if not self.R:
            return 0.0

        final_accuracies = self.R[-1]  # Last row
        # Exclude padding zeros (tasks not yet trained on)
        valid_accs = [acc for acc in final_accuracies if acc != 0.0]
        
        if not valid_accs:
            return 0.0

        return np.mean(valid_accs)

    def min_accuracy(self) -> float:
        """
        Min Accuracy: Worst-case per-task accuracy after final task.
        Measures robustness to forgetting on hardest task.
        
        m = min_j R[N-1, j]
        
        Returns:
            Float value between 0 and 1
        """
        if not self.R:
            return 0.0

        final_accuracies = self.R[-1]
        valid_accs = [acc for acc in final_accuracies if acc != 0.0]

        if not valid_accs:
            return 0.0

        return np.min(valid_accs)

    def average_forgetting(self) -> float:
        """
        Average Forgetting: How much the model forgets old tasks.
        
        F = 1/N * Σ_j (max_{i≤j} R[i,j] - R[N-1,j])
        
        Measures: peak accuracy on task j minus final accuracy on task j.
        Lower is better. Baseline MalCL: ~27%.
        
        Returns:
            Float value (typically 0-1, can be negative if forward transfer)
        """
        if not self.R:
            return 0.0

        N = len(self.R)
        forgetting_list = []

        for j in range(N):
            # Peak accuracy on task j (max over all i <= j)
            peak_acc = max([self.R[i][j] for i in range(j + 1) if j < len(self.R[i])])
            
            # Final accuracy on task j
            final_acc = self.R[N - 1][j] if j < len(self.R[N - 1]) else 0.0

            forgetting = peak_acc - final_acc
            if final_acc > 0:  # Only count if task was trained
                forgetting_list.append(forgetting)

        if not forgetting_list:
            return 0.0

        return np.mean(forgetting_list)

    def backward_transfer(self) -> float:
        """
        Backward Transfer: How much learning a new task helps/hurts old tasks.
        
        BWT = 1/(N-1) * Σ_{j=1}^{N-1} (R[N-1,j] - R[j,j])
        
        Positive BWT = beneficial learning (helps old tasks)
        Negative BWT = catastrophic forgetting (hurts old tasks)
        Baseline MalCL: negative (catastrophic forgetting)
        
        Returns:
            Float value (typically -1 to 1)
        """
        if len(self.R) < 2:
            return 0.0

        N = len(self.R)
        bwt_list = []

        for j in range(1, N):
            # Accuracy on task j after training only task j
            acc_diag = self.R[j][j] if j < len(self.R[j]) else 0.0
            
            # Accuracy on task j after training all tasks
            acc_final = self.R[N - 1][j] if j < len(self.R[N - 1]) else 0.0

            if acc_diag > 0:  # Only count if task was trained
                bwt_list.append(acc_final - acc_diag)

        if not bwt_list:
            return 0.0

        return np.mean(bwt_list)

    def forward_transfer(self) -> float:
        """
        Forward Transfer: How much learning old tasks helps with new tasks.
        
        FWT = 1/(N-1) * Σ_{j=2}^{N} (R[j-1,j] - R_random[j])
        
        Measures: accuracy on task j after training j-1 tasks (before training j)
        minus random baseline (1 / num_classes_in_j).
        
        Positive FWT = beneficial transfer (old knowledge helps)
        Baseline: 0 (random guessing)
        
        Returns:
            Float value (typically -0.5 to 0.5)
        """
        if len(self.R) < 2:
            return 0.0

        N = len(self.R)
        fwt_list = []

        # For each task j >= 2
        for j in range(1, N):
            # Accuracy on task j after training j-1 tasks (before training j)
            # This is R[j-1, j]
            if j - 1 < len(self.R) and j < len(self.R[j - 1]):
                acc_before_training = self.R[j - 1][j]
            else:
                continue  # Task not yet encountered

            # Random baseline: 1 / number_of_classes_in_task_j
            # Assuming equal class distribution, estimate from trained accuracies
            # For now, assume 5-10 classes per task
            random_baseline = 1.0 / 5.0  # Conservative estimate
            
            # Forward transfer
            fwt = acc_before_training - random_baseline
            fwt_list.append(fwt)

        if not fwt_list:
            return 0.0

        return np.mean(fwt_list)

    def get_summary(self) -> Dict[str, float]:
        """
        Get all metrics in a dictionary.

        Returns:
            Dict with keys: mean_acc, min_acc, avg_forgetting, bwt, fwt
        """
        return {
            "mean_acc": self.mean_accuracy(),
            "min_acc": self.min_accuracy(),
            "avg_forgetting": self.average_forgetting(),
            "bwt": self.backward_transfer(),
            "fwt": self.forward_transfer(),
        }

    def print_matrix(self) -> str:
        """
        Pretty-print accuracy matrix.

        Returns:
            Formatted string representation
        """
        if not self.R:
            return "Accuracy matrix is empty"

        # Format matrix as table
        N = len(self.R)
        header = "Task   | " + " ".join(f"{i:>6}" for i in range(N)) + " |  Mean  Min"

        lines = [header]
        lines.append("-" * len(header))

        for i in range(N):
            row_str = f"After{i:>1} | "
            for j in range(N):
                if j < len(self.R[i]) and self.R[i][j] > 0:
                    row_str += f"{self.R[i][j]:>6.1%}"
                else:
                    row_str += "     —"
            
            # Mean and min for this row
            valid = [self.R[i][j] for j in range(len(self.R[i])) if self.R[i][j] > 0]
            if valid:
                row_mean = np.mean(valid)
                row_min = np.min(valid)
                row_str += f" | {row_mean:>5.1%} {row_min:>5.1%}"

            lines.append(row_str)

        return "\n".join(lines)


def compute_metrics_from_matrix(accuracy_matrix: np.ndarray) -> Dict[str, float]:
    """
    Compute all metrics from a pre-built accuracy matrix.
    
    Args:
        accuracy_matrix: [n_tasks, n_tasks] numpy array
    
    Returns:
        Dict with metrics
    """
    metrics_obj = ContinualLearningMetrics()
    
    for i in range(accuracy_matrix.shape[0]):
        valid_accs = accuracy_matrix[i, :i+1].tolist()
        metrics_obj.update_matrix(i, valid_accs)
    
    return metrics_obj.get_summary()
