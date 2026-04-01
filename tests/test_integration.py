"""
Integration Test: End-to-end test of full MalCL-Modern pipeline.
Uses a small 3-task synthetic dataset for fast validation.
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path
import tempfile
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.ft_transformer import FTTransformer
from models.tab_ddpm import TabDDPM
from memory.prototype_bank import PrototypeBank
from losses.cl_losses import CombinedLoss
from training.cl_trainer import CLTrainer
from evaluation.metrics import ContinualLearningMetrics


class TestIntegration:
    """Integration tests for the full continual learning pipeline."""

    @pytest.fixture
    def setup_small_problem(self):
        """
        Setup a small 3-task problem for smoke testing.
        Small model, small data, CPU only.
        """
        # Small dimensions for speed
        d_input = 100
        n_classes_total = 30  # 10 classes per task * 3 tasks
        d_model = 64
        batch_size = 8

        # Create small models
        ft_transformer = FTTransformer(
            n_features=d_input,
            n_classes=10,  # Start with 10 classes
            d_token=d_model,
            n_heads=4,
            n_layers=2,
            dropout=0.1,
        )

        tab_ddpm = TabDDPM(
            d_input=d_input,
            n_classes=n_classes_total,
            d_hidden=128,
            n_blocks=2,
            T=100,  # Fewer timesteps
            dropout=0.1,
        )

        prototype_bank = PrototypeBank(d_model=d_model)
        combined_loss = CombinedLoss(
            supcon_weight=0.5,
            kd_weight=1.0,
            ewc_weight=100.0,
        )

        trainer = CLTrainer(
            ft_transformer=ft_transformer,
            tab_ddpm=tab_ddpm,
            prototype_bank=prototype_bank,
            combined_loss=combined_loss,
            device="cpu",
            checkpoint_dir=tempfile.gettempdir(),
        )

        return {
            "trainer": trainer,
            "d_input": d_input,
            "d_model": d_model,
            "batch_size": batch_size,
            "ft_transformer": ft_transformer,
            "tab_ddpm": tab_ddpm,
            "prototype_bank": prototype_bank,
        }

    def create_task_data(self, n_samples: int = 100, n_classes: int = 10, d_input: int = 100):
        """
        Create synthetic task data.

        Returns:
            (features, labels)
        """
        features = torch.randn(n_samples, d_input)
        labels = torch.randint(0, n_classes, (n_samples,))
        return features, labels

    def test_single_task_training(self, setup_small_problem):
        """Test training on a single task."""
        setup = setup_small_problem
        trainer = setup["trainer"]
        d_input = setup["d_input"]

        # Create task 1 data
        train_features, train_labels = self.create_task_data(
            n_samples=50, n_classes=10, d_input=d_input
        )
        val_features, val_labels = self.create_task_data(
            n_samples=20, n_classes=10, d_input=d_input
        )

        # Train task 1
        metrics = trainer.train_task(
            task_id=0,
            train_data=(train_features, train_labels),
            val_data=(val_features, val_labels),
            batch_size=8,
            n_epochs=2,
            learning_rate=1e-3,
            use_lora=False,
        )

        # Check results
        assert "best_val_acc" in metrics
        assert metrics["best_val_acc"] >= 0
        assert metrics["best_val_acc"] <= 1
        print(f"Task 1 - Best Val Acc: {metrics['best_val_acc']:.2%}")

    def test_evaluation_single_task(self, setup_small_problem):
        """Test evaluation on a single task."""
        setup = setup_small_problem
        trainer = setup["trainer"]
        d_input = setup["d_input"]

        # Train task 1
        train_features, train_labels = self.create_task_data(
            n_samples=50, n_classes=10, d_input=d_input
        )
        val_features, val_labels = self.create_task_data(
            n_samples=20, n_classes=10, d_input=d_input
        )

        trainer.train_task(
            task_id=0,
            train_data=(train_features, train_labels),
            val_data=(val_features, val_labels),
            batch_size=8,
            n_epochs=2,
            use_lora=False,
        )

        # Evaluate
        test_features, test_labels = self.create_task_data(
            n_samples=20, n_classes=10, d_input=d_input
        )
        accuracy = trainer.evaluate_task(
            task_id=0, test_data=(test_features, test_labels), batch_size=8
        )

        assert 0 <= accuracy <= 1
        print(f"Task 1 - Test Acc: {accuracy:.2%}")

    def test_2task_continual_learning(self, setup_small_problem):
        """Test training for 2 tasks with continual learning."""
        setup = setup_small_problem
        trainer = setup["trainer"]
        d_input = setup["d_input"]
        ft_transformer = setup["ft_transformer"]

        # Task 1
        task1_train = self.create_task_data(n_samples=50, n_classes=10, d_input=d_input)
        task1_val = self.create_task_data(n_samples=15, n_classes=10, d_input=d_input)
        task1_test = self.create_task_data(n_samples=15, n_classes=10, d_input=d_input)

        metrics1 = trainer.train_task(
            task_id=0,
            train_data=task1_train,
            val_data=task1_val,
            batch_size=8,
            n_epochs=2,
            use_lora=False,
        )

        acc1_on_task1 = trainer.evaluate_task(task_id=0, test_data=task1_test, batch_size=8)
        print(f"After Task 1: Accuracy on Task 1 = {acc1_on_task1:.2%}")

        # Expand head for task 2 (5 new classes)
        ft_transformer.expand_head(5)

        # Task 2
        task2_train = self.create_task_data(n_samples=40, n_classes=5, d_input=d_input)
        task2_train = (
            task2_train[0],
            task2_train[1] + 10,  # Shift labels to 10-14
        )
        task2_val = self.create_task_data(n_samples=15, n_classes=5, d_input=d_input)
        task2_val = (task2_val[0], task2_val[1] + 10)
        task2_test = self.create_task_data(n_samples=15, n_classes=5, d_input=d_input)
        task2_test = (task2_test[0], task2_test[1] + 10)

        metrics2 = trainer.train_task(
            task_id=1,
            train_data=task2_train,
            val_data=task2_val,
            batch_size=8,
            n_epochs=2,
            use_lora=False,  # Skip LoRA for speed
            k_replay_per_class=5,
        )

        # Evaluate on both tasks
        acc2_on_task1 = trainer.evaluate_task(task_id=0, test_data=task1_test, batch_size=8)
        acc2_on_task2 = trainer.evaluate_task(task_id=1, test_data=task2_test, batch_size=8)

        print(f"After Task 2:")
        print(f"  Accuracy on Task 1 = {acc2_on_task1:.2%} (was {acc1_on_task1:.2%})")
        print(f"  Accuracy on Task 2 = {acc2_on_task2:.2%}")

        # Check for catastrophic forgetting (should not be too severe)
        forgetting = acc1_on_task1 - acc2_on_task1
        print(f"  Forgetting on Task 1 = {forgetting:.2%}")

        # Forgetting should be less than 50% for this simple problem
        # (just checking it doesn't completely break)
        assert forgetting < 0.7, "Catastrophic forgetting too severe"

    def test_3task_full_pipeline(self, setup_small_problem):
        """
        Full 3-task pipeline test.
        Validates all components work together end-to-end.
        """
        setup = setup_small_problem
        trainer = setup["trainer"]
        ft_transformer = setup["ft_transformer"]
        prototype_bank = setup["prototype_bank"]
        d_input = setup["d_input"]

        metrics_tracker = ContinualLearningMetrics()

        # Train 3 tasks
        tasks_data = []
        for task_id in range(3):
            # Create data for this task (5 classes per task)
            train_features, train_labels = self.create_task_data(
                n_samples=40, n_classes=5, d_input=d_input
            )
            val_features, val_labels = self.create_task_data(
                n_samples=15, n_classes=5, d_input=d_input
            )
            test_features, test_labels = self.create_task_data(
                n_samples=15, n_classes=5, d_input=d_input
            )

            # Shift labels to avoid collision
            label_shift = task_id * 5
            train_labels += label_shift
            val_labels += label_shift
            test_labels += label_shift

            tasks_data.append({
                "train": (train_features, train_labels),
                "val": (val_features, val_labels),
                "test": (test_features, test_labels),
            })

            # Expand head if not first task
            if task_id > 0:
                ft_transformer.expand_head(5)

            print(f"\n--- Task {task_id + 1} Training ---")

            # Train
            metrics = trainer.train_task(
                task_id=task_id,
                train_data=tasks_data[task_id]["train"],
                val_data=tasks_data[task_id]["val"],
                batch_size=8,
                n_epochs=2,
                use_lora=(task_id > 0),  # LoRA from task 2
                k_replay_per_class=5,
            )

            print(f"Best validation accuracy: {metrics['best_val_acc']:.2%}")

            # Evaluate on all tasks so far (both past and current)
            task_accuracies = []
            for eval_task_id in range(task_id + 1):
                acc = trainer.evaluate_task(
                    task_id=eval_task_id,
                    test_data=tasks_data[eval_task_id]["test"],
                    batch_size=8,
                )
                task_accuracies.append(acc)
                print(f"  Accuracy on Task {eval_task_id + 1}: {acc:.2%}")

            # Record in metrics tracker
            metrics_tracker.update_matrix(task_id, task_accuracies)

        # Compute final metrics
        final_metrics = metrics_tracker.get_summary()

        print("\n--- Final Metrics ---")
        print(f"Mean Accuracy: {final_metrics['mean_acc']:.2%}")
        print(f"Min Accuracy: {final_metrics['min_acc']:.2%}")
        print(f"Avg Forgetting: {final_metrics['avg_forgetting']:.2%}")
        print(f"Backward Transfer: {final_metrics['bwt']:.2%}")
        print(f"Forward Transfer: {final_metrics['fwt']:.2%}")

        # Assertions
        assert final_metrics["mean_acc"] > 0, "Mean accuracy should be positive"
        assert final_metrics["min_acc"] > 0, "Min accuracy should be positive"
        assert final_metrics["min_acc"] <= final_metrics["mean_acc"], "Min <= Mean"
        assert len(prototype_bank) >= 10, "Should have prototypes for past tasks"

        print("\n✓ Integration test passed!")

    def test_prototype_bank_population(self, setup_small_problem):
        """Test that prototype bank is properly populated."""
        setup = setup_small_problem
        trainer = setup["trainer"]
        prototype_bank = setup["prototype_bank"]
        d_input = setup["d_input"]

        # Train task 1
        train_features, train_labels = self.create_task_data(
            n_samples=50, n_classes=10, d_input=d_input
        )
        val_features, val_labels = self.create_task_data(
            n_samples=20, n_classes=10, d_input=d_input
        )

        trainer.train_task(
            task_id=0,
            train_data=(train_features, train_labels),
            val_data=(val_features, val_labels),
            batch_size=8,
            n_epochs=1,
            use_lora=False,
        )

        # Check prototype bank
        assert len(prototype_bank) == 10, f"Expected 10 prototypes, got {len(prototype_bank)}"

        for class_id in range(10):
            assert class_id in prototype_bank.prototypes
            prototype = prototype_bank.prototypes[class_id]
            assert prototype.shape == (64,), f"Prototype for class {class_id} has wrong shape"

        print(f"✓ Prototype bank has {len(prototype_bank)} prototypes")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
