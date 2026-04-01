"""
Continual Learning Trainer: Main training orchestration.
Integrates FT-Transformer, TabDDPM, PrototypeBank, LoRA, EWC, and Loss functions.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
from typing import Dict, Tuple, Optional, List
import os

from models.ft_transformer import FTTransformer
from models.tab_ddpm import TabDDPM
from memory.prototype_bank import PrototypeBank
from losses.cl_losses import CombinedLoss
from training.lora import apply_lora_to_transformer, save_lora_state, load_lora_state


class CLTrainer:
    """
    Continual Learning Trainer for malware classification.
    Handles task-by-task training with replay, EWC, and LoRA.
    """

    def __init__(
        self,
        ft_transformer: FTTransformer,
        tab_ddpm: TabDDPM,
        prototype_bank: PrototypeBank,
        combined_loss: CombinedLoss,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        checkpoint_dir: str = "checkpoints",
    ):
        """
        Args:
            ft_transformer: Feature extractor model
            tab_ddpm: Replay generator model
            prototype_bank: Prototype memory bank
            combined_loss: Combined loss function
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
        """
        self.ft_transformer = ft_transformer.to(device)
        self.tab_ddpm = tab_ddpm.to(device)
        self.prototype_bank = prototype_bank
        self.combined_loss = combined_loss.to(device)
        self.device = device
        self.checkpoint_dir = checkpoint_dir

        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Training state
        self.current_task = 0
        self.prev_ft_transformer = None
        self.task_ddpm_models = {}  # Save copy per task

    def prepare_replay_data(
        self,
        current_task_data: Tuple[torch.Tensor, torch.Tensor],
        k_per_class: int = 50,
        num_past_tasks: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate and select replay samples from past tasks.

        Args:
            current_task_data: (features, labels) for current task
            k_per_class: Samples to generate per past class
            num_past_tasks: Number of past tasks to replay from

        Returns:
            (replay_features, replay_labels)
        """
        if num_past_tasks == 0:
            return None, None

        all_replay_features = []
        all_replay_labels = []

        # Generate samples for each past class
        with torch.no_grad():
            for class_id in range(num_past_tasks * 5):  # Assume 5 classes per task
                if class_id not in self.prototype_bank.prototypes:
                    continue

                # Generate k_per_class samples
                synthetic_samples = self.tab_ddpm.sample_ddim(
                    class_id=class_id,
                    n_samples=k_per_class * 2,  # Generate extra for selection
                    ddim_steps=50,
                    device=self.device,
                )

                # Get embeddings for selection
                synthetic_samples_cpu = synthetic_samples.cpu()
                synthetic_embeddings, _ = self.ft_transformer(synthetic_samples_cpu)
                synthetic_embeddings = synthetic_embeddings.detach()

                # Select best samples using Mahalanobis distance
                selected_samples, selected_labels = self.prototype_bank.select_replay_samples(
                    synthetic_samples_cpu,
                    torch.full((k_per_class * 2,), class_id, dtype=torch.long),
                    synthetic_embeddings,
                    k_per_class=k_per_class,
                )

                all_replay_features.append(selected_samples)
                all_replay_labels.append(selected_labels)

        if all_replay_features:
            replay_features = torch.cat(all_replay_features, dim=0)
            replay_labels = torch.cat(all_replay_labels, dim=0)
            return replay_features, replay_labels

        return None, None

    def compute_class_weights(self, labels: torch.Tensor, scheme: str = "inverse_sqrt") -> torch.Tensor:
        """
        Compute class weights to handle imbalanced data.

        Args:
            labels: [batch_size] class labels
            scheme: "inverse", "inverse_sqrt", or "none"

        Returns:
            weights: [batch_size] per-sample weights
        """
        if scheme == "none":
            return torch.ones(labels.shape[0])

        unique_classes, counts = torch.unique(labels, return_counts=True)
        class_weights = torch.zeros(labels.max().item() + 1)

        if scheme == "inverse":
            class_weights[unique_classes] = 1.0 / counts.float()
        elif scheme == "inverse_sqrt":
            class_weights[unique_classes] = 1.0 / torch.sqrt(counts.float())

        sample_weights = class_weights[labels]
        sample_weights = sample_weights / sample_weights.mean()  # Normalize to mean 1

        return sample_weights

    def train_task(
        self,
        task_id: int,
        train_data: Tuple[torch.Tensor, torch.Tensor],
        val_data: Tuple[torch.Tensor, torch.Tensor],
        batch_size: int = 256,
        n_epochs: int = 30,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        early_stop_patience: int = 5,
        use_lora: bool = False,
        k_replay_per_class: int = 50,
    ) -> Dict:
        """
        Train for one task with replay, LoRA, and EWC.

        Args:
            task_id: Task identifier
            train_data: (features, labels) for current task
            val_data: (features, labels) for validation
            batch_size: Training batch size
            n_epochs: Max number of epochs
            learning_rate: Learning rate
            weight_decay: L2 regularization
            early_stop_patience: Epochs to wait before stopping
            use_lora: Apply LoRA adapters
            k_replay_per_class: Replay samples per class

        Returns:
            metrics: Dict with training results
        """
        self.current_task = task_id
        train_features, train_labels = train_data
        val_features, val_labels = val_data

        # Apply LoRA if not first task
        if use_lora and task_id > 0:
            apply_lora_to_transformer(self.ft_transformer, r=16, alpha=32.0)
            self.ft_transformer.freeze_backbone()
        elif task_id == 0:
            # First task: train full model
            self.ft_transformer.unfreeze_backbone()

        # Prepare replay data
        replay_features, replay_labels = self.prepare_replay_data(
            train_data,
            k_per_class=k_replay_per_class,
            num_past_tasks=task_id,
        )

        # Combine current task + replay
        if replay_features is not None:
            all_train_features = torch.cat([train_features, replay_features], dim=0)
            all_train_labels = torch.cat([train_labels, replay_labels], dim=0)
        else:
            all_train_features = train_features
            all_train_labels = train_labels

        # Create data loader with class weights
        class_weights = self.compute_class_weights(all_train_labels, scheme="inverse_sqrt")
        dataset = TensorDataset(all_train_features, all_train_labels, class_weights)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Validation loader
        val_features_idx = torch.arange(len(val_features))
        val_dataset = TensorDataset(val_features, val_labels, torch.ones(len(val_labels)))
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Optimizer with cosine annealing
        trainable_params = filter(lambda p: p.requires_grad, self.ft_transformer.parameters())
        optimizer = optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

        # Training loop
        best_val_acc = 0
        patience_counter = 0
        metrics = {
            "task_id": task_id,
            "train_losses": [],
            "val_accs": [],
            "best_val_acc": 0,
        }

        for epoch in range(n_epochs):
            # Training
            self.ft_transformer.train()
            train_loss_sum = 0
            n_samples = 0

            pbar = tqdm(train_loader, desc=f"Task {task_id}, Epoch {epoch + 1}/{n_epochs}")
            for batch_idx, (features, labels, sample_weights) in enumerate(pbar):
                features = features.to(self.device)
                labels = labels.to(self.device)
                sample_weights = sample_weights.to(self.device)

                # Forward pass
                embeddings, logits = self.ft_transformer(features)

                # Compute loss
                loss = self.combined_loss(
                    logits=logits,
                    labels=labels,
                    embeddings=embeddings,
                    model=self.ft_transformer,
                )

                # Apply sample weights
                loss = loss * sample_weights.mean()

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.ft_transformer.parameters(), 1.0)
                optimizer.step()

                # Track
                train_loss_sum += loss.item() * features.shape[0]
                n_samples += features.shape[0]
                pbar.set_postfix({"loss": loss.item()})

            # Validation
            self.ft_transformer.eval()
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for features, labels, _ in val_loader:
                    features = features.to(self.device)
                    labels = labels.to(self.device)

                    embeddings, logits = self.ft_transformer(features)
                    preds = logits.argmax(dim=1)

                    val_correct += (preds == labels).sum().item()
                    val_total += labels.shape[0]

            val_acc = val_correct / val_total
            metrics["train_losses"].append(train_loss_sum / n_samples)
            metrics["val_accs"].append(val_acc)

            print(f"Epoch {epoch + 1}: Train Loss = {train_loss_sum / n_samples:.4f}, Val Acc = {val_acc:.4f}")

            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

            scheduler.step()

        metrics["best_val_acc"] = best_val_acc

        # Update prototype bank with current task data
        self.ft_transformer.eval()
        with torch.no_grad():
            train_features_device = train_features.to(self.device)
            embeddings, _ = self.ft_transformer(train_features_device)

            for class_id in torch.unique(train_labels):
                mask = train_labels == class_id
                class_embeddings = embeddings[mask]
                self.prototype_bank.update(class_id.item(), class_embeddings)

        # Save checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, f"task_{task_id}.pt")
        torch.save(self.ft_transformer.state_dict(), checkpoint_path)

        return metrics

    def evaluate_task(
        self, task_id: int, test_data: Tuple[torch.Tensor, torch.Tensor], batch_size: int = 256
    ) -> float:
        """
        Evaluate accuracy on a specific task.

        Args:
            task_id: Task identifier
            test_data: (features, labels) for evaluation
            batch_size: Batch size for evaluation

        Returns:
            accuracy: Float value between 0 and 1
        """
        test_features, test_labels = test_data
        test_dataset = TensorDataset(test_features, test_labels)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        self.ft_transformer.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for features, labels in test_loader:
                features = features.to(self.device)
                labels = labels.to(self.device)

                embeddings, logits = self.ft_transformer(features)
                preds = logits.argmax(dim=1)

                correct += (preds == labels).sum().item()
                total += labels.shape[0]

        accuracy = correct / total
        return accuracy
