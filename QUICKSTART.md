# MalCL-Modern Quick Start

## Installation

```bash
cd malcl_modern
pip install -r requirements.txt
```

## Verify Installation

### Run All Tests
```bash
pytest tests/ -v
```

### Run Integration Test (Fast Smoke Test)
```bash
pytest tests/test_integration.py::TestIntegration::test_3task_full_pipeline -v -s
```

Expected output: ✓ Integration test passed!

## Component Overview

### 1. Feature Extractor (FTTransformer)
```python
from models.ft_transformer import FTTransformer

model = FTTransformer(
    n_features=2381,      # EMBER dimension
    n_classes=50,         # Initial classes for Task 1
    d_token=192,          # Embedding dimension
    n_heads=8,            # Attention heads
    n_layers=6,           # Transformer layers
)

# Forward pass
embeddings, logits = model(features)  # [batch, 192], [batch, 50]

# Expand head for new task
model.expand_head(5)  # Add 5 new classes

# Get only embeddings (for replay selection)
embeddings = model.get_embedding(features)  # [batch, 192]
```

### 2. Replay Generator (TabDDPM)
```python
from models.tab_ddpm import TabDDPM

generator = TabDDPM(
    d_input=2381,
    n_classes=100,
    d_hidden=512,
    n_blocks=6,
)

# Generate synthetic samples for a class
samples = generator.sample_ddim(
    class_id=5,
    n_samples=50,
    ddim_steps=50,
    device="cuda"
)  # [50, 2381]
```

### 3. Memory Bank (Prototype Storage)
```python
from memory.prototype_bank import PrototypeBank

bank = PrototypeBank(d_model=192)

# Update with real embeddings from current task
bank.update(class_id=0, embeddings=embeddings)  # [batch, 192]

# Select best synthetic samples
selected_samples, selected_labels = bank.select_replay_samples(
    synthetic_samples=synthetic_feat,        # [n_syn, 2381]
    synthetic_labels=synthetic_class,        # [n_syn]
    synthetic_embeddings=synthetic_emb,      # [n_syn, 192]
    k_per_class=50,
)  # Returns: balanced k samples per class
```

### 4. Loss Functions
```python
from losses.cl_losses import CombinedLoss

loss_fn = CombinedLoss(
    supcon_weight=0.5,
    kd_weight=1.0,
    ewc_weight=400.0,
)

# Compute combined loss
total_loss = loss_fn(
    logits=logits,                      # [batch, n_classes]
    labels=labels,                      # [batch]
    embeddings=embeddings,              # [batch, 192]
    old_logits=old_model_logits,        # [batch, n_old_classes]
    old_logits_mask=mask_old_classes,   # [n_old_classes]
    model=ft_transformer,               # For EWC penalty
)
```

### 5. LoRA Adapters
```python
from training.lora import apply_lora_to_transformer

# Apply LoRA to attention layers (from Task 2 onwards)
apply_lora_to_transformer(model, r=16, alpha=32.0)

# Freeze base weights, train only LoRA
model.freeze_backbone()

# Save task-specific adapters
save_lora_state(model, task_id=2, save_path="checkpoints/lora_task_2.pt")

# Load task adapters for inference
load_lora_state(model, load_path="checkpoints/lora_task_2.pt")
```

### 6. Continual Learning Trainer
```python
from training.cl_trainer import CLTrainer

trainer = CLTrainer(
    ft_transformer=model,
    tab_ddpm=generator,
    prototype_bank=bank,
    combined_loss=loss_fn,
    device="cuda",
)

# Train on task
metrics = trainer.train_task(
    task_id=0,
    train_data=(train_features, train_labels),      # Current task
    val_data=(val_features, val_labels),
    batch_size=256,
    n_epochs=30,
    learning_rate=1e-4,
    use_lora=False,  # Tasks 2+ use True
    k_replay_per_class=50,
)

# Evaluate on any task
accuracy = trainer.evaluate_task(
    task_id=0,
    test_data=(test_features, test_labels),
)
```

### 7. Evaluation Metrics
```python
from evaluation.metrics import ContinualLearningMetrics

metrics = ContinualLearningMetrics()

# After each task, record accuracies
accuracies_after_task_0 = [0.87]  # Only task 0 evaluated
metrics.update_matrix(task_id=0, accuracies=accuracies_after_task_0)

accuracies_after_task_1 = [0.82, 0.79]  # Tasks 0,1 evaluated
metrics.update_matrix(task_id=1, accuracies=accuracies_after_task_1)

# Compute metrics
summary = metrics.get_summary()
print(f"Mean Accuracy: {summary['mean_acc']:.2%}")
print(f"Min Accuracy: {summary['min_acc']:.2%}")
print(f"Avg Forgetting: {summary['avg_forgetting']:.2%}")
print(f"BWT: {summary['bwt']:.2%}")
print(f"FWT: {summary['fwt']:.2%}")

# Pretty print matrix
print(metrics.print_matrix())
```

## Full Training Pipeline (Pseudocode)

```python
from data.task_scheduler import create_giant_class_ordering
from data.ember_loader import EMBERDataLoader
from training.cl_trainer import CLTrainer
from evaluation.metrics import ContinualLearningMetrics

# 1. Load EMBER dataset
loader = EMBERDataLoader(data_path="data/ember2018")
X, y = loader.load_raw()

# 2. Create giant-class task ordering
family_counts = loader.get_family_counts(y)
task_families = create_giant_class_ordering(family_counts, n_tasks=11)

# 3. Initialize models
ft_transformer = FTTransformer(n_features=2381, n_classes=50)
tab_ddpm = TabDDPM(d_input=2381, n_classes=100)
prototype_bank = PrototypeBank(d_model=192)
loss_fn = CombinedLoss()

# 4. Create trainer
trainer = CLTrainer(
    ft_transformer=ft_transformer,
    tab_ddpm=tab_ddpm,
    prototype_bank=prototype_bank,
    combined_loss=loss_fn,
    device="cuda",
)

# 5. Fit scaler on Task 1 (never refit)
task_0_families = task_families[0]
task_0_data = loader.get_task_data(X, y, task_0_families)
loader.fit_scaler(task_0_data["X_train"])

# 6. Training loop
metrics_tracker = ContinualLearningMetrics()

for task_id in range(11):
    families_for_task = task_families[task_id]
    task_data = loader.get_task_data(X, y, families_for_task)
    
    # Transform with Task 1 scaler
    for key in ["X_train", "X_val", "X_test"]:
        task_data[key] = loader.transform(task_data[key])
    
    # Convert to tensors
    task_data = loader.to_tensors(task_data)
    
    # Expand head (except Task 1)
    if task_id > 0:
        ft_transformer.expand_head(5)
    
    # Train
    metrics = trainer.train_task(
        task_id=task_id,
        train_data=(task_data["X_train"], task_data["y_train"]),
        val_data=(task_data["X_val"], task_data["y_val"]),
        use_lora=(task_id > 0),
    )
    
    # Evaluate on all tasks so far
    task_accuracies = []
    for eval_id in range(task_id + 1):
        eval_families = task_families[eval_id]
        eval_data = loader.get_task_data(X, y, eval_families)
        for key in ["X_test"]:
            eval_data[key] = loader.transform(eval_data[key])
        eval_data = loader.to_tensors(eval_data)
        
        acc = trainer.evaluate_task(
            task_id=eval_id,
            test_data=(eval_data["X_test"], eval_data["y_test"]),
        )
        task_accuracies.append(acc)
    
    metrics_tracker.update_matrix(task_id, task_accuracies)
    
    print(f"Task {task_id + 1}: Mean Acc = {np.mean(task_accuracies):.2%}")

# 7. Print final results
print(metrics_tracker.print_matrix())
summary = metrics_tracker.get_summary()
print(f"\nMean Accuracy: {summary['mean_acc']:.2%}")
print(f"Min Accuracy: {summary['min_acc']:.2%}")
print(f"Avg Forgetting: {summary['avg_forgetting']:.2%}")
```

## Configuration

All hyperparameters in `config.yaml`:
```yaml
ft_transformer:
  d_token: 192           # Embedding dimension
  n_heads: 8             # Attention heads
  n_layers: 6            # Transformer layers

tab_ddpm:
  d_hidden: 512          # Hidden dimension
  n_blocks: 6            # Residual blocks
  train_steps_per_task: 10000

lora:
  r: 16                  # LoRA rank
  alpha: 32              # Scaling factor

training:
  lr: 1e-4               # Learning rate
  batch_size: 256        # Batch size
  n_epochs: 30           # Max epochs
  early_stop_patience: 5

losses:
  supcon_weight: 0.5     # SupCon weight
  kd_weight: 1.0         # KD weight
  ewc_weight: 400        # EWC weight
```

## Next Steps

1. Download EMBER dataset:
   ```bash
   python data/ember_loader.py --download
   ```

2. Run integration test (validates all components):
   ```bash
   pytest tests/test_integration.py::TestIntegration::test_3task_full_pipeline -v -s
   ```

3. Implement `main.py` for full 11-task training

4. Compare against baselines

---

## Troubleshooting

**ImportError: No module named 'torch'**
```bash
pip install -r requirements.txt
```

**CUDA out of memory**
- Reduce `batch_size` in config.yaml
- Reduce `d_hidden` for TabDDPM
- Use gradient accumulation

**NaN in loss**
- Check gradient clipping is enabled
- Verify data normalization (fit on Task 1 only)
- Reduce learning rate

**Slow training**
- Reduce `ddim_steps` in TabDDPM (50 is default, try 25)
- Reduce `n_epochs`
- Use smaller models for prototyping

---

**Status**: Ready to run tests and begin 11-task EMBER training! 🚀
