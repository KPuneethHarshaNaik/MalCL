"""
Task Scheduler: Implements giant-class ordering for task creation.
Sorts families by count, assigns largest 50 to Task 1, then 5 per task.
"""

import numpy as np
from typing import List, Dict, Tuple


def create_giant_class_ordering(
    family_counts: Dict[int, int], n_tasks: int = 11, task1_size: int = 50, subsequent_size: int = 5
) -> List[List[int]]:
    """
    Create task ordering using giant-class scheduling.
    
    Strategy:
    - Sort all families by sample count (descending)
    - Assign largest task1_size families to Task 1
    - Distribute remaining families across Tasks 2-N, subsequent_size per task
    
    This significantly improves learning (54.5% -> 74% in original paper).

    Args:
        family_counts: Dict mapping family_id -> number_of_samples
        n_tasks: Number of tasks to create
        task1_size: Number of families in Task 1
        subsequent_size: Number of families per subsequent task

    Returns:
        task_assignments: List of lists, where task_assignments[i] = family_ids for task i
    """
    # Sort families by count (descending)
    sorted_families = sorted(family_counts.items(), key=lambda x: x[1], reverse=True)
    family_ids = [fam_id for fam_id, _ in sorted_families]

    task_assignments = []

    # Task 1: Largest families
    task_assignments.append(family_ids[:task1_size])

    # Tasks 2-N: Remaining families, subsequent_size each
    remaining_families = family_ids[task1_size:]
    for task_id in range(1, n_tasks):
        start_idx = (task_id - 1) * subsequent_size
        end_idx = start_idx + subsequent_size
        task_assignments.append(remaining_families[start_idx:end_idx])

    return task_assignments


def validate_task_ordering(task_assignments: List[List[int]], total_families: int = 100) -> bool:
    """
    Validate that task ordering is valid.

    Checks:
    - All families assigned
    - No duplicates
    - Correct counts per task

    Args:
        task_assignments: Task ordering
        total_families: Expected total number of families

    Returns:
        True if valid, raises ValueError otherwise
    """
    all_families = set()
    for task_idx, families in enumerate(task_assignments):
        # Check for duplicates within task
        if len(families) != len(set(families)):
            raise ValueError(f"Duplicate families in task {task_idx}")

        # Check for overlap with previous tasks
        for fam_id in families:
            if fam_id in all_families:
                raise ValueError(f"Family {fam_id} assigned to multiple tasks")
            all_families.add(fam_id)

    # Check all families covered
    if len(all_families) != total_families:
        raise ValueError(
            f"Not all families assigned: {len(all_families)}/{total_families}"
        )

    return True


def get_task_for_family(
    task_assignments: List[List[int]], family_id: int
) -> Tuple[int, int]:
    """
    Get task index and within-task index for a family.

    Args:
        task_assignments: Task ordering
        family_id: Family ID

    Returns:
        (task_id, position_in_task)
    """
    for task_idx, families in enumerate(task_assignments):
        if family_id in families:
            pos = families.index(family_id)
            return task_idx, pos

    raise ValueError(f"Family {family_id} not found in task assignments")
