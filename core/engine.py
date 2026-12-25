"""Task graph, normalized observations, state evaluation, and next-step output."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ObservationStatus(str, Enum):
    OBSERVED = "observed"
    UNCERTAIN = "uncertain"
    MISSING = "missing"


class TaskStatus(str, Enum):
    PENDING = "pending"
    AVAILABLE = "available"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    INVALIDATED = "invalidated"


@dataclass(frozen=True)
class Observation:
    id: str
    state: str = "unknown"
    status: ObservationStatus = ObservationStatus.OBSERVED
    confidence: float = 1.0
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PerceptionSnapshot:
    snapshot_id: str
    components: dict[str, Observation]
    regions: dict[str, Observation]


@dataclass(frozen=True)
class Condition:
    subject_type: str
    subject_id: str
    expected: str
    field: str = "state"
    min_confidence: float = 0.65


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    instruction: str
    target_component_ids: tuple[str, ...]
    target_region_ids: tuple[str, ...]
    dependencies: tuple[str, ...] = ()
    preconditions: tuple[Condition, ...] = ()
    completion_conditions: tuple[Condition, ...] = ()
    priority: int = 100
    region_group_id: str | None = None
    install_all_detected: bool = False


@dataclass(frozen=True)
class TaskState:
    task_id: str
    status: TaskStatus
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Instruction:
    operation_id: str | None
    title: str | None
    instruction: str
    target_component_ids: tuple[str, ...] = ()
    target_region_ids: tuple[str, ...] = ()
    visualization_boxes: dict[str, list[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class EngineOutput:
    snapshot_id: str
    task_states: dict[str, TaskState]
    selected_operation: Instruction
    available_operation_ids: tuple[str, ...]
    warnings: tuple[str, ...]


def _condition(
    subject_type: str, subject_id: str, expected: str, field: str = "state"
) -> Condition:
    return Condition(
        subject_type=subject_type, subject_id=subject_id, expected=expected, field=field
    )


def build_task_graph() -> "TaskGraph":
    """Starter order: CPU, RAM, storage, then GPU; revise for the final procedure."""
    specs = (
        ("install_cpu", "Install the CPU", "cpu", "cpu_socket",
         "Align the CPU with its detected socket and place it without force.", False),
        ("install_ram", "Install RAM", "ram", "ram_slot",
         "Align the RAM notch with the selected empty slot and press evenly until latched.", True),
        ("install_storage", "Install storage", "storage", "storage_slot",
         "Install and secure the storage device in the detected storage region.", False),
        ("install_gpu", "Install the GPU", "gpu", "gpu_pcie_slot",
         "Align the GPU with the detected PCIe slot and seat it evenly.", False),
    )
    tasks: list[Task] = []
    previous: str | None = None
    for task_id, title, component, region, instruction, install_all in specs:
        completion = (
            (_condition("component", component, "complete", "assembly_state"),)
            if install_all else (_condition("component", component, "installed"),)
        )
        tasks.append(Task(
            id=task_id,
            title=title,
            instruction=instruction,
            target_component_ids=(component,),
            target_region_ids=(region,),
            dependencies=(previous,) if previous else (),
            completion_conditions=completion,
            priority=len(tasks) * 10,
            region_group_id=region,
            install_all_detected=install_all,
        ))
        previous = task_id
    return TaskGraph(tasks)


class TaskGraph:
    """Validated directed acyclic graph of task dependencies."""

    def __init__(self, tasks: list[Task]):
        self.tasks: dict[str, Task] = {}
        for task in tasks:
            if task.id in self.tasks:
                raise ValueError(f"Duplicate task ID: {task.id}")
            self.tasks[task.id] = task
        for task in tasks:
            for dependency in task.dependencies:
                if dependency not in self.tasks:
                    raise ValueError(f"Unknown dependency {dependency!r} in task {task.id!r}.")
        self._ordered_ids = self._topological_order()

    def _topological_order(self) -> list[str]:
        remaining = {task_id: set(task.dependencies) for task_id, task in self.tasks.items()}
        ordered: list[str] = []
        while remaining:
            ready = sorted(task_id for task_id, deps in remaining.items() if not deps)
            if not ready:
                raise ValueError("Task dependencies must be acyclic.")
            for task_id in ready:
                ordered.append(task_id)
                del remaining[task_id]
            for deps in remaining.values():
                deps.difference_update(ready)
        return ordered

    def ordered_ids(self) -> tuple[str, ...]:
        return tuple(self._ordered_ids)


class StateEngine:
    """Re-evaluate task state from each normalized vision snapshot."""

    def __init__(self, graph: TaskGraph | None = None):
        self.graph = graph or build_task_graph()
        self.reset_history()

    def reset_history(self) -> None:
        """Clear temporal task state when starting a new assembly session."""
        self._previous_statuses = {task_id: TaskStatus.PENDING for task_id in self.graph.tasks}

    @staticmethod
    def _confident(subject: Observation, minimum: float = 0.65) -> bool:
        threshold = subject.attributes.get("state_min_confidence", minimum)
        return subject.status == ObservationStatus.OBSERVED and subject.confidence >= threshold

    def _target_regions(self, snapshot: PerceptionSnapshot, task: Task) -> list[Observation]:
        if task.region_group_id:
            candidates = [region for region in snapshot.regions.values()
                          if region.attributes.get("region_group") == task.region_group_id]
        else:
            candidates = [snapshot.regions[region_id] for region_id in task.target_region_ids
                          if region_id in snapshot.regions]
        return [region for region in candidates if region.state == "empty" and self._confident(region)]

    @staticmethod
    def _subject(snapshot: PerceptionSnapshot, condition: Condition) -> Observation | None:
        collection = snapshot.components if condition.subject_type == "component" else snapshot.regions
        return collection.get(condition.subject_id)

    def _check(self, snapshot: PerceptionSnapshot, condition: Condition) -> tuple[bool, str | None]:
        subject = self._subject(snapshot, condition)
        if subject is None:
            return False, f"{condition.subject_type} {condition.subject_id!r} was not detected."
        if not self._confident(subject, condition.min_confidence):
            return False, f"Observation for {condition.subject_id!r} is uncertain."
        actual = subject.state if condition.field == "state" else subject.attributes.get(condition.field)
        if actual != condition.expected:
            return False, f"{condition.subject_id}.{condition.field} is {actual!r}; expected {condition.expected!r}."
        return True, None

    def evaluate(self, snapshot: PerceptionSnapshot) -> EngineOutput:
        states: dict[str, TaskState] = {}
        for task_id in self.graph.ordered_ids():
            task = self.graph.tasks[task_id]
            checks = [self._check(snapshot, condition) for condition in task.completion_conditions]
            completed = bool(task.completion_conditions) and all(ok for ok, _ in checks)
            if completed:
                states[task_id] = TaskState(task_id, TaskStatus.COMPLETED)
                continue

            failed_deps = [dep for dep in task.dependencies
                           if states[dep].status in (TaskStatus.BLOCKED, TaskStatus.INVALIDATED)]
            incomplete_deps = [dep for dep in task.dependencies
                               if states[dep].status != TaskStatus.COMPLETED]
            if failed_deps:
                states[task_id] = TaskState(
                    task_id, TaskStatus.BLOCKED,
                    ("Prerequisite needs attention: " + ", ".join(failed_deps),),
                )
                continue
            if incomplete_deps:
                states[task_id] = TaskState(
                    task_id, TaskStatus.PENDING,
                    ("Waiting for: " + ", ".join(incomplete_deps),),
                )
                continue

            target_reasons: list[str] = []
            target_regions: list[Observation] = []
            for component_id in task.target_component_ids:
                component = snapshot.components.get(component_id)
                if component is None:
                    target_reasons.append(f"Target component {component_id!r} was not detected.")
                elif component.status == ObservationStatus.MISSING:
                    target_reasons.append(f"Target component {component_id!r} is missing.")
                elif not self._confident(component):
                    target_reasons.append(f"Target component {component_id!r} is uncertain.")

            if task.region_group_id or task.target_region_ids:
                target_regions = self._target_regions(snapshot, task)
                if task.region_group_id:
                    if not target_regions:
                        target_reasons.append(f"No confident empty {task.region_group_id} was detected.")
                else:
                    usable_ids = {region.id for region in target_regions}
                    for region_id in task.target_region_ids:
                        if region_id not in usable_ids:
                            target_reasons.append(f"Target region {region_id!r} is not confidently empty.")

            if task.install_all_detected and task.target_component_ids:
                component = snapshot.components.get(task.target_component_ids[0])
                detached_count = component.attributes.get("detached_count", 0) if component else 0
                installed_count = component.attributes.get("installed_count", 0) if component else 0
                if detached_count == 0 and installed_count == 0:
                    target_reasons.append("No detached RAM module is currently detected.")
                elif detached_count > 0 and not target_regions:
                    target_reasons.append("RAM modules remain outside, but no empty RAM slot is available.")
            preconditions = [self._check(snapshot, condition) for condition in task.preconditions]
            target_reasons.extend(message for ok, message in preconditions if not ok and message)
            state = TaskStatus.BLOCKED if target_reasons else TaskStatus.AVAILABLE
            states[task_id] = TaskState(task_id, state, tuple(target_reasons))

        available = sorted(
            (task_id for task_id, state in states.items() if state.status == TaskStatus.AVAILABLE),
            key=lambda task_id: (self.graph.tasks[task_id].priority, task_id),
        )
        warnings = tuple(
            f"{task_id}: {reason}"
            for task_id, state in states.items()
            if state.status in (TaskStatus.BLOCKED, TaskStatus.INVALIDATED)
            for reason in state.reasons
        )
        if available:
            task = self.graph.tasks[available[0]]
            boxes: dict[str, list[float]] = {}
            target_regions = self._target_regions(snapshot, task)
            selected_regions = (
                sorted(target_regions, key=lambda region: region.confidence, reverse=True)[:1]
                if task.region_group_id else target_regions
            )
            target_region_ids = tuple(region.id for region in selected_regions)
            for region in selected_regions:
                if "bbox_xyxy" in region.attributes:
                    boxes[region.id] = region.attributes["bbox_xyxy"]
            instruction = Instruction(
                task.id, task.title, task.instruction,
                task.target_component_ids, target_region_ids, boxes,
            )
        else:
            instruction = Instruction(
                None, None,
                "No operation is currently available. Provide a clearer observation or resolve the warnings.",
            )
        self._previous_statuses = {task_id: state.status for task_id, state in states.items()}
        return EngineOutput(snapshot.snapshot_id, states, instruction, tuple(available), warnings)
