"""Define rollout tasks in ``libero_bddl/tasks.yaml`` and turn them into runnable LIBERO tasks.

A task gives the policy its own instruction (``language``) in one of two kinds of scene:

* a stock LIBERO task's scene (``suite`` + ``task_id``), optionally with the manipulated object
  swapped for another LIBERO object or a mesh from ``simulator/meshes/`` (``object``);
* a scene of our own (``scene``): a BDDL template ``libero_bddl/scenes/<scene>.bddl`` whose target
  object (``$instance - $category``) and ``$language`` are filled in from the task.

Success is the *place* check of :mod:`libero_place_criteria` (the object placed on the ``surface``,
released, at rest and optionally upright), not LIBERO's own goal check. To evaluate stock tasks
unchanged with LIBERO's criterion, use ``lerobot-eval``.

New BDDL files are written next to the rollout outputs; the stock BDDL files are only read.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from string import Template

import yaml
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.bddl_utils import robosuite_parse_problem
from libero_objects import fit_mesh_scale, register_mesh_object
from tilt_mold import MOLD_INSTANCE, add_fixture_to_bddl, register_tilt_mold

BDDL_DIR = Path(__file__).resolve().parent / "libero_bddl"
TASKS_FILE = BDDL_DIR / "tasks.yaml"
SCENES_DIR = BDDL_DIR / "scenes"
# Stock task the env of a scene task is constructed from (its settings, e.g. the 520-step limit),
# before the scene's BDDL file replaces the task.
SCENE_ENV_TASK = ("libero_10", 4)
MESH_SUFFIXES = (".obj", ".stl")
INITIAL_POSES = ("upright", "lying", "tilted")
# Fixture categories that are the scene's table or floor rather than a receptacle.
ARENA_FIXTURES = ("table", "kitchen_table", "living_room_table", "study_table", "floor")


@dataclass(frozen=True)
class TaskSpec:
    """One task of ``tasks.yaml``.

    Attributes:
        language: Instruction given to the policy.
        suite: Stock suite whose scene is used, e.g. ``"libero_goal"``.
        task_id: Task index in ``suite``.
        scene: Instead of ``suite`` + ``task_id``: name of a template in ``libero_bddl/scenes/``.
        object: LIBERO object category or mesh file (``.obj``/``.stl`` in ``simulator/meshes/``). In a
            stock scene it replaces the manipulated object (omitted, the object is kept); in a scene
            of our own it is the target object (required).
        mesh_size: Largest extent of a mesh object in metres.
        replace: Instance to replace in a stock scene (default: the task's manipulated object).
        surface: Object instance, body or BDDL region site to place on (see
            :class:`libero_place_criteria.PlaceCriteria`). In a stock scene it defaults to the target
            of the task's BDDL goal (``plate_1``, ``basket_1``, ...); a scene task must set it.
        initial_pose: ``"upright"`` (as LIBERO places it), ``"lying"`` (rotated 90° about world y)
            or ``"tilted"`` (rotated by ``tilt_euler``).
        tilt_euler: For ``"tilted"``: extrinsic x, y, z Euler angles in degrees, each about a world
            axis, applied to the upright pose.
        mold: For ``"tilted"``: hold the object in a mold shaped to its tilted convex hull (see
            :mod:`tilt_mold`). Without one the tilted object is set on the table and let go.
        mold_height_fraction: With ``mold``: fraction of the tilted object's height the mold wraps,
            or ``None`` for :data:`tilt_mold.MOLD_HEIGHT_FRACTION` (1/3). Raise it for a pose the
            default does not hold (a plate tilted 120 deg needs 0.5).
    """

    language: str
    suite: str | None = None
    task_id: int | None = None
    scene: str | None = None
    object: str | None = None
    mesh_size: float = 0.06
    replace: str | None = None
    surface: str | None = None
    initial_pose: str = "upright"
    tilt_euler: tuple[float, float, float] | None = None
    mold: bool = False
    mold_height_fraction: float | None = None

    def __post_init__(self) -> None:
        """Reject inconsistent fields when the tasks file is loaded."""
        if (self.scene is None) == (self.suite is None or self.task_id is None):
            raise ValueError("set either suite and task_id, or scene")
        if self.scene is not None and (self.object is None or self.surface is None):
            raise ValueError("a scene task needs an object and a surface")
        if self.initial_pose not in INITIAL_POSES:
            raise ValueError(
                f"initial_pose must be one of {INITIAL_POSES}, got {self.initial_pose!r}"
            )
        if (self.initial_pose == "tilted") != (self.tilt_euler is not None):
            raise ValueError(
                "tilt_euler is required with initial_pose: tilted, and only then"
            )
        if self.mold and self.initial_pose != "tilted":
            raise ValueError("mold is only for initial_pose: tilted")
        if self.mold_height_fraction is not None:
            if not self.mold:
                raise ValueError("mold_height_fraction needs mold: true")
            if not 0.0 < self.mold_height_fraction <= 1.0:
                raise ValueError(
                    f"mold_height_fraction must be in (0, 1], got {self.mold_height_fraction!r}"
                )
        if self.tilt_euler is not None:
            if len(self.tilt_euler) != 3:
                raise ValueError(f"tilt_euler needs 3 angles, got {self.tilt_euler!r}")
            # YAML gives a list; keep a tuple so the spec stays hashable.
            object.__setattr__(
                self, "tilt_euler", tuple(float(a) for a in self.tilt_euler)
            )

    @property
    def is_mesh(self) -> bool:
        """Whether ``object`` is a mesh file rather than a LIBERO category."""
        return self.object is not None and self.object.lower().endswith(MESH_SUFFIXES)


@dataclass(frozen=True)
class PreparedTask:
    """A task ready to run: what the env loads and what the place check tests.

    Attributes:
        suite: Suite the env is constructed from.
        task_id: Task of ``suite`` the env is constructed from.
        bddl_text: BDDL to load instead of the stock task's, or ``None`` to load the stock task.
        init_states: Whether to use LIBERO's recorded initial states (only an unchanged stock scene).
        original_language: The stock task's instruction, or ``None`` for a scene of our own.
        place_object: Instance name of the object to place.
        surface: Object instance or body to place it on.
        mesh_scale: Scale of a mesh object, or ``None``.
        mold: Instance name of the tilt mold fixture, or ``None`` if the task has no mold.
    """

    suite: str
    task_id: int
    bddl_text: str | None
    init_states: bool
    original_language: str | None
    place_object: str
    surface: str
    mesh_scale: float | None
    mold: str | None = None


def load_tasks(path: Path = TASKS_FILE) -> dict[str, TaskSpec]:
    """Load the ``tasks`` section of a tasks file."""
    config = yaml.safe_load(path.read_text())
    return {name: TaskSpec(**spec) for name, spec in config["tasks"].items()}


def get_suite(suite: str) -> benchmark.Benchmark:
    """Return the LIBERO benchmark object for a suite name such as ``"libero_spatial"``."""
    suites = benchmark.get_benchmark_dict()
    if suite not in suites:
        raise ValueError(f"Unknown LIBERO suite {suite!r}; available: {sorted(suites)}")
    return suites[suite]()


def stock_task(suite: str, task_id: int) -> tuple[str, str]:
    """Return the BDDL file path and the instruction of a stock LIBERO task."""
    task_suite = get_suite(suite)
    if not 0 <= task_id < task_suite.n_tasks:
        raise ValueError(
            f"{suite} has tasks 0..{task_suite.n_tasks - 1}, got {task_id}"
        )
    task = task_suite.get_task(task_id)
    path = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    return path, task.language


def list_suite(suite: str) -> list[str]:
    """Return the instructions of every task of ``suite``, in task-id order."""
    return [stock_task(suite, i)[1] for i in range(get_suite(suite).n_tasks)]


def prepare_task(task: TaskSpec) -> PreparedTask:
    """Build what the env needs for ``task``.

    Registers a mesh object first if the task uses one, and if the task asks for a mold registers
    the tilt mold and adds it to the task's BDDL as a fixture.
    """
    category, mesh_scale = None, None
    if task.is_mesh:
        mesh_scale = fit_mesh_scale(task.object, task.mesh_size)
        category = register_mesh_object(task.object, mesh_scale)
    elif task.object is not None:
        category = task.object
    mold = MOLD_INSTANCE if task.mold else None

    if task.scene is not None:
        instance = f"{category}_1"
        bddl_text = Template(
            (SCENES_DIR / f"{task.scene}.bddl").read_text()
        ).substitute(
            language=re.sub(r"[()]", "", task.language).strip(),
            instance=instance,
            category=category,
        )
        if mold is not None:
            bddl_text = add_fixture_to_bddl(bddl_text, mold, register_tilt_mold())
        return PreparedTask(
            *SCENE_ENV_TASK,
            bddl_text,
            init_states=False,
            original_language=None,
            place_object=instance,
            surface=task.surface,
            mesh_scale=mesh_scale,
            mold=mold,
        )

    bddl_file, original_language = stock_task(task.suite, task.task_id)
    problem = robosuite_parse_problem(bddl_file)
    surface = task.surface or goal_target(problem)
    instance = task.replace or problem["obj_of_interest"][0]
    bddl_text = None
    if category is not None:
        bddl_text, instance = swap_object_in_bddl(
            Path(bddl_file).read_text(), instance, category, task.language
        )
    # The mold has no joint, so it leaves the state vector (qpos, qvel) unchanged and the recorded
    # initial states of an otherwise unchanged stock scene still apply.
    init_states = bddl_text is None
    if mold is not None:
        bddl_text = add_fixture_to_bddl(
            bddl_text or Path(bddl_file).read_text(), mold, register_tilt_mold()
        )
    return PreparedTask(
        task.suite,
        task.task_id,
        bddl_text,
        init_states=init_states,
        original_language=original_language,
        place_object=instance,
        surface=surface,
        mesh_scale=mesh_scale,
        mold=mold,
    )


def goal_target(problem: dict) -> str:
    """Return the object a stock task's goal places something on or in, e.g. ``"plate_1"``.

    A goal region such as ``basket_1_contain_region`` resolves to the object it belongs to.

    Raises:
        ValueError: If the goal has no ``On``/``In`` predicate on an object.
    """
    # A goal on a table or floor region names no receptacle to place on.
    arena = {
        name for kind in ARENA_FIXTURES for name in problem["fixtures"].get(kind, [])
    }
    for predicate in problem["goal_state"]:
        if predicate[0] in ("on", "in") and len(predicate) == 3:
            target = (
                problem["regions"].get(predicate[2], {}).get("target", predicate[2])
            )
            if target not in arena:
                return target
    raise ValueError(
        "Could not find what the goal places the object on; set 'surface' in the task"
    )


def swap_object_in_bddl(
    bddl_text: str, old_instance: str, new_category: str, language: str
) -> tuple[str, str]:
    """Return a copy of a BDDL problem with one object replaced by an object of another category.

    Every reference to ``old_instance`` (initial region, goal, obj_of_interest) is renamed to the new
    instance, and ``(:language ...)`` is set to ``language``. The input text is not modified.

    Args:
        bddl_text: Contents of a stock BDDL file.
        old_instance: Instance to replace, e.g. ``"akita_black_bowl_1"``.
        new_category: Category of the replacement, as registered in LIBERO's ``OBJECTS_DICT``.
        language: Instruction written into the new file.

    Returns:
        The new BDDL text and the new instance name: ``f"{new_category}_<n>"`` with the first free
        ``n``, so swapping in a category the scene already has (e.g. a second plate) works.

    Raises:
        ValueError: If the instance is missing or owns regions (e.g. a basket's ``contain_region``).
    """

    def present(name: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", bddl_text) is not None

    if not present(old_instance):
        raise ValueError(f"{old_instance!r} does not appear in the BDDL file")
    if re.search(rf"(?<!\w){re.escape(old_instance)}_\w+", bddl_text):
        raise ValueError(
            f"{old_instance!r} has regions attached to it and cannot be swapped out"
        )
    index = 1
    while present(f"{new_category}_{index}"):
        index += 1
    new_instance = f"{new_category}_{index}"

    # Rewrite the (:objects ...) block: drop the old instance from its line, add the new one.
    block = re.search(r"\(:objects\b(.*?)(\n\s*\))", bddl_text, flags=re.DOTALL)
    if block is None:
        raise ValueError("BDDL file has no (:objects ...) block")
    lines = []
    for line in block.group(1).split("\n"):
        if " - " not in line:
            lines.append(line)
            continue
        names, category = line.split(" - ", 1)
        indent = line[: len(line) - len(line.lstrip())]
        kept = [name for name in names.split() if name != old_instance]
        if kept:
            lines.append(f"{indent}{' '.join(kept)} - {category.strip()}")
    lines.append(f"    {new_instance} - {new_category}")
    text = bddl_text[: block.start(1)] + "\n".join(lines) + bddl_text[block.end(1) :]

    text = re.sub(rf"(?<!\w){re.escape(old_instance)}(?!\w)", new_instance, text)
    text, n_replaced = re.subn(
        r"\(:language[^)]*\)",
        f"(:language {re.sub(r'[()]', '', language).strip()})",
        text,
        count=1,
    )
    if n_replaced == 0:
        raise ValueError("BDDL file has no (:language ...) entry")
    return text, new_instance
