"""Look up stock LIBERO tasks and define new custom tasks.

Two kinds of custom task, each a *new* BDDL file written next to the rollout outputs (the stock BDDL
files are only read, never modified):

* **Swapped tasks**: a copy of a stock task's BDDL in which the manipulated object is swapped for a
  mesh registered through :mod:`libero_objects`. The scene, regions and goal predicate stay the
  same, so the success check tests the new object (e.g. ``(On icosahedron_1 plate_1)``), and pi0.5
  sees a scene it was trained on.
* **Place tasks** (:data:`PLACE_TASKS`, defined in ``libero_bddl/place_tasks.yaml``): one object
  on a ``living_room_table`` next to a ``flat_stove``, built from
  ``libero_bddl/place_on_stove.bddl``. The object may start upright or lying on its side, and
  success requires it to be placed on the stove's burner plate (see
  ``libero_simulator.PlaceCriteria``), not just to reach it.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from string import Template

import yaml
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.bddl_utils import robosuite_parse_problem
from libero_objects import mesh_category

PLACE_BDDL_TEMPLATE = (
    Path(__file__).resolve().parent / "libero_bddl" / "place_on_stove.bddl"
)
PLACE_TASKS_FILE = Path(__file__).resolve().parent / "libero_bddl" / "place_tasks.yaml"

# Named scenes for custom-object tasks: the stock (suite, task_id) whose manipulated object the
# mesh replaces.
SCENES: dict[str, tuple[str, int]] = {
    # Floor scene with a basket and grocery items: "pick up the alphabet soup and place it in the basket".
    "basket_floor": ("libero_object", 0),
    # Kitchen table with a plate: "put the bowl on the plate".
    "plate_table": ("libero_goal", 8),
}


@dataclass(frozen=True)
class PlaceTask:
    """A place-on-stove task.

    Attributes:
        category: LIBERO object category in the task file, e.g. ``"white_yellow_mug"``. For a mesh
            it is derived from the file name (``icosahedron.obj`` -> ``"icosahedron"``).
        initial_pose: ``"upright"`` (LIBERO's default placement) or ``"lying"`` (on its side).
        require_upright: Whether success needs the object to end upright on the stove.
        language: Instruction given to the policy.
        mesh: Mesh file in ``simulator/meshes/`` (or an absolute path) to use instead of a built-in
            LIBERO object; it must be registered (``libero_objects.register_mesh_object``) before
            the env is built.
        mesh_size: Largest extent of the mesh in metres, used to scale it.
    """

    category: str
    initial_pose: str
    require_upright: bool
    language: str
    mesh: str | None = None
    mesh_size: float = 0.06


def load_place_tasks(path: Path = PLACE_TASKS_FILE) -> dict[str, PlaceTask]:
    """Load the place tasks defined in a YAML file (``libero_bddl/place_tasks.yaml`` by default).

    Each task names its object with exactly one of ``category`` (a built-in LIBERO object) or
    ``mesh`` (a file in ``simulator/meshes/``, optionally with ``mesh_size``).

    Raises:
        ValueError: If a task has missing or unknown fields, both or neither of ``category`` and
            ``mesh``, or an invalid ``initial_pose``.
    """
    required = {"initial_pose", "require_upright", "language"}
    tasks = {}
    for name, spec in (yaml.safe_load(path.read_text()) or {}).items():
        has_mesh = "mesh" in spec
        allowed = required | ({"mesh", "mesh_size"} if has_mesh else {"category"})
        if ("category" in spec) == has_mesh:
            raise ValueError(
                f"{path}: task {name!r} needs exactly one of 'category' or 'mesh'"
            )
        if not required <= set(spec) or not set(spec) <= allowed:
            raise ValueError(
                f"{path}: task {name!r} must have the fields {sorted(allowed)}"
            )
        if spec["initial_pose"] not in ("upright", "lying"):
            raise ValueError(
                f"{path}: task {name!r} has initial_pose {spec['initial_pose']!r}"
            )
        tasks[name] = PlaceTask(
            category=mesh_category(spec["mesh"]) if has_mesh else str(spec["category"]),
            initial_pose=spec["initial_pose"],
            require_upright=bool(spec["require_upright"]),
            language=str(spec["language"]),
            mesh=spec.get("mesh"),
            mesh_size=float(spec.get("mesh_size", 0.06)),
        )
    return tasks


PLACE_TASKS: dict[str, PlaceTask] = load_place_tasks()


def make_place_bddl(task: PlaceTask, language: str) -> str:
    """Return the BDDL text of a place task with instruction ``language``."""
    return Template(PLACE_BDDL_TEMPLATE.read_text()).substitute(
        language=re.sub(r"[()]", "", language).strip(),
        instance=f"{task.category}_1",
        category=task.category,
    )


@dataclass(frozen=True)
class TaskInfo:
    """A stock LIBERO task.

    Attributes:
        suite: Suite name, e.g. ``"libero_goal"``.
        task_id: Index of the task in the suite.
        name: Task name (the BDDL file stem).
        language: The instruction LeRobot gives the policy (derived from the file name).
        bddl_file: Absolute path of the task's BDDL file.
    """

    suite: str
    task_id: int
    name: str
    language: str
    bddl_file: str


def get_suite(suite: str) -> benchmark.Benchmark:
    """Return the LIBERO benchmark object for a suite name such as ``"libero_spatial"``."""
    suites = benchmark.get_benchmark_dict()
    if suite not in suites:
        raise ValueError(f"Unknown LIBERO suite {suite!r}; available: {sorted(suites)}")
    return suites[suite]()


def get_task(suite: str, task_id: int) -> TaskInfo:
    """Return the stock task ``task_id`` of ``suite``."""
    task_suite = get_suite(suite)
    if not 0 <= task_id < task_suite.n_tasks:
        raise ValueError(
            f"{suite} has tasks 0..{task_suite.n_tasks - 1}, got {task_id}"
        )
    task = task_suite.get_task(task_id)
    bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    return TaskInfo(suite, task_id, task.name, task.language, bddl_file)


def list_tasks(suite: str) -> list[TaskInfo]:
    """Return every stock task of ``suite``."""
    return [get_task(suite, i) for i in range(get_suite(suite).n_tasks)]


def manipulated_object(bddl_file: str) -> str:
    """Return the instance name of the object a task manipulates (its first ``:obj_of_interest``)."""
    obj_of_interest = robosuite_parse_problem(bddl_file)["obj_of_interest"]
    if not obj_of_interest:
        raise ValueError(f"{bddl_file} declares no :obj_of_interest")
    return obj_of_interest[0]


def object_category(bddl_file: str, instance: str) -> str:
    """Return the category of object ``instance`` in a BDDL file, e.g. ``"akita_black_bowl"``."""
    for category, instances in robosuite_parse_problem(bddl_file)["objects"].items():
        if instance in instances:
            return category
    raise ValueError(f"{instance!r} is not an object in {bddl_file}")


def swap_instruction(language: str, old_category: str, new_name: str) -> str:
    """Replace the old object's name in an instruction with ``new_name``.

    Tries the category's words from the longest to the shortest suffix, so ``akita_black_bowl``
    matches "black bowl" in libero_spatial and "bowl" in libero_goal.

    Raises:
        ValueError: If no part of the old category's name appears in the instruction.
    """
    words = old_category.split("_")
    for start in range(len(words)):
        pattern = rf"\b{re.escape(' '.join(words[start:]))}\b"
        if re.search(pattern, language):
            return re.sub(pattern, new_name, language, count=1)
    raise ValueError(
        f"Could not find {old_category!r} in {language!r}; pass --instruction explicitly"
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
        The new BDDL text and the new instance name (``f"{new_category}_1"``).

    Raises:
        ValueError: If the instance is missing, owns regions (e.g. a basket's ``contain_region``), or
            the new instance name already exists.
    """
    new_instance = f"{new_category}_1"
    token = rf"(?<!\w){re.escape(old_instance)}(?!\w)"
    if not re.search(token, bddl_text):
        raise ValueError(f"{old_instance!r} does not appear in the BDDL file")
    if re.search(rf"(?<!\w){re.escape(new_instance)}(?!\w)", bddl_text):
        raise ValueError(f"{new_instance!r} already exists in the BDDL file")
    if re.search(rf"(?<!\w){re.escape(old_instance)}_\w+", bddl_text):
        raise ValueError(
            f"{old_instance!r} has regions attached to it and cannot be swapped out"
        )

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

    text = re.sub(token, new_instance, text)
    clean_language = re.sub(r"[()]", "", language).strip()
    text, n_replaced = re.subn(
        r"\(:language[^)]*\)", f"(:language {clean_language})", text, count=1
    )
    if n_replaced == 0:
        raise ValueError("BDDL file has no (:language ...) entry")
    return text, new_instance
