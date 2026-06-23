"""Nav + Manip benchmark tasks, extracted from the existing RoboCasa composite tasks.

This module derives a *simpler* "navigate-then-manipulate" benchmark from the same
composite tasks used in the main eval (`examples/robocasa/main.py` -> custom_20).

For each base composite task we:
  1. Reuse its exact scene + object layout (by subclassing it).
  2. Spawn the robot FAR from the relevant fixture (so navigation is actually required).
  3. Expose a ground-truth navigation goal point (a pose in front of the fixture) and a
     "find <fixture>" text instruction -> consumed by the NAVIGATION model.
  4. Expose a single manipulation subtask instruction (open a door / pick an object)
     -> consumed by the MANIPULATION model.
  5. Define success as the simple manipulation outcome (door open / object grasped),
     and additionally report whether the robot reached the GT goal point.

Nothing in `examples/robocasa/` or the robocasa package is modified. Importing this
module registers new gym envs `robocasa/<NewName>` and a `navmanip` task set.

The gym wrapper (`robocasa/wrappers/gym_wrapper.py`) forwards unknown attributes from
the wrapper to the underlying robosuite env via `__getattr__`, so the runner can read
`env.unwrapped.get_navmanip_meta()` / `env.unwrapped._check_nav_success()` directly.
"""

import numpy as np

import robocasa  # noqa: F401  (ensures built-in envs are imported/registered first)
import robocasa.utils.env_utils as EnvUtils
import robocasa.utils.object_utils as OU
import robosuite.utils.transform_utils as T

from robocasa.models.fixtures import fixture_is_type, FixtureType
from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
from robocasa.wrappers.gym_wrapper import create_robocasa_gym_env_class

# Base composite tasks we extract from (all members of custom_20).
from robocasa.environments.kitchen.composite.steaming_food.steam_in_microwave import (
    SteamInMicrowave,
)
from robocasa.environments.kitchen.composite.managing_freezer_space.separate_freezer_rack import (
    SeparateFreezerRack,
)
from robocasa.environments.kitchen.composite.organizing_dishes_and_containers.stack_bowls_cabinet import (
    StackBowlsCabinet,
)
from robocasa.environments.kitchen.composite.storing_leftovers.store_leftovers_in_bowl import (
    StoreLeftoversInBowl,
)


# Fixture classes the robot may validly spawn next to (mirrors NavigateKitchen /
# init_robot_base_pose valid-class lists in robocasa).
_VALID_START_FIXTURE_CLASSES = {
    "CoffeeMachine",
    "Toaster",
    "ToasterOven",
    "Stove",
    "Stovetop",
    "SingleCabinet",
    "HingeCabinet",
    "OpenCabinet",
    "Drawer",
    "Microwave",
    "Sink",
    "Hood",
    "Oven",
    "Fridge",
    "FridgeFrenchDoor",
    "FridgeSideBySide",
    "FridgeBottomFreezer",
    "Dishwasher",
    "ElectricKettle",
    "StandMixer",
}


class NavManipMixin:
    """Mixin that converts a composite task into a nav+manip benchmark task.

    Concrete subclasses set the class attributes below. The mixin must appear BEFORE
    the base composite class in the MRO so its overrides win, e.g.
    ``class NavOpenMicrowave(NavManipMixin, SteamInMicrowave): ...``.
    """

    # Key in self.fixture_refs identifying the fixture to navigate to.
    NAV_REF = None
    # "open_door" or "grasp".
    MANIP = "open_door"
    # For "grasp": the object name (as defined in the base task's _get_obj_cfgs).
    # For "open_door": ignored (the nav fixture is the manipulated fixture).
    MANIP_TARGET = None
    # Require the start fixture to be at least this far (meters) from the nav target.
    MIN_START_DIST = 1.5
    # For "grasp": object must be lifted at least this high (m) above its resting
    # position to count as a successful pick (prevents empty-grip false positives).
    LIFT_THRESH = 0.03

    # ---- setup -----------------------------------------------------------------
    def _setup_kitchen_references(self):
        # Parent registers all fixtures and sets its own init_robot_base_ref.
        super()._setup_kitchen_references()

        assert self.NAV_REF is not None, "NAV_REF must be set on the subclass"
        # fixture_refs stores (fixture, full_depth_region) tuples (see
        # Kitchen.register_fixture_ref); some tasks store the fixture directly.
        _ref = self.fixture_refs[self.NAV_REF]
        if isinstance(_ref, tuple):
            _ref = _ref[0]
        self._nav_fixture = self.get_fixture(_ref)

        # Spawn the robot far from the nav target so navigation is required. This is
        # the SAME setting for every backend (logoplanner nav, or pi0.5-does-everything),
        # so the baselines are directly comparable.
        self.init_robot_base_ref = self._select_far_start_fixture(self._nav_fixture)

        # Ground-truth navigation goal: the canonical pose in front of the nav fixture
        # (same function the simulator uses to place robots before fixtures).
        self.nav_goal_pos, self.nav_goal_ori = (
            EnvUtils.compute_robot_base_placement_pose(self, self._nav_fixture)
        )

        # Instructions. For "open" tasks the nav target is the appliance itself, whose
        # nat_lang is clean ("microwave"/"fridge"). For "grasp" tasks the nav target is a
        # generic counter/sink (nat_lang = raw name), so reference the object instead.
        if self.MANIP == "open_door":
            fxtr_lang = self._nav_fixture.nat_lang
            self.nav_instruction = f"find the {fxtr_lang}"
            self.manip_instruction = f"open the {fxtr_lang} door"
        elif self.MANIP == "grasp":
            obj_lang = self._safe_obj_lang(self.MANIP_TARGET)
            self.nav_instruction = f"find the {obj_lang}"
            self.manip_instruction = f"pick up the {obj_lang}"
        else:
            raise ValueError(f"Unknown MANIP: {self.MANIP}")

    def _select_far_start_fixture(self, nav_fixture):
        """Pick a valid spawn fixture maximizing distance to the nav target."""
        candidates = []
        for fxtr in self.fixtures.values():
            if fxtr is nav_fixture:
                continue
            if type(fxtr).__name__ not in _VALID_START_FIXTURE_CLASSES:
                continue
            try:
                dist = OU.fixture_pairwise_dist(fxtr, nav_fixture)
            except Exception:
                continue
            candidates.append((dist, fxtr))

        if not candidates:
            # Fallback: keep whatever the parent chose.
            return self.init_robot_base_ref

        candidates.sort(key=lambda x: x[0], reverse=True)
        far = [c for c in candidates if c[0] >= self.MIN_START_DIST]
        # Prefer the farthest fixture meeting the threshold; else just the farthest.
        return (far[0] if far else candidates[0])[1]

    def _get_obj_cfgs(self):
        """Strip `init_robot_here` from the base task's object cfgs.

        Several base composite tasks mark an object with ``init_robot_here=True``,
        which makes ``init_robot_base_pose`` spawn the robot AT that object
        (next to the manipulation target), OVERRIDING our far-away
        ``init_robot_base_ref``. Removing the flag lets our chosen far start
        fixture govern the spawn, so navigation is actually required.
        """
        cfgs = super()._get_obj_cfgs()
        try:
            for cfg in cfgs:
                if cfg.get("init_robot_here"):
                    cfg["init_robot_here"] = False
        except Exception:
            pass
        return cfgs

    def _setup_scene(self):
        super()._setup_scene()
        # Reset the recorded resting height for the grasp lift-check (recomputed
        # lazily once the object has settled after reset).
        self._manip_obj_init_z = None
        # For "open" tasks make sure the door starts CLOSED (the base task often
        # pre-opens it as part of its own multi-step setup).
        if self.MANIP == "open_door":
            closed = False
            for meth in ("close_door", "close"):
                fn = getattr(self._nav_fixture, meth, None)
                if fn is None:
                    continue
                try:
                    fn(env=self)
                    closed = True
                    break
                except TypeError:
                    try:
                        fn()
                        closed = True
                        break
                    except Exception:
                        pass
                except Exception:
                    pass
            self._door_closed_at_setup = closed

    def _load_model(self, *args, **kwargs):
        # Parent (_load_model) computes the spawn anchor (pos + ori) via
        # init_robot_base_pose() and sets the robot base orientation.
        super()._load_model(*args, **kwargs)
        # Re-orient the robot at spawn so it FACES the nav goal -> the goal is in
        # FRONT of the robot, which forward-only nav models (LoGoPlanner) need.
        # Benchmark convention (verified): base euler-yaw points toward the target,
        # i.e. yaw = atan2(goal_y - spawn_y, goal_x - spawn_x). The robot keeps its
        # far-away spawn POSITION; only the heading changes.
        spawn = np.asarray(self.init_robot_base_pos_anchor, dtype=float).reshape(-1)[:2]
        goal = np.asarray(self.nav_goal_pos, dtype=float).reshape(-1)[:2]
        yaw = float(np.arctan2(goal[1] - spawn[1], goal[0] - spawn[0]))
        # Ground robot -> clean (roll=0, pitch=0, yaw) euler; do not reuse the
        # parent's anchor structure (it is not always a plain 3-vector).
        ori = np.array([0.0, 0.0, yaw], dtype=float)
        self.init_robot_base_ori_anchor = ori
        self.robots[0].robot_model.set_base_ori(ori)
        self.robot_spawn_deviation_rot = 0.0   # exact facing, no random spin

    # ---- success ---------------------------------------------------------------
    def _check_nav_success(self):
        """Robot base within 0.20m of GT goal and roughly facing it (NavigateKitchen)."""
        robot_id = self.sim.model.body_name2id("mobilebase0_base")
        base_pos = np.array(self.sim.data.body_xpos[robot_id])
        pos_check = np.linalg.norm(self.nav_goal_pos[:2] - base_pos[:2]) <= 0.20
        base_ori = T.mat2euler(
            np.array(self.sim.data.body_xmat[robot_id]).reshape((3, 3))
        )
        ori_check = np.cos(self.nav_goal_ori[2] - base_ori[2]) >= 0.98
        return bool(pos_check and ori_check)

    def _obj_z(self, obj_name):
        """Current world z (height) of an object's body."""
        oid = self.obj_body_id[obj_name]
        return float(self.sim.data.body_xpos[oid][2])

    def _check_manip_success(self):
        if self.MANIP == "open_door":
            return bool(self._nav_fixture.is_open(env=self))
        # grasp: a CLOSED gripper merely touching the object passes check_obj_grasped
        # (empty-grip brush). Require the object to also be LIFTED off its support,
        # which only happens when the gripper is actually holding it.
        obj = self.MANIP_TARGET
        if getattr(self, "_manip_obj_init_z", None) is None:
            # record resting height the first time we check (object has settled)
            self._manip_obj_init_z = self._obj_z(obj)
        grasped = bool(OU.check_obj_grasped(self, obj))
        lifted = (self._obj_z(obj) - self._manip_obj_init_z) > self.LIFT_THRESH
        return bool(grasped and lifted)

    def _check_success(self):
        # Overall benchmark success is the manipulation outcome (which implies the
        # robot got close enough). Navigation arrival is reported separately.
        return self._check_manip_success()

    # ---- metadata for the runner / manifest export -----------------------------
    def get_navmanip_meta(self):
        layout_id = self.layout_id if isinstance(self.layout_id, dict) else int(self.layout_id)
        style_id = self.style_id if isinstance(self.style_id, dict) else int(self.style_id)
        return dict(
            nav_target_fixture=self._nav_fixture.name,
            nav_target_class=type(self._nav_fixture).__name__,
            nav_goal_pos=[float(x) for x in self.nav_goal_pos],
            nav_goal_ori_yaw=float(self.nav_goal_ori[2]),
            nav_instruction=self.nav_instruction,
            manip_type=self.MANIP,
            manip_target=self.MANIP_TARGET,
            manip_instruction=self.manip_instruction,
            start_fixture=self.get_fixture(self.init_robot_base_ref).name,
            layout_id=layout_id,
            style_id=style_id,
        )

    # ---- helpers ---------------------------------------------------------------
    def _safe_obj_lang(self, obj_name):
        try:
            return self.get_obj_lang(obj_name)
        except Exception:
            return obj_name


# ----------------------------------------------------------------------------
# Concrete extracted tasks (data-driven; add a row to extend to the rest of
# custom_20). Each tuple: (NewName, BaseClass, NAV_REF, MANIP, MANIP_TARGET).
# ----------------------------------------------------------------------------
_TASK_TABLE = [
    ("NavOpenMicrowave", SteamInMicrowave, "microwave", "open_door", None),
    ("NavOpenFridge", SeparateFreezerRack, "fridge", "open_door", None),
    ("NavOpenCabinet", StackBowlsCabinet, "cabinet", "open_door", None),
    ("NavGraspVegetable", SteamInMicrowave, "sink", "grasp", "vegetable"),
    ("NavGraspBowl", StackBowlsCabinet, "counter", "grasp", "bowl1"),
    ("NavOpenFridgeFromLeftovers", StoreLeftoversInBowl, "fridge", "open_door", None),
]

NAVMANIP_TASKS = []

for _name, _base, _nav_ref, _manip, _target in _TASK_TABLE:
    # type() with a base whose metaclass is robosuite's EnvMeta -> the new class is
    # auto-added to REGISTERED_ENVS, just like a normal `class` statement would be.
    _cls = type(
        _name,
        (NavManipMixin, _base),
        {
            "NAV_REF": _nav_ref,
            "MANIP": _manip,
            "MANIP_TARGET": _target,
            "__module__": __name__,
            "__doc__": f"Nav+Manip ({_manip}) extracted from {_base.__name__}.",
        },
    )
    globals()[_name] = _cls
    create_robocasa_gym_env_class(_name)  # registers gym id robocasa/<_name>
    NAVMANIP_TASKS.append(_name)

# Expose as a task set so the runner can do --args.task_set navmanip.
TASK_SET_REGISTRY["navmanip"] = list(NAVMANIP_TASKS)
