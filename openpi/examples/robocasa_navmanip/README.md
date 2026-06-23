# RoboCasa Nav + Manip Benchmark

A simpler "navigate-then-manipulate" benchmark, **extracted from the existing
`custom_20` composite tasks**, for evaluating a **navigation model + manipulation
model** combination.

Each episode:
1. The robot spawns **far** from a target fixture (a real navigation distance).
2. **Navigation phase** — the nav model gets a ground-truth **goal point** (a pose in
   front of the fixture) and a `"find <fixture>"` text instruction, and drives the base
   to the fixture.
3. **Manipulation phase** — the manip model gets a text **subtask** (`"open the fridge
   door"` / `"pick up the bowl"`) and executes one action.

Everything lives in this directory; the original `examples/robocasa/` eval and the
robocasa package are untouched.

> Note: RoboCasa is kitchen-only — there is no "radio". "Open radio" maps to opening a
> kitchen appliance (microwave / fridge / cabinet).

## Files
- `navmanip_tasks.py` — extracted env classes + gym registration + `navmanip` task set.
- `navmanip_main.py` — two-phase runner with pluggable model hooks + manifest export.
- `pi05_navmanip_benchmark.sh` — tmux launcher (separate `nm_*` sessions / log dir).

## Tasks (extracted from custom_20)
| Env name                     | Base composite        | Navigate to | Manipulation        |
|------------------------------|-----------------------|-------------|---------------------|
| `NavOpenMicrowave`           | SteamInMicrowave      | microwave   | open microwave door |
| `NavOpenFridge`              | SeparateFreezerRack   | fridge      | open fridge door    |
| `NavOpenCabinet`             | StackBowlsCabinet     | cabinet     | open cabinet door   |
| `NavGraspVegetable`          | SteamInMicrowave      | sink        | grasp vegetable     |
| `NavGraspBowl`               | StackBowlsCabinet     | counter     | grasp bowl          |
| `NavOpenFridgeFromLeftovers` | StoreLeftoversInBowl  | fridge      | open fridge door    |

Add more by appending a row to `_TASK_TABLE` in `navmanip_tasks.py`
`(NewName, BaseClass, NAV_REF, MANIP, MANIP_TARGET)`.

## What each model receives (per episode, from `env.unwrapped.get_navmanip_meta()`)
```json
{
  "nav_target_fixture": "fridge_main_group",
  "nav_goal_pos": [x, y, z],        // GROUND-TRUTH goal point for the nav model
  "nav_goal_ori_yaw": 1.57,         // target base yaw (rad)
  "nav_instruction": "find the fridge",
  "manip_type": "open_door",
  "manip_instruction": "open the fridge door",   // subtask for the manip model
  "start_fixture": "...", "layout_id": 3, "style_id": 3
}
```
This is also dumped per episode to `benchmark_manifest.json` (with results), so you can
feed your external models offline.

## Plug in your own models
Edit the two hooks in `navmanip_main.py` (default = pi05 VLA for both):
```python
def nav_model_step(controller, obs, goal_point, goal_yaw, nav_text):
    # YOUR nav model. Inputs: goal_point (xyz), goal_yaw, nav_text, obs (3 cams + state).
    return action_12d, done_bool

def manip_model_step(controller, obs, subtask):
    # YOUR manip model. Input: subtask text + obs.
    return action_12d
```
`action_12d` is the flat policy action `[eef_pos(3), eef_rot(3), gripper(1),
base_motion(4), control_mode(1)]` (converted via `convert_action`).

## Phase switch (`--args.switch_mode`)
- `gt` (default): switch when the robot reaches the GT goal point
  (`env._check_nav_success()`: base within 0.20 m + facing).
- `model`: switch when `nav_model_step` returns `done=True`.
- `both`: either condition.

## Run
```bash
# end-to-end with the default pi05 policy (reuse running servers if you have them):
REUSE_POLICY=1 bash pi05_navmanip_benchmark.sh

# or a single task / single episode for a quick check:
cd examples/robocasa_navmanip
python navmanip_main.py --args.port 8000 --args.task_set navmanip \
    --args.split target --args.num_trials 1 --args.switch_mode gt \
    --args.log_dir /tmp/nm_test
```
Outputs per task under `LOG_DIR/navmanip/<split>/<env>/<timestamp>/`:
`stats.json` (`nav_success_rate`, `manip_success_rate`), `benchmark_manifest.json`,
and rollout videos.
