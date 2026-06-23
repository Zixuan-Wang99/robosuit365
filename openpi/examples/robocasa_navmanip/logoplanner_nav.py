"""LoGoPlanner navigation baseline for the Nav+Manip benchmark.

LoGoPlanner is a *point-goal* diffusion policy. Per step it returns a 24-waypoint
trajectory; each waypoint is a pose [x_forward, y_left, yaw] (meters/rad) in the
CURRENT robot frame -- a short 2D path toward the goal. It does NOT consume
language (nav_text is ignored).

This controller is PURELY model-driven: every velocity command is derived from
LoGoPlanner's trajectory output. The GT goal point is used ONLY as the model's
INPUT (to compute the relative point-goal we feed the server) -- that is the
benchmark's design (the GT goal point is provided to the nav model). There is NO
hand-crafted GT-based control (no "drive straight to the GT goal" shortcut), so
the recorded nav_success reflects the model's true performance.

ACTION MAPPING (RoboCasa PandaOmron mobile base, JOINT_VELOCITY, HOLONOMIC):
  action[7:10] = robot0_base = [forward_vel, side_vel, yaw_vel] in the CURRENT base
  frame, range [-1,1]. We map the model's look-ahead waypoint onto these DOFs:
    forward_vel, side_vel <- waypoint (x, y)   (keeps full omnidirectional motion)
    yaw_vel               <- path heading atan2(y, x) of the waypoint (model-derived)
  All commands are EMA-smoothed to remove the diffusion policy's per-step jitter.

done = the model's own stop signal (critic max < stop_threshold). For a clean
navigation eval use --args.switch_mode gt, so the benchmark decides arrival via its
GT check (env._check_nav_success); `done` is then only used in model/both modes.

Start the server separately:
    python logoplanner_server.py --port 9000 --checkpoint <ckpt_file.ckpt>
"""

import io
import json
import time

import cv2
import numpy as np
import requests
import robosuite.utils.transform_utils as T

NAV_CAMERA = "robot0_agentview_left"          # forward nav camera == benchmark render camera
RGB_KEY = f"video.{NAV_CAMERA}"
DEPTH_KEY = f"video.{NAV_CAMERA}_depth"        # needs camera_depths=True

# Verified numerically: robosuite's projection rows already match the upright render
# image returned by env.render(); set True only if the drawn path looks mirrored.
TRAJ_FLIP_V = False


# ---------------------------------------------------------------------------
def _navigator_reset(intrinsic, stop_threshold, batch_size, host, port, env_id=None):
    if env_id is None:
        url = f"http://{host}:{port}/navigator_reset"
        r = requests.post(url, json={
            "intrinsic": np.asarray(intrinsic).tolist(),
            "stop_threshold": float(stop_threshold),
            "batch_size": int(batch_size),
        })
    else:
        url = f"http://{host}:{port}/navigator_reset_env"
        r = requests.post(url, json={"env_id": int(env_id)})
    return json.loads(r.text)["algo"]


def _pointgoal_step(point_goals, rgb, depth_m, host, port):
    """point_goals: (1,2) relative [x_fwd, y_left]; rgb: (H,W,3); depth_m: (H,W) meters."""
    url = f"http://{host}:{port}/pointgoal_step"

    _, rgb_enc = cv2.imencode(".jpg", rgb)
    image_bytes = io.BytesIO(); image_bytes.write(rgb_enc)

    depth_u16 = np.clip(depth_m * 10000.0, 0, 65535.0).astype(np.uint16)
    _, depth_enc = cv2.imencode(".png", depth_u16)
    depth_bytes = io.BytesIO(); depth_bytes.write(depth_enc)

    files = {
        "image": ("image.jpg", image_bytes.getvalue(), "image/jpeg"),
        "depth": ("depth.png", depth_bytes.getvalue(), "image/png"),
    }
    data = {
        "goal_data": json.dumps({
            "goal_x": point_goals[:, 0].tolist(),
            "goal_y": point_goals[:, 1].tolist(),
        }),
        "depth_time": time.time(),
        "rgb_time": time.time(),
    }
    resp = requests.post(url, files=files, data=data)
    out = json.loads(resp.text)
    return (np.array(out["trajectory"]),
            np.array(out["all_trajectory"]),
            np.array(out["all_values"]))


# ---------------------------------------------------------------------------
def camera_intrinsic_matrix(env, camera_name, height, width):
    try:
        from robosuite.utils.camera_utils import get_camera_intrinsic_matrix
        return get_camera_intrinsic_matrix(env.sim, camera_name, height, width)
    except Exception:
        f = 0.5 * height / np.tan(np.deg2rad(45) / 2)
        return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=float)


def _to_metric_depth(env, depth_raw):
    d = np.asarray(depth_raw, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    try:
        from robosuite.utils.camera_utils import get_real_depth_map
        return get_real_depth_map(env.sim, d[..., None])[..., 0]
    except Exception:
        return d


class LogoPlannerNav:
    """Per-episode navigation controller, driven purely by the LoGoPlanner model."""

    def __init__(self, env, host="127.0.0.1", port=9000, stop_threshold=-3.0,
                 lookahead=6, v_gain=1.0, w_gain=0.8, v_max=1.0, w_max=0.6,
                 yaw_sign=1.0, lateral_sign=1.0,
                 yaw_deadband_deg=6.0, smooth_alpha=0.4):
        self.env = env
        self.host = host
        self.port = port
        self.stop_threshold = stop_threshold
        self.lookahead = lookahead
        self.v_gain = v_gain
        self.w_gain = w_gain
        self.v_max = v_max
        self.w_max = w_max
        self.yaw_sign = yaw_sign
        self.lateral_sign = lateral_sign
        self.yaw_deadband = np.deg2rad(yaw_deadband_deg)
        self.smooth_alpha = smooth_alpha

        self._sv = self._sy = self._sw = 0.0        # smoothed command state
        self.last_traj_world = None                 # (N,3) world pts for viz
        self.last_mode = ""

        h, w = env.camera_heights, env.camera_widths
        self.intrinsic = camera_intrinsic_matrix(env, NAV_CAMERA, h, w)

    def reset(self):
        self._sv = self._sy = self._sw = 0.0
        self.last_traj_world = None
        self.last_mode = ""
        _navigator_reset(self.intrinsic, self.stop_threshold, batch_size=1,
                         host=self.host, port=self.port)

    # ------------------------------------------------------------------
    def _camera_pose(self):
        sim = self.env.sim
        cpos = np.array(sim.data.get_camera_xpos(NAV_CAMERA), dtype=float)
        cmat = np.array(sim.data.get_camera_xmat(NAV_CAMERA), dtype=float).reshape(3, 3)
        fwd = -cmat[:, 2]   # MuJoCo cameras look along -z
        return cpos, float(np.arctan2(fwd[1], fwd[0]))

    def _base_z(self):
        try:
            bid = self.env.sim.model.body_name2id("mobilebase0_base")
            return float(self.env.sim.data.body_xpos[bid][2])
        except Exception:
            return 0.05

    def _xy_to_world(self, xy_cam, cam_xy, cam_yaw, z):
        """(N,2) camera-frame [fwd,left] -> (N,3) world points at height z."""
        xy_cam = np.asarray(xy_cam, dtype=float).reshape(-1, 2)
        c, s = np.cos(cam_yaw), np.sin(cam_yaw)
        wx = cam_xy[0] + c * xy_cam[:, 0] - s * xy_cam[:, 1]
        wy = cam_xy[1] + s * xy_cam[:, 0] + c * xy_cam[:, 1]
        return np.stack([wx, wy, np.full(wx.shape, z)], axis=-1)

    def _smooth(self, vx, vy, w):
        a = self.smooth_alpha
        self._sv = a * vx + (1 - a) * self._sv
        self._sy = a * vy + (1 - a) * self._sy
        self._sw = a * w + (1 - a) * self._sw
        action = np.zeros(12, dtype=np.float32)
        action[7] = self._sv
        action[8] = self._sy
        action[9] = self._sw
        action[11] = 1.0
        return action

    # ------------------------------------------------------------------
    def step(self, obs, goal_point, goal_yaw, nav_text=None):
        """Returns (action12, done). Control is derived ENTIRELY from the model output."""
        # Relative goal in the CAMERA frame -- this is the MODEL INPUT only.
        cam_pos, cam_yaw = self._camera_pose()
        cam_xy = cam_pos[:2]
        dc = np.asarray(goal_point, dtype=float)[:2] - cam_xy
        c, s = np.cos(-cam_yaw), np.sin(-cam_yaw)
        gx = c * dc[0] - s * dc[1]
        gy = s * dc[0] + c * dc[1]

        # Query LoGoPlanner -- the only source of control.
        point_goals = np.array([[gx, gy * self.lateral_sign]], dtype=float)
        rgb = np.ascontiguousarray(obs[RGB_KEY])
        depth_m = _to_metric_depth(self.env, obs[DEPTH_KEY])
        traj, _all_traj, all_values = _pointgoal_step(
            point_goals, rgb, depth_m, self.host, self.port
        )
        traj_xy = np.array(traj[0][:, :2], dtype=float)      # (24,2) [fwd, left]
        traj_xy[:, 1] *= self.lateral_sign                   # match base side convention

        # Viz: store the planned path in world coordinates.
        self.last_mode = "logoplanner"
        self.last_traj_world = self._xy_to_world(traj_xy, cam_xy, cam_yaw, self._base_z())

        # Look-ahead waypoint -> holonomic velocity (forward + side), direction preserved.
        k = min(self.lookahead, traj_xy.shape[0] - 1)
        tx, ty = float(traj_xy[k, 0]), float(traj_xy[k, 1])
        norm = float(np.hypot(tx, ty))
        if norm < 1e-6:
            vx = vy = 0.0
            heading = 0.0
        else:
            speed = float(np.clip(self.v_gain * norm, 0.0, self.v_max))
            vx = speed * tx / norm
            vy = speed * ty / norm
            heading = float(np.arctan2(ty, tx))   # path direction (model-derived)

        # Yaw from the model's path heading (deadbanded), so the camera tracks the path.
        if abs(heading) < self.yaw_deadband:
            w = 0.0
        else:
            w = float(np.clip(self.yaw_sign * self.w_gain * heading, -self.w_max, self.w_max))

        # done = the model's own stop signal (critic below threshold).
        done = bool(np.max(all_values) < self.stop_threshold)
        return self._smooth(vx, vy, w), done

    # ------------------------------------------------------------------
    def _project(self, M, pts_world, H, W):
        """Project (N,3) world points -> (N,2) (col,row) pixels on the upright render."""
        from robosuite.utils.camera_utils import project_points_from_world_to_camera
        px = project_points_from_world_to_camera(np.asarray(pts_world, float), M, H, W)
        rows = px[:, 0].astype(int)
        cols = px[:, 1].astype(int)
        if TRAJ_FLIP_V:
            rows = (H - 1) - rows
        return cols, rows

    def draw_trajectory(self, img, goal_point=None):
        """Overlay the planned trajectory (green) and the GT goal point (red) onto a
        render frame (HxWx3 uint8). Pass goal_point (world [x,y,z]) to mark the goal."""
        try:
            from robosuite.utils.camera_utils import get_camera_transform_matrix
            img = np.ascontiguousarray(img)
            H, W = img.shape[:2]
            M = get_camera_transform_matrix(self.env.sim, NAV_CAMERA, H, W)

            # planned trajectory (green)
            if self.last_traj_world is not None and len(self.last_traj_world) >= 2:
                cols, rows = self._project(M, self.last_traj_world, H, W)
                for i in range(len(rows) - 1):
                    cv2.line(img, (cols[i], rows[i]), (cols[i + 1], rows[i + 1]), (0, 255, 0), 2)
                for i in range(len(rows)):
                    cv2.circle(img, (cols[i], rows[i]), 2, (0, 255, 0), -1)

            # GT goal point (red), drawn on the floor (base height) for alignment
            if goal_point is not None:
                gp = np.array([[float(goal_point[0]), float(goal_point[1]), self._base_z()]])
                gcol, grow = self._project(M, gp, H, W)
                cv2.circle(img, (gcol[0], grow[0]), 7, (255, 0, 0), -1)   # red filled
                cv2.circle(img, (gcol[0], grow[0]), 9, (255, 255, 255), 2)  # white ring
        except Exception:
            pass
        return img
