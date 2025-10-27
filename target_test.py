# -*- coding: utf-8 -*-
"""
CARLA 可视化 + MPC 自动驾驶（含油门限幅/斜率、目标速度缓升、30±2 km/h 速度限制）
新增：基于“出生点”生成一个 target point（前30m再向右20m），喂给模型做TP引导，并在RGB上标注。
注意：原来前方15 m的静止车辆仍然会生成；其它验证逻辑不变。
"""

import os, sys, math, time
import numpy as np
import cv2
import pygame
import torch
import torch.nn as nn
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
import carla
import cvxpy as cp  # MPC 依赖：确保已安装 cvxpy 和 osqp

# ============================= 可调参数 =============================
CKPT_PATH = "/home/ali_carla/Desktop/Ali/Leader_Board_2/CARLA_Leaderboard_2.0/CARLA_Leaderboard_20/PythonAPI/examples/Swin_WP5_TP_mps_20250820_133420/swin_wp5_best.pth"

# —— 相机与窗口（相机≥裁剪尺寸；UI 尺寸不影响模型输入）——
CAM_W, CAM_H = 1024, 512
FOV_DEG = 90.0
WIN_W, WIN_H = 960, 720
TILE_W, TILE_H = 480, 360
RGB_DISP_W, RGB_DISP_H = 960, 360

# —— 路点绘制与平滑 —— 
Z_OFFSET = 0.1
EMA_DECAY = 0.85
SAMPLES_PER_SEG = 24
USE_AMP = False

# —— 模型/数据设定（与训练一致） —— 
INPUT_W, INPUT_H = 224, 224
NUM_CLASSES = 7
NUM_DEPTH_BINS = 8
NUM_WAYPOINTS = 5

# ===== 新增：动态 TP 配置（相对“出生点”）=====
USE_DYNAMIC_TP = True
TP_FWD_M   = 30.0        # 出生点前 30 m
TP_RIGHT_M = 20.0        # 再向右 20 m（右手侧）
TP_SNAP_TO_ROAD = True   # True: 把目标点吸附到最近可行车车道中心
TP_REACHED_RADIUS = 2.5  # 判定到达阈值（米）

# —— 自动驾驶控制 —— 
AUTO_DRIVE = True
STEER_LIMIT = 0.5
BRAKE_THRESH = 1.5
LOOKAHEAD_INDEX = 1

# === 全局油门与斜率限制 ===
MAX_THROTTLE = 0.5
THROTTLE_GAIN = 1.5
THROTTLE_SLEW = 0.05

# === 目标速度“缓升” + 30±2 km/h 限速带 ===
SPEED_RAMP_A = 1.0
USE_MODEL_SPEED = False
SPEED_LIMIT_KMH = 30.0
SPEED_BAND_KMH  = 2.0
SPEED_MIN_KMH   = SPEED_LIMIT_KMH - SPEED_BAND_KMH
SPEED_MAX_KMH   = SPEED_LIMIT_KMH + SPEED_BAND_KMH
SPEED_SET_KMH   = SPEED_LIMIT_KMH
SPEED_MIN_MPS   = SPEED_MIN_KMH / 3.6
SPEED_MAX_MPS   = SPEED_MAX_KMH / 3.6
SPEED_SET_MPS   = SPEED_SET_KMH / 3.6

# ============================= 基础设置 =============================
torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Info] Using device: {device}")

# —— 和训练一致的预处理 —— #
transform = A.Compose([
    A.Resize(INPUT_H, INPUT_W),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

def apply_training_crop(img):
    """训练裁剪：取“上部 384 × 水平居中 1024”。"""
    H, W = img.shape[:2]
    ch, cw = 384, 1024
    if H < ch or W < cw:
        raise ValueError(f"Camera frame {W}x{H} is smaller than training crop {cw}x{ch}. "
                         "Please set camera to >= 1024x384.")
    side = (W - cw) // 2
    return img[:ch, side:side+cw, :]

# ============================= 模型（与训练一致） =============================
class UNetDecoderWithSkip(nn.Module):
    def __init__(self, encoder_channels, decoder_channels):
        super().__init__()
        self.num_stages = len(decoder_channels)
        self.up_convs = nn.ModuleList()
        self.fuse_convs = nn.ModuleList()
        in_ch = encoder_channels[-1]
        for i in range(self.num_stages):
            self.up_convs.append(nn.ConvTranspose2d(in_ch, decoder_channels[i], 2, 2))
            skip_ch = encoder_channels[-(i+2)] if (i+2) <= len(encoder_channels) else 0
            self.fuse_convs.append(nn.Sequential(
                nn.Conv2d(decoder_channels[i] + skip_ch, decoder_channels[i], 3, padding=1),
                nn.ReLU(inplace=True)
            ))
            in_ch = decoder_channels[i]

    def forward(self, feats):
        x = feats[-1]
        for i in range(self.num_stages):
            x = self.up_convs[i](x)
            if i + 2 <= len(feats):
                skip = feats[-(i+2)]
                if x.shape[2:] != skip.shape[2:]:
                    skip = F.interpolate(skip, size=x.shape[2:], mode='bilinear', align_corners=False)
                x = torch.cat([x, skip], dim=1)
            x = self.fuse_convs[i](x)
        return x

def build_2d_sincos_pos_embed(d_model, h, w, temperature=10000.0, device=None):
    if device is None:
        device = torch.device("cpu")
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device),
        torch.arange(w, device=device),
        indexing='ij'
    )
    xx = xx.reshape(-1).float()
    yy = yy.reshape(-1).float()
    half_dim = d_model // 4
    if half_dim < 1:
        raise ValueError("d_model should be >= 4 for 2D sincos pos embed.")
    omega = torch.arange(half_dim, device=device, dtype=torch.float32)
    omega = 1.0 / (temperature ** (omega / max(1, half_dim - 1)))
    x_sin = torch.sin(xx[:, None] * omega[None, :])
    x_cos = torch.cos(xx[:, None] * omega[None, :])
    y_sin = torch.sin(yy[:, None] * omega[None, :])
    y_cos = torch.cos(yy[:, None] * omega[None, :])
    pos = torch.cat([x_sin, x_cos, y_sin, y_cos], dim=1)
    if pos.shape[1] < d_model:
        pos = torch.cat([pos, torch.zeros((pos.shape[0], d_model - pos.shape[1]), device=device)], dim=1)
    elif pos.shape[1] > d_model:
        pos = pos[:, :d_model]
    return pos

class SwinMultiTaskModel(nn.Module):
    def __init__(self, swin_name="swin_tiny_patch4_window7_224",
                 num_classes=NUM_CLASSES, num_depth_bins=NUM_DEPTH_BINS,
                 num_waypoints=NUM_WAYPOINTS, d_model=128, nhead=8, num_layers=3, has_depth=True):
        super().__init__()
        self.has_depth = has_depth
        self.num_waypoints = num_waypoints
        self.d_model = d_model
        self.encoder = timm.create_model(swin_name, pretrained=False, features_only=True)
        enc_channels = [f["num_chs"] for f in self.encoder.feature_info]
        enc_out_ch = enc_channels[-1]

        self.decoder = UNetDecoderWithSkip(encoder_channels=enc_channels, decoder_channels=[256,128,64])
        self.seg_head = nn.Conv2d(64, num_classes, 1)
        if self.has_depth:
            self.depth_head = nn.Sequential(nn.Conv2d(64,64,3,padding=1), nn.ReLU(), nn.Conv2d(64,num_depth_bins,1))

        self.input_proj = nn.Conv2d(enc_out_ch, d_model, 1)
        self.visual_fc  = nn.Sequential(nn.AdaptiveAvgPool2d((1,1)), nn.Flatten(), nn.Linear(enc_out_ch, d_model), nn.ReLU())
        self.meta_fc    = nn.Sequential(nn.Linear(3, d_model), nn.ReLU())

        self.query_embed = nn.Parameter(torch.randn(num_waypoints, d_model))
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, batch_first=True)
        self.tf_decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.wp_head = nn.Linear(d_model, 2)

        self.speed_head = nn.Linear(d_model, 1)
        self.brake_head = nn.Linear(d_model, 1)  # logits

    def forward(self, x, target_point, current_speed):
        feats = self.encoder(x)                           # timm==1.0.16 返回 NHWC
        feats = [f.permute(0,3,1,2).contiguous() for f in feats]  # -> NCHW

        dec_out = self.decoder(feats)
        seg_out = self.seg_head(dec_out)
        seg_out = F.interpolate(seg_out, size=(INPUT_H, INPUT_W), mode='bilinear', align_corners=False)

        if self.has_depth:
            depth_out = self.depth_head(dec_out)
            depth_out = F.interpolate(depth_out, size=(INPUT_H, INPUT_W), mode='bilinear', align_corners=False)
        else:
            depth_out = None

        last = feats[-1]
        H, W = last.shape[2], last.shape[3]
        mem = self.input_proj(last).flatten(2).permute(0,2,1)
        pos2d = build_2d_sincos_pos_embed(self.d_model, H, W, device=mem.device)
        mem = mem + pos2d.unsqueeze(0)

        q = self.query_embed.unsqueeze(0).expand(x.size(0), -1, -1)
        q_idx = torch.arange(self.num_waypoints, device=x.device, dtype=torch.float32)
        q_pos = torch.stack([torch.sin(q_idx/10.0), torch.cos(q_idx/10.0)], dim=1)
        if q_pos.shape[1] < self.d_model:
            q_pos = F.pad(q_pos, (0, self.d_model - q_pos.shape[1]))
        q = q + q_pos.unsqueeze(0)

        vis_g = self.visual_fc(last)
        meta  = self.meta_fc(torch.cat([target_point, current_speed.unsqueeze(1)], dim=1))
        control_feat = vis_g + meta

        dec = self.tf_decoder(tgt=q, memory=mem)
        waypoints = self.wp_head(dec)
        speed = self.speed_head(control_feat)
        brake_logits = self.brake_head(control_feat)
        return seg_out, depth_out, waypoints, speed, brake_logits

def load_model(ckpt_path):
    assert os.path.exists(ckpt_path), f"CKPT_PATH not found: {ckpt_path}"
    print(f"[Info] Loading weights from: {ckpt_path}")
    model = SwinMultiTaskModel(has_depth=True).to(device)
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("[Info] Weights loaded (strict=False)")
    if missing:   print("[Missing]:", missing)
    if unexpected:print("[Unexpected]:", unexpected)
    model.eval()
    return model

# ============================= 工具函数 =============================
def to_surface(arr_rgb_uint8):
    return pygame.surfarray.make_surface(np.flipud(np.rot90(arr_rgb_uint8)))

def ego_to_world(vehicle, rel_pts, z_offset=Z_OFFSET):
    tf = vehicle.get_transform()
    yaw = math.radians(tf.rotation.yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    bx, by, bz = tf.location.x, tf.location.y, tf.location.z
    out = []
    for x, y in rel_pts:
        X = bx + x * c - y * s
        Y = by + x * s + y * c
        Z = bz + z_offset
        out.append((X, Y, Z))
    return out

def world_to_ego(vehicle, world_loc):
    """世界坐标 -> 以自车为原点的自车坐标系 (x前/y左正负按上面一致)。"""
    tf = vehicle.get_transform()
    yaw = math.radians(tf.rotation.yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    dx = world_loc.x - tf.location.x
    dy = world_loc.y - tf.location.y
    x =  c*dx + s*dy
    y = -s*dx + c*dy
    return (x, y)

def get_camera_K(camera):
    w = int(camera.attributes["image_size_x"])
    h = int(camera.attributes["image_size_y"])
    fov = float(camera.attributes["fov"])
    f = w / (2.0 * math.tan(fov * math.pi / 360.0))
    K = np.array([[f, 0, w/2.0],
                  [0, f, h/2.0],
                  [0, 0, 1]])
    return K

def world_to_camera_matrix(camera):
    return np.array(camera.get_transform().get_inverse_matrix())

def project_world_to_image(K, world_to_cam, pts_world):
    out = []
    for X, Y, Z in pts_world:
        pw = np.array([X, Y, Z, 1.0])
        pc = world_to_cam @ pw
        x, y, z = pc[0], pc[1], pc[2]
        if x <= 0:
            out.append(None); continue
        u = K[0,0] * (y / x) + K[0,2]
        v = K[1,1] * (-z / x) + K[1,2]
        out.append((int(u), int(v)))
    return out

class EMAFilter:
    def __init__(self, decay=EMA_DECAY):
        self.decay = decay
        self.state = None
    def update(self, pts_world):
        if self.state is None:
            self.state = list(pts_world)
        else:
            d = self.decay
            self.state = [
                (d*px + (1-d)*x, d*py + (1-d)*y, d*pz + (1-d)*z)
                for (px,py,pz),(x,y,z) in zip(self.state, pts_world)
            ]
        return self.state

def catmull_rom_spline(pts2d, samples_per_seg=SAMPLES_PER_SEG):
    if len(pts2d) < 4:
        return np.array(pts2d, dtype=np.int32)
    pts = np.array(pts2d, dtype=np.float32)
    out = []
    for i in range(1, len(pts)-2):
        p0, p1, p2, p3 = pts[i-1], pts[i], pts[i+1], pts[i+2]
        for t in np.linspace(0, 1, samples_per_seg, endpoint=False):
            t2, t3 = t*t, t*t*t
            a = 2*p1
            b = -p0 + p2
            c = 2*p0 - 5*p1 + 4*p2 - p3
            d = -p0 + 3*p1 - 3*p2 + p3
            pt = 0.5*(a + b*t + c*t2 + d*t3)
            out.append(pt)
    out.append(pts[-2])
    return np.array(out, dtype=np.int32)

def draw_waypoints_on_rgb(rgb_vis, pix_pts, draw_ids=True, smooth=True, color=(0,255,0)):
    h, w, _ = rgb_vis.shape
    in_pts = []
    for i, p in enumerate(pix_pts):
        if p is None: continue
        u, v = p
        if 0 <= u < w and 0 <= v < h:
            in_pts.append((u, v, i))
    for (u, v, i) in in_pts:
        cv2.rectangle(rgb_vis, (u-4, v-4), (u+4, v+4), color, thickness=-1)
        if draw_ids:
            cv2.putText(rgb_vis, f"W{i+1}", (u+6, v-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    if len(in_pts) >= 2:
        pts2d = [(u, v) for (u, v, _) in in_pts]
        if smooth and len(in_pts) >= 4:
            curve = catmull_rom_spline(pts2d, samples_per_seg=SAMPLES_PER_SEG)
            cv2.polylines(rgb_vis, [curve.reshape(-1,1,2)], False, color, 2, cv2.LINE_AA)
        else:
            arr = np.array(pts2d, dtype=np.int32).reshape(-1,1,2)
            cv2.polylines(rgb_vis, [arr], False, color, 2, cv2.LINE_AA)

# ============================= MPC（与你原来一致） =============================
A = np.array([
    [ 0.6800279,   0.4065171,   0.00412744],
    [ 0.00738894,  0.6344572,  -0.01294562],
    [ 0.01396624, -0.03162604,  0.57808036]
])
B = np.array([
    [-0.03505046, -0.3509874 ],
    [ 0.02046476, -0.00288475],
    [ 0.00736699, -0.07007284]
])
Q = np.array([
    [ 9.0583766e-01,  6.4924471e-02, -1.1931288e+00,  1.0546644e-01, -1.1077980e+00],
    [ 6.4924471e-02,  1.1044665e-02, -3.0973318e-01,  4.3207701e-02, -1.5907243e-02],
    [-1.1931288e+00, -3.0973318e-01,  1.5252293e+01, -2.5793946e+00,  7.5840425e-01],
    [ 1.0546644e-01,  4.3207701e-02, -2.5793946e+00,  4.7711173e-01, -5.4839104e-01],
    [-1.1077980e+00, -1.5907243e-02,  7.5840425e-01, -5.4839104e-01,  1.1870452e+01]
])
p = np.array([-0.17293791,  0.02827822,  0.6870698,  -0.11809217,  0.16456106])
nx = A.shape[0]; nu = B.shape[1]
Q_xx = Q[:nx, :nx]; p_x  = p[:nx]
N = 10

def mpc_control(x0):
    x = cp.Variable((nx, N + 1))
    u = cp.Variable((nu, N))
    cost = 0
    constr = [x[:, 0] == x0]
    for k in range(N):
        constr += [x[:, k + 1] == A @ x[:, k] + B @ u[:, k]]
        xu = cp.hstack([x[:, k], u[:, k]])
        cost += 0.5 * cp.quad_form(xu, Q) + p @ xu
        constr += [u[0, k] <= MAX_THROTTLE, u[0, k] >= 0.0]
        constr += [u[1, k] <=  STEER_LIMIT, u[1, k] >= -STEER_LIMIT]
    cost += 0.5 * cp.quad_form(x[:, N], Q_xx) + p_x @ x[:, N]
    prob = cp.Problem(cp.Minimize(cost), constr)
    prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)
    if prob.status not in ["optimal", "optimal_inaccurate"]:
        raise ValueError(f"MPC failed: {prob.status}")
    u0 = u[:, 0].value
    return np.asarray(u0).reshape(-1)

def build_mpc_state(wps_ego, cur_speed_mps, tgt_speed_mps):
    if wps_ego is None or len(wps_ego) == 0:
        return np.zeros(3, dtype=np.float32)
    idx = min(max(LOOKAHEAD_INDEX, 0), len(wps_ego)-1)
    x_look, y_look = float(wps_ego[idx, 0]), float(wps_ego[idx, 1])
    if x_look < 1.0 and len(wps_ego) >= 2:
        x_look, y_look = float(wps_ego[-1, 0]), float(wps_ego[-1, 1])
    e_y = float(np.clip(y_look, -5.0, 5.0))
    e_psi = float(np.clip(math.atan2(y_look, max(1e-3, x_look)), -np.pi/2, np.pi/2))
    e_v = float(np.clip(tgt_speed_mps - cur_speed_mps, -10.0, 10.0))
    return np.array([e_y, e_psi, e_v], dtype=np.float32)

def apply_vehicle_control(vehicle, u, brake_prob, cur_speed_mps, prev_throttle):
    thr = float(np.clip(u[0], 0.0, MAX_THROTTLE)) * THROTTLE_GAIN
    thr = float(np.clip(thr, 0.0, MAX_THROTTLE))
    steer = float(np.clip(u[1], -STEER_LIMIT, STEER_LIMIT))
    brake = 0.0
    if brake_prob > BRAKE_THRESH and cur_speed_mps > 0.2:
        brake = max(brake, 0.5); thr = 0.0
    if cur_speed_mps > SPEED_MAX_MPS:
        overshoot = cur_speed_mps - SPEED_MAX_MPS
        brake = max(brake, float(np.clip(0.2 + 0.3*overshoot, 0.3, 1.0))); thr = 0.0
    d = np.clip(thr - prev_throttle, -THROTTLE_SLEW, THROTTLE_SLEW)
    thr = float(np.clip(prev_throttle + d, 0.0, MAX_THROTTLE))
    prev_throttle = thr
    vehicle.apply_control(carla.VehicleControl(throttle=thr, steer=steer, brake=brake))
    return thr, steer, brake, prev_throttle

# ====== 自车前方生成静止 NPC（保留 15 m 前车）======
def spawn_npc_ahead(world, ego, dist_list=(15.0,), hold_still=True):
    lib = world.get_blueprint_library()
    bp_list = lib.filter("vehicle.tesla.model3")
    npc_bp = bp_list[0] if len(bp_list) > 0 else lib.find("vehicle.audi.tt")
    npc_bp.set_attribute("role_name", "npc_ahead")
    m = world.get_map()
    ego_tf = ego.get_transform()
    w0 = m.get_waypoint(ego_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if w0 is None:
        return None
    for d in dist_list:
        wlist = w0.next(float(d))
        if not wlist: continue
        tf = wlist[0].transform
        tf.location.z += 0.3
        npc = world.try_spawn_actor(npc_bp, tf)
        if npc is not None:
            if hold_still:
                npc.set_autopilot(False)
                npc.set_simulate_physics(False)
            print(f"[NPC] Spawned {d:.1f} m ahead (id={npc.id})")
            return npc
    # fallback
    try:
        yaw = math.radians(ego_tf.rotation.yaw)
        fwd = carla.Vector3D(math.cos(yaw), math.sin(yaw), 0.0)
        loc = ego_tf.location + carla.Location(x=fwd.x*15.0, y=fwd.y*15.0, z=0.3)
        tf = carla.Transform(loc, ego_tf.rotation)
        npc = world.try_spawn_actor(npc_bp, tf)
        if npc is not None:
            if hold_still:
                npc.set_autopilot(False)
                npc.set_simulate_physics(False)
            print("[NPC] Fallback spawned.")
            return npc
    except: pass
    print("[NPC] Spawn failed.")
    return None

# ====== 计算“出生点前30m再向右20m”的目标点（世界坐标）======
def compute_target_from_spawn(world, spawn_tf, fwd_m=30.0, right_m=20.0, snap_to_road=True):
    yaw = math.radians(spawn_tf.rotation.yaw)
    fwd   = carla.Vector3D(math.cos(yaw), math.sin(yaw), 0.0)
    right = carla.Vector3D(-math.sin(yaw), math.cos(yaw), 0.0)   # 朝车辆右侧
    loc = spawn_tf.location + carla.Location(x=fwd.x*fwd_m + right.x*right_m,
                                             y=fwd.y*fwd_m + right.y*right_m,
                                             z=spawn_tf.location.z)
    if snap_to_road:
        wp = world.get_map().get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is not None:
            loc = wp.transform.location
    return carla.Location(loc.x, loc.y, loc.z)

# ============================= 主流程 =============================
def main():
    # ---- pygame ----
    pygame.init()
    display = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("RGB | Segmentation | Depth | MPC")
    clock = pygame.time.Clock()
    font_big = pygame.font.Font(None, 48)
    font_small = pygame.font.Font(None, 28)

    # 先校验并加载模型，避免权重错误导致传感器遗留
    model = load_model(CKPT_PATH)

    # ---- CARLA ----
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    TARGET_TOWN = "Town05"
    world = client.get_world()
    cur = world.get_map().name
    if TARGET_TOWN not in cur:
        world = client.load_world(TARGET_TOWN)
        world.wait_for_tick()
        print(f"[Info] Loaded map: {world.get_map().name}")
    bp = world.get_blueprint_library()

    # 车辆
    veh_bp = bp.find("vehicle.lincoln.mkz_2017")
    spawn_tf = world.get_map().get_spawn_points()[0]      # 保存出生位姿
    vehicle = world.try_spawn_actor(veh_bp, spawn_tf) or world.spawn_actor(veh_bp, spawn_tf)

    # 保留：在前方15 m 生成静止车
    npc = spawn_npc_ahead(world, vehicle, dist_list=(15.0,), hold_still=True)

    # ===== 新增：计算“出生点前30m再向右20m”的目标点（世界系）=====
    target_world_loc = compute_target_from_spawn(world, spawn_tf,
                                                 fwd_m=TP_FWD_M, right_m=TP_RIGHT_M,
                                                 snap_to_road=TP_SNAP_TO_ROAD)
    print(f"[TP] world target at ({target_world_loc.x:.2f}, {target_world_loc.y:.2f})")

    # 相机
    cam_bp = bp.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(CAM_W))
    cam_bp.set_attribute("image_size_y", str(CAM_H))
    cam_bp.set_attribute("fov", str(FOV_DEG))
    cam_transform = carla.Transform(carla.Location(x=-1.5, z=2.0))
    camera = world.spawn_actor(cam_bp, cam_transform, attach_to=vehicle)

    shared = {"rgb": None}
    def on_image(img):
        arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
        rgb = arr[:, :, :3][:, :, ::-1].copy()
        shared["rgb"] = rgb
    camera.listen(on_image)

    # EMA
    ema = EMAFilter(decay=EMA_DECAY)

    # 颜色表（语义可视化）
    color_map = {
        0: [0, 0, 0],
        1: [0, 0, 255],
        2: [0, 255, 0],
        3: [255, 0, 0],
        4: [255, 255, 0],
        5: [255, 0, 255],
        6: [0, 255, 255],
    }

    # 目标速度缓升状态
    prev_t = time.time()
    vel0 = vehicle.get_velocity()
    speed0_kmh = 3.6 * (vel0.x**2 + vel0.y**2 + vel0.z**2) ** 0.5
    tgt_speed_filtered = float(np.clip(speed0_kmh/3.6, SPEED_MIN_MPS, SPEED_MAX_MPS))  # m/s

    prev_throttle = 0.0
    reached_flag = False

    try:
        while True:
            clock.tick(30)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return

            frame = shared["rgb"]
            if frame is None:
                pygame.display.flip()
                continue

            # 当前速度
            vel = vehicle.get_velocity()
            speed_kmh = 3.6 * (vel.x**2 + vel.y**2 + vel.z**2) ** 0.5
            speed_mps = speed_kmh / 3.6

            # ====== 与训练一致的裁剪 + 预处理 ======
            frame_crop = apply_training_crop(frame)            # 384×1024
            aug = transform(image=frame_crop)                  # 224×224 + Norm
            inp = aug["image"].unsqueeze(0).to(device)

            # ====== 目标点（喂给模型）：动态 or 固定 ======
            if USE_DYNAMIC_TP:
                tp_ego = world_to_ego(vehicle, target_world_loc)   # (x,y) in ego
                tgt_pt_tensor = torch.tensor([tp_ego], dtype=torch.float32, device=device)
            else:
                tgt_pt_tensor = torch.tensor([(20.0, 0.0)], dtype=torch.float32, device=device)

            # 注意：与老脚本一致，把 km/h 作为 meta 速度输入
            cur_sp_for_meta = torch.tensor([speed_kmh], dtype=torch.float32, device=device)

            # 推理
            with torch.no_grad():
                if USE_AMP:
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        seg_logits, depth_logits, wp_pred, spd_pred, brk_logits = model(inp, tgt_pt_tensor, cur_sp_for_meta)
                else:
                    seg_logits, depth_logits, wp_pred, spd_pred, brk_logits = model(inp, tgt_pt_tensor, cur_sp_for_meta)
            brk_prob = torch.sigmoid(brk_logits)

            # 语义图
            seg_lbl = torch.argmax(seg_logits.squeeze(0), dim=0).cpu().numpy()
            seg_rgb = np.zeros((seg_lbl.shape[0], seg_lbl.shape[1], 3), dtype=np.uint8)
            for k, c in color_map.items():
                seg_rgb[seg_lbl == k] = c
            seg_img = cv2.resize(seg_rgb, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)

            # 深度图
            if depth_logits is not None:
                depth_cls = torch.argmax(depth_logits.squeeze(0), dim=0).cpu().numpy()
                depth_255 = (depth_cls.astype(np.float32) / (NUM_DEPTH_BINS - 1) * 255.0).astype(np.uint8)
                depth_vis = cv2.applyColorMap(depth_255, cv2.COLORMAP_PLASMA)
                depth_vis = cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB)
                depth_vis = cv2.resize(depth_vis, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
            else:
                depth_vis = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)

            # 顶部 RGB 叠加：模型路点 + 2D 目标点标记
            rgb_vis = frame.copy()   # 1024×512
            wps_ego = wp_pred.squeeze(0).detach().cpu().numpy()
            wps_world_raw = ego_to_world(vehicle, [(float(x), float(y)) for x, y in wps_ego], z_offset=Z_OFFSET)
            wps_world_smooth = ema.update(wps_world_raw)
            K = get_camera_K(camera)
            W2C = world_to_camera_matrix(camera)
            pix = project_world_to_image(K, W2C, wps_world_smooth)
            draw_waypoints_on_rgb(rgb_vis, pix, draw_ids=True, smooth=True, color=(0,255,0))

            # 画目标点（屏幕坐标，不会触发泛光）
            tp_pix = project_world_to_image(K, W2C, [(target_world_loc.x, target_world_loc.y, target_world_loc.z + 1.0)])
            if tp_pix[0] is not None:
                u, v = tp_pix[0]
                cv2.circle(rgb_vis, (u, v), 10, (0, 255, 255), 2)
                cv2.putText(rgb_vis, "TP", (u+8, v-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2, cv2.LINE_AA)

            # 显示前缩放
            rgb_vis_disp = cv2.resize(rgb_vis, (RGB_DISP_W, RGB_DISP_H), interpolation=cv2.INTER_AREA)

            # =========== 控制 ===========
            throttle_cmd = 0.0; steer_cmd = 0.0; brake_cmd = 0.0
            if AUTO_DRIVE:
                now = time.time()
                dt = max(1e-3, now - prev_t); prev_t = now

                model_tgt_mps = float(spd_pred.item())  # 若模型输出为 km/h 请改 /3.6
                desired_tgt = (float(np.clip(model_tgt_mps, SPEED_MIN_MPS, SPEED_MAX_MPS))
                               if USE_MODEL_SPEED else SPEED_SET_MPS)
                max_step = SPEED_RAMP_A * dt
                tgt_speed_filtered += float(np.clip(desired_tgt - tgt_speed_filtered, -max_step, max_step))
                tgt_speed_filtered = float(np.clip(tgt_speed_filtered, SPEED_MIN_MPS, SPEED_MAX_MPS))

                brake_prob = float(brk_prob.item())
                x0 = build_mpc_state(wps_ego, cur_speed_mps=speed_mps, tgt_speed_mps=tgt_speed_filtered)
                try:
                    u0 = mpc_control(x0)
                except Exception as e:
                    print(f"[Warn] MPC failed: {e}. Use fallback.")
                    e_y, e_psi, e_v = x0.tolist()
                    u0 = np.array([
                        np.clip(0.05 + 0.08*e_v, 0.0, MAX_THROTTLE),
                        np.clip(0.8*e_psi, -STEER_LIMIT, STEER_LIMIT)
                    ], dtype=np.float32)
                throttle_cmd, steer_cmd, brake_cmd, prev_throttle = apply_vehicle_control(
                    vehicle, u0, brake_prob=brake_prob, cur_speed_mps=speed_mps, prev_throttle=prev_throttle
                )

            # ---------- Pygame 显示 ----------
            rgb_surface   = to_surface(rgb_vis_disp)
            seg_surface   = to_surface(seg_img)
            depth_surface = to_surface(depth_vis)
            display.blit(rgb_surface, (0, 0))
            display.blit(seg_surface, (0, 360))
            display.blit(depth_surface, (480, 360))

            # 是否到达目标点（世界系）
            ego_loc = vehicle.get_transform().location
            dist_to_tp = math.hypot(ego_loc.x - target_world_loc.x, ego_loc.y - target_world_loc.y)
            reached_flag = reached_flag or (dist_to_tp < TP_REACHED_RADIUS)

            # 文本信息
            display.blit(font_big.render(f"Speed: {speed_kmh:.1f} km/h", True, (255,255,255)), (20, 10))
            display.blit(font_small.render(f"Speed limit: {SPEED_MIN_KMH:.0f}~{SPEED_MAX_KMH:.0f} km/h", True, (255,255,255)), (20, 60))
            display.blit(font_small.render(f"Desired (m/s): {tgt_speed_filtered:.2f}", True, (255,255,255)), (20, 90))
            display.blit(font_small.render(f"Brake prob: {brake_prob:.2f}", True, (255,255,255)), (20, 120))
            display.blit(font_small.render(f"TP dist: {dist_to_tp:.1f} m  Reached: {reached_flag}", True, (255,255,0)), (20, 145))
            if AUTO_DRIVE:
                display.blit(font_small.render(f"MPC Throttle: {throttle_cmd:.2f}", True, (0,255,0)), (20, 175))
                display.blit(font_small.render(f"MPC Steer: {steer_cmd:.2f}", True, (0,255,0)), (20, 200))
                display.blit(font_small.render(f"MPC Brake: {brake_cmd:.2f}", True, (0,255,0)), (20, 225))
            else:
                display.blit(font_small.render("Manual: WASD/SPACE", True, (255,255,0)), (20, 175))

            pygame.display.flip()

    finally:
        try: camera.stop()
        except: pass
        try:
            if npc is not None: npc.destroy()
        except: pass
        try: vehicle.destroy()
        except: pass
        pygame.quit()

if __name__ == "__main__":
    main()