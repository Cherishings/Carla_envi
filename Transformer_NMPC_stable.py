# -*- coding: utf-8 -*-
"""
Swin 感知 + CasADi NMPC（Kinematic Bicycle）+ 路点/转向防抖
- 顶部：RGB 叠加 5 路点与样条
- 左下：语义分割；右下：离散深度
- 控制：CasADi NMPC（带 Δδ/Δa 约束与代价）
- 稳定化：路点“ego中值+EMA -> world EMA”、转向/油门斜率限制、NMPC 降采样
- 速度：目标速度缓升 & 30±2 km/h 速度带 + 超速刹车保护
"""

import os, sys, math, time, collections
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
import casadi as ca  # 需要安装 casadi

# ============================= 可调参数 =============================
CKPT_PATH = "/home/ali_carla/Desktop/Ali/Leader_Board_2/CARLA_Leaderboard_2.0/CARLA_Leaderboard_20/PythonAPI/examples/Swin_WP5_with2DPos_20250818_030444/swin_wp5_best.pth"

# —— 相机与窗口 ——（显存紧张就把分辨率降到 640x240 或 800x300）
CAM_W, CAM_H = 960, 360
FOV_DEG = 90.0
WIN_W, WIN_H = 960, 720
TILE_W, TILE_H = 480, 360

# —— 路点绘制与平滑 —— 
Z_OFFSET = 1.2
EMA_DECAY_WORLD = 0.85         # 世界系 EMA（你原有）
SAMPLES_PER_SEG = 24
USE_AMP = False

# —— 模型/数据设定（需与训练一致） —— 
INPUT_W, INPUT_H = 224, 224
NUM_CLASSES = 7
NUM_DEPTH_BINS = 8
NUM_WAYPOINTS = 5
TARGET_POINT = (90.0, 0.0)

# —— 自动驾驶控制 —— 
AUTO_DRIVE = True
STEER_LIMIT = 0.5              # CARLA steer [-1,1]，此处保守 ±0.5
BRAKE_THRESH = 0.6
LOOKAHEAD_INDEX = 2            # 用第 3 个路点做 NMPC 目标点

# === ① 全局油门限制/缩放 ===
MAX_THROTTLE = 0.35
THROTTLE_GAIN = 1.0

# === ③ 油门斜率限制 ===
THROTTLE_SLEW = 0.03           # 每帧最大变化

# === ⑤ 目标速度“缓升” ===
SPEED_RAMP_A = 1.0             # m/s^2

# === 速度限制（30±2 km/h） ===
USE_MODEL_SPEED = False        # False=固定 30±2；True=用模型速度但仍限带
SPEED_LIMIT_KMH = 30.0
SPEED_BAND_KMH  = 2.0
SPEED_MIN_KMH   = SPEED_LIMIT_KMH - SPEED_BAND_KMH  # 28
SPEED_MAX_KMH   = SPEED_LIMIT_KMH + SPEED_BAND_KMH  # 32
SPEED_SET_KMH   = SPEED_LIMIT_KMH
SPEED_MIN_MPS   = SPEED_MIN_KMH / 3.6
SPEED_MAX_MPS   = SPEED_MAX_KMH / 3.6
SPEED_SET_MPS   = SPEED_SET_KMH / 3.6

# === 路点稳定化（ego 系先稳，再到 world） ===
EGO_EMA_DECAY = 0.85
WP_HIST_LEN   = 6              # 中值滤波窗口（>=3 生效）

# === NMPC 变化率约束/代价（抑制高频） ===
STEER_RATE_MAX = 0.15          # 每步最大 Δδ（CARLA steer）
ACC_RATE_MAX   = 0.6           # 每步最大 Δa（m/s^2）
RATE_W_STEER   = 50.0          # Δδ 代价权重
RATE_W_ACC     =  2.0          # Δa 代价权重

# === 低层转向斜率限制 + 解算降采样 ===
STEER_SLEW     = 0.03          # 每帧 steer 最大变化
UPDATE_EVERY   = 2             # 每 2 帧求解 NMPC

# ============================= 设备与预处理 =============================
torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Info] Using device: {device}")

transform = A.Compose([
    A.Resize(INPUT_H, INPUT_W),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

# ============================= Swin 感知模型（与你原来一致） =============================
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
        enc_channels = [f["num_chs"] for f in self.encoder.feature_info]  # [96,192,384,768]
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
        self.brake_head = nn.Sequential(nn.Linear(d_model, 1), nn.Sigmoid())

    def forward(self, x, target_point, current_speed):
        feats = self.encoder(x)                           # NHWC (timm==1.0.16)
        feats = [f.permute(0,3,1,2).contiguous() for f in feats]  # -> NCHW

        dec_out = self.decoder(feats)
        seg_out = self.seg_head(dec_out)
        seg_out = F.interpolate(seg_out, size=(INPUT_H, INPUT_W), mode='bilinear', align_corners=False)

        depth_out = None
        if self.has_depth:
            depth_out = self.depth_head(dec_out)
            depth_out = F.interpolate(depth_out, size=(INPUT_H, INPUT_W), mode='bilinear', align_corners=False)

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
        waypoints = self.wp_head(dec)          # [B,5,2] (x,y) in ego
        speed = self.speed_head(control_feat)  # 目标速度（假设 m/s）
        brake = self.brake_head(control_feat)  # [0,1]
        return seg_out, depth_out, waypoints, speed, brake

def load_model(ckpt_path):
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

# ============================= 可视化/几何工具 =============================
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
            out.append(None)
            continue
        u = K[0,0] * (y / x) + K[0,2]
        v = K[1,1] * (-z / x) + K[1,2]
        out.append((int(u), int(v)))
    return out

class EMAFilterWorld:
    """世界系路点 EMA（你原有的思路）"""
    def __init__(self, decay=EMA_DECAY_WORLD):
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
        if p is None:
            continue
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

# ============================= 路点时间滤波（在 ego 系） =============================
class WaypointTemporalFilter:
    """对网络预测的 5 个 ego 系路点做：时间中值 + EMA 去抖"""
    def __init__(self, decay=EGO_EMA_DECAY, hist_len=WP_HIST_LEN):
        self.decay = decay
        self.buf = collections.deque(maxlen=hist_len)
        self.state = None  # (5,2)

    def update(self, wps_ego_np):
        wps = np.asarray(wps_ego_np, dtype=np.float32)  # (5,2)
        self.buf.append(wps)
        if len(self.buf) >= 3:
            med = np.median(np.stack(self.buf, axis=0), axis=0)
        else:
            med = wps
        if self.state is None:
            self.state = med
        else:
            self.state = self.decay * self.state + (1.0 - self.decay) * med
        return self.state

# ============================= 你的 NMPC（带 Δ约束/代价） =============================
class KinematicBicycleModel:
    def __init__(self, lf=1.2, lr=1.2, dt=0.1):
        self.lf, self.lr, self.dt = lf, lr, dt

    def step_rk4(self, state, control):
        def f(s, u):
            x, y, psi, v = s[0], s[1], s[2], s[3]
            delta, a = u[0], u[1]
            beta = ca.atan((self.lr * ca.tan(delta)) / (self.lf + self.lr))
            return ca.vertcat(
                v * ca.cos(psi + beta),
                v * ca.sin(psi + beta),
                (v * ca.tan(delta)) / (self.lf + self.lr),
                a
            )
        k1 = f(state, control)
        k2 = f(state + 0.5 * self.dt * k1, control)
        k3 = f(state + 0.5 * self.dt * k2, control)
        k4 = f(state + self.dt * k3, control)
        return state + (self.dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

class NMPCController:
    def __init__(self, model, N=10, dt=0.1):
        self.model = model
        self.N = N
        self.opti = ca.Opti()
        self.X = self.opti.variable(4, N+1)     # [x,y,psi,v]
        self.U = self.opti.variable(2, N)       # [delta, a]
        self.target = self.opti.parameter(4)    # 常量参考
        self.X_init = self.opti.parameter(4)
        self.U_prev = self.opti.parameter(2)    # 上一控制，用于 Δ 代价/约束

        # 代价
        Qx = ca.diag(ca.DM([20, 20, 5, 5]))
        Qu = ca.diag(ca.DM([10, 1]))
        Q_terminal = ca.diag(ca.DM([50, 50, 0, 10]))
        Qr = ca.diag(ca.DM([RATE_W_STEER, RATE_W_ACC]))  # 变化率

        cost = 0
        # k=0 的变化率（相对 U_prev）
        du0 = self.U[:, 0] - self.U_prev
        cost += ca.mtimes([du0.T, Qr, du0])

        for k in range(N):
            dx = self.X[:, k] - self.target
            cost += ca.mtimes([dx.T, Qx, dx]) + ca.mtimes([self.U[:, k].T, Qu, self.U[:, k]])
            x_next = self.model.step_rk4(self.X[:, k], self.U[:, k])
            self.opti.subject_to(self.X[:, k+1] == x_next)
            if k > 0:
                duk = self.U[:, k] - self.U[:, k-1]
                cost += ca.mtimes([duk.T, Qr, duk])

        dxN = self.X[:, -1] - self.target
        cost += ca.mtimes([dxN.T, Q_terminal, dxN])
        self.opti.minimize(cost)

        # 控制幅值约束
        self.opti.subject_to(self.opti.bounded(-STEER_LIMIT, self.U[0, :], STEER_LIMIT))  # delta
        self.opti.subject_to(self.opti.bounded(-1.0,         self.U[1, :], 1.0))          # a

        # 变化率约束
        self.opti.subject_to(self.opti.bounded(-STEER_RATE_MAX, self.U[0, 0] - self.U_prev[0], STEER_RATE_MAX))
        self.opti.subject_to(self.opti.bounded(-ACC_RATE_MAX,   self.U[1, 0] - self.U_prev[1], ACC_RATE_MAX))
        for k in range(1, N):
            self.opti.subject_to(self.opti.bounded(-STEER_RATE_MAX, self.U[0, k] - self.U[0, k-1], STEER_RATE_MAX))
            self.opti.subject_to(self.opti.bounded(-ACC_RATE_MAX,   self.U[1, k] - self.U[1, k-1], ACC_RATE_MAX))

        self.opti.subject_to(self.X[:, 0] == self.X_init)
        self.opti.solver("ipopt", {"ipopt.print_level": 0, "print_time": 0})

    def solve(self, state, target, u_prev):
        self.opti.set_value(self.X_init, state)
        self.opti.set_value(self.target, target)
        self.opti.set_value(self.U_prev, u_prev)
        sol = self.opti.solve()
        return sol.value(self.U[:, 0])  # [delta, a]

# ====== 速度目标计算 ======
def compute_target_speed_mps(model_tgt_mps, cur_filtered_mps, dt):
    if USE_MODEL_SPEED:
        desired = float(np.clip(model_tgt_mps, SPEED_MIN_MPS, SPEED_MAX_MPS))
    else:
        desired = SPEED_SET_MPS
    max_step = SPEED_RAMP_A * dt
    cur_filtered_mps += float(np.clip(desired - cur_filtered_mps, -max_step, max_step))
    cur_filtered_mps = float(np.clip(cur_filtered_mps, SPEED_MIN_MPS, SPEED_MAX_MPS))
    return cur_filtered_mps

# ====== 低层执行：把 NMPC 输出映射到 CARLA 控制，并叠加保护 ======
def apply_vehicle_control_from_nmpc(vehicle, delta, acc, brake_prob, cur_speed_mps, prev_throttle, prev_steer):
    # 转向：先限幅再斜率限制
    steer_cmd_raw = float(np.clip(delta, -STEER_LIMIT, STEER_LIMIT))
    dsteer = np.clip(steer_cmd_raw - prev_steer, -STEER_SLEW, STEER_SLEW)
    steer_cmd = float(np.clip(prev_steer + dsteer, -STEER_LIMIT, STEER_LIMIT))
    prev_steer = steer_cmd

    # 纵向：a -> throttle/brake
    if acc >= 0:
        throttle_cmd = float(np.clip(acc, 0.0, 1.0))
        brake_cmd = 0.0
    else:
        throttle_cmd = 0.0
        brake_cmd = float(np.clip(-acc, 0.0, 1.0))

    # 全局油门上限与缩放
    throttle_cmd = float(np.clip(throttle_cmd, 0.0, MAX_THROTTLE)) * THROTTLE_GAIN
    throttle_cmd = float(np.clip(throttle_cmd, 0.0, MAX_THROTTLE))

    # 刹车头优先
    if brake_prob > BRAKE_THRESH and cur_speed_mps > 0.2:
        brake_cmd = max(brake_cmd, 0.5)
        throttle_cmd = 0.0

    # 超速保护（>上限强制减速）
    if cur_speed_mps > SPEED_MAX_MPS:
        overshoot = cur_speed_mps - SPEED_MAX_MPS
        brake_cmd = max(brake_cmd, float(np.clip(0.2 + 0.3*overshoot, 0.3, 1.0)))
        throttle_cmd = 0.0

    # 油门斜率限制
    dth = np.clip(throttle_cmd - prev_throttle, -THROTTLE_SLEW, THROTTLE_SLEW)
    throttle_cmd = float(np.clip(prev_throttle + dth, 0.0, MAX_THROTTLE))
    prev_throttle = throttle_cmd

    vehicle.apply_control(carla.VehicleControl(
        throttle=float(throttle_cmd),
        steer=float(steer_cmd),
        brake=float(brake_cmd),
        hand_brake=False,
        reverse=False
    ))
    return throttle_cmd, steer_cmd, brake_cmd, prev_throttle, prev_steer

# ============================= 主流程 =============================
def main():
    # ---- pygame ----
    pygame.init()
    display = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("RGB | Segmentation | Depth | NMPC")
    clock = pygame.time.Clock()
    font_big = pygame.font.Font(None, 48)
    font_small = pygame.font.Font(None, 28)

    # ---- CARLA ----
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    TARGET_TOWN = "Town04"
    world = client.get_world()
    curmap = world.get_map().name
    if TARGET_TOWN not in curmap:
        world = client.load_world(TARGET_TOWN)
        world.wait_for_tick()
        print(f"[Info] Loaded map: {world.get_map().name}")
    bp = world.get_blueprint_library()

    # 车辆
    veh_bp = bp.find("vehicle.lincoln.mkz_2017")
    spawn_point = world.get_map().get_spawn_points()[0]
    vehicle = world.try_spawn_actor(veh_bp, spawn_point) or world.spawn_actor(veh_bp, spawn_point)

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
        rgb = arr[:, :, :3][:, :, ::-1].copy()  # BGRA -> RGB
        shared["rgb"] = rgb
    camera.listen(on_image)

    # 模型与滤波器
    model = load_model(CKPT_PATH)
    ema_world = EMAFilterWorld(decay=EMA_DECAY_WORLD)
    wp_filter = WaypointTemporalFilter(decay=EGO_EMA_DECAY, hist_len=WP_HIST_LEN)

    # 颜色表
    color_map = {
        0: [0, 0, 0],
        1: [0, 0, 255],
        2: [0, 255, 0],
        3: [255, 0, 0],
        4: [255, 255, 0],
        5: [255, 0, 255],
        6: [0, 255, 255],
    }

    # NMPC 控制器
    nmpc = NMPCController(KinematicBicycleModel(lf=1.2, lr=1.2, dt=0.1), N=10, dt=0.1)

    # 状态（速度缓升、斜率、降采样）
    prev_t = time.time()
    vel0 = vehicle.get_velocity()
    speed0_mps = float(np.linalg.norm([vel0.x, vel0.y, vel0.z]))
    tgt_speed_filtered = float(np.clip(speed0_mps, SPEED_MIN_MPS, SPEED_MAX_MPS))
    prev_throttle = 0.0
    prev_steer = 0.0
    prev_u = np.zeros(2, dtype=np.float64)  # [delta, a]
    frame_id = 0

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

            # 当前速度与姿态
            vel = vehicle.get_velocity()
            speed_mps = float(np.linalg.norm([vel.x, vel.y, vel.z]))
            speed_kmh = 3.6 * speed_mps
            tf = vehicle.get_transform()
            xw, yw = tf.location.x, tf.location.y
            yaw_rad = math.radians(tf.rotation.yaw)

            # 预处理 & 推理
            aug = transform(image=frame)
            inp = aug["image"].unsqueeze(0).to(device)
            tgt_pt = torch.tensor([TARGET_POINT], dtype=torch.float32, device=device)
            cur_sp_meta = torch.tensor([speed_kmh], dtype=torch.float32, device=device)  # meta 用 km/h 与训练一致

            with torch.no_grad():
                if USE_AMP:
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        seg_logits, depth_logits, wp_pred, spd_pred, brk_pred = model(inp, tgt_pt, cur_sp_meta)
                else:
                    seg_logits, depth_logits, wp_pred, spd_pred, brk_pred = model(inp, tgt_pt, cur_sp_meta)

            # 语义与深度可视化
            seg_lbl = torch.argmax(seg_logits.squeeze(0), dim=0).cpu().numpy()
            seg_rgb = np.zeros((seg_lbl.shape[0], seg_lbl.shape[1], 3), dtype=np.uint8)
            for k, c in color_map.items():
                seg_rgb[seg_lbl == k] = c
            seg_img = cv2.resize(seg_rgb, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)

            if depth_logits is not None:
                depth_cls = torch.argmax(depth_logits.squeeze(0), dim=0).cpu().numpy()
                depth_255 = (depth_cls.astype(np.float32) / (NUM_DEPTH_BINS - 1) * 255.0).astype(np.uint8)
                depth_vis = cv2.applyColorMap(depth_255, cv2.COLORMAP_PLASMA)
                depth_vis = cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB)
                depth_vis = cv2.resize(depth_vis, (TILE_W, TILE_H), interpolation=cv2.INTER_NEAREST)
            else:
                depth_vis = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)

            # ====== 路点：ego 先滤波，再转 world，再 world EMA ======
            wps_ego_raw = wp_pred.squeeze(0).detach().cpu().numpy()              # (5,2)
            wps_ego_smooth = wp_filter.update(wps_ego_raw)                        # ego 中值+EMA
            wps_world_raw = ego_to_world(vehicle, [(float(x), float(y)) for x, y in wps_ego_smooth], z_offset=Z_OFFSET)
            wps_world_smooth = ema_world.update(wps_world_raw)                    # world EMA

            # 顶部 RGB 叠加路点
            rgb_vis = frame.copy()
            K = get_camera_K(camera)
            W2C = world_to_camera_matrix(camera)
            pix = project_world_to_image(K, W2C, wps_world_smooth)
            draw_waypoints_on_rgb(rgb_vis, pix, draw_ids=True, smooth=True, color=(0,255,0))

            # ====== 控制 ======
            frame_id += 1
            throttle_cmd = 0.0
            steer_cmd = 0.0
            brake_cmd = 0.0

            if AUTO_DRIVE:
                # 时间步与目标速度缓升
                now = time.time()
                dt = max(1e-3, now - prev_t)
                prev_t = now
                # 模型速度（假设 m/s；若是 km/h 请改 /3.6）
                model_tgt_mps = float(spd_pred.item())
                tgt_speed_filtered = compute_target_speed_mps(model_tgt_mps, tgt_speed_filtered, dt)
                brake_prob = float(brk_pred.item())

                # 选择“瞄点”做 NMPC 目标位置
                idx = min(max(LOOKAHEAD_INDEX, 0), len(wps_world_smooth)-1)
                gx, gy, _gz = wps_world_smooth[idx]
                desired_yaw = math.atan2(gy - yw, gx - xw)

                # 构造 NMPC 的状态与目标
                state = np.array([xw, yw, yaw_rad, speed_mps], dtype=np.float64)
                target = np.array([gx, gy, desired_yaw, tgt_speed_filtered], dtype=np.float64)

                # 解算降采样
                do_solve = (frame_id % UPDATE_EVERY == 0)
                if do_solve:
                    try:
                        u = nmpc.solve(state, target, prev_u)   # [delta, a]
                        delta, acc = float(u[0]), float(u[1])
                        prev_u = np.array([delta, acc], dtype=np.float64)
                    except Exception as e:
                        print(f"[Warn] NMPC failed: {e}. Use fallback.")
                        # 保底：朝瞄点方向转向，温柔给油（随速度误差）
                        vecx, vecy = gx - xw, gy - yw
                        heading_err = math.atan2(vecy, vecx) - yaw_rad
                        heading_err = (heading_err + math.pi) % (2*math.pi) - math.pi
                        e_v = float(tgt_speed_filtered - speed_mps)
                        delta = np.clip(0.8*heading_err, -STEER_LIMIT, STEER_LIMIT)
                        acc = np.clip(0.2*e_v, -0.5, 0.5)
                        prev_u = np.array([delta, acc], dtype=np.float64)
                else:
                    delta, acc = prev_u[0], prev_u[1]

                # 低层执行（转向/油门斜率、超速/刹车头保护）
                throttle_cmd, steer_cmd, brake_cmd, prev_throttle, prev_steer = apply_vehicle_control_from_nmpc(
                    vehicle, delta, acc, brake_prob, speed_mps, prev_throttle, prev_steer
                )

            else:
                # 键盘（WASD）
                keys = pygame.key.get_pressed()
                ctrl = carla.VehicleControl()
                ctrl.throttle = 0.5 + (0.5 if keys[pygame.K_w] else 0.0)
                ctrl.brake = 1.0 if keys[pygame.K_s] else 0.0
                ctrl.steer = (-0.3 if keys[pygame.K_a] else (0.3 if keys[pygame.K_d] else 0.0))
                ctrl.hand_brake = keys[pygame.K_SPACE]
                vehicle.apply_control(ctrl)
                throttle_cmd, steer_cmd, brake_cmd = ctrl.throttle, ctrl.steer, ctrl.brake

            # ---------- Pygame 显示 ----------
            rgb_surface   = to_surface(rgb_vis)
            seg_surface   = to_surface(seg_img)
            depth_surface = to_surface(depth_vis)

            display.blit(rgb_surface, (0, 0))
            display.blit(seg_surface, (0, 360))
            display.blit(depth_surface, (480, 360))

            display.blit(font_big.render(f"Speed: {speed_kmh:.1f} km/h", True, (255,255,255)), (20, 10))
            display.blit(font_small.render(f"Speed limit: {SPEED_MIN_KMH:.0f}~{SPEED_MAX_KMH:.0f} km/h", True, (255,255,255)), (20, 60))
            display.blit(font_small.render(f"Desired (m/s): {tgt_speed_filtered:.2f}", True, (255,255,255)), (20, 90))
            display.blit(font_small.render(f"Brake prob: {float(brk_pred.item()):.2f}", True, (255,255,255)), (20, 120))
            display.blit(font_small.render(f"NMPC Throttle: {throttle_cmd:.2f}", True, (0,255,0)), (20, 150))
            display.blit(font_small.render(f"NMPC Steer: {steer_cmd:.2f}", True, (0,255,0)), (20, 175))
            display.blit(font_small.render(f"NMPC Brake: {brake_cmd:.2f}", True, (0,255,0)), (20, 200))

            pygame.display.flip()

    finally:
        try: camera.stop()
        except Exception: pass
        try: vehicle.destroy()
        except Exception: pass
        pygame.quit()
        print("[Info] Cleaned up.")

if __name__ == "__main__":
    main()