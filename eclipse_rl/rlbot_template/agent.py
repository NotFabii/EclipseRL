"""The trained agent without PyTorch: turns an RLBot v5 game packet into controls. Needs only numpy.

Supports:
- Models: ActorCritic (MLP, Residual SwiGLU, RMSNorm/LayerNorm, EntityAttentionEncoder) and GRUActorCritic
- Observations: DefaultObs, ExtObs, FrameStackObs, and ModeObs (soccar/hoops/heatseeker/snowday/dropshot/rumble)
- Action parsers: LookupTableAction, MultiDiscreteAction, ContinuousAction, and RumbleAction (with use_item)
- Automatic recurrent hidden-state and frame-stack resets on kickoff/goal/match-reset/round-pause.
"""
import json
import math
import os

import numpy as np

POS, VEL, ANG = 1 / 2300, 1 / 2300, 1 / math.pi

_HOOPS_RIM_Y = 3232.0
_HOOPS_RIM_Z = 365.0
_HS_MAX_SPEED = 4600.0
_HS_GOAL_Y = 5120.0
_HS_GOAL_Z = 350.0
_PUCK_HALF_H = 31.05
_DS_HEX_R = 443.40501

_RESET_PHASES = frozenset(("Countdown", "GoalScored", "Replay", "Paused", "Ended", "Inactive"))


def axes(rotation):
    """Forward and up vector of a car."""
    cp, sp = math.cos(rotation.pitch), math.sin(rotation.pitch)
    cy, sy = math.cos(rotation.yaw), math.sin(rotation.yaw)
    cr, sr = math.cos(rotation.roll), math.sin(rotation.roll)
    return (cp * cy, cp * sy, sp), (-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr)


def vec(v):
    return v.x, v.y, v.z


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _apply_norm(x, kind, w, b):
    if kind == "layernorm":
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return ((x - mean) / np.sqrt(var + 1e-5) * w + b).astype(np.float32)
    if kind == "rmsnorm":
        return (x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6) * w).astype(np.float32)
    return x


def _apply_act(x, act):
    if act == "relu":
        return np.maximum(x, 0.0)
    if act == "silu":
        return (x * _sigmoid(x)).astype(np.float32)
    if act == "gelu":
        return (0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))).astype(np.float32)
    if act == "tanh":
        return np.tanh(x).astype(np.float32)
    return x


def _build_dropshot_tiles():
    """Exact 140 hex floor tile centers (70 blue y<0, 70 orange y>0) and 180-deg mirror index."""
    dx = 768.0
    dy = dx * math.sqrt(3.0) * 0.5
    row_counts = (13, 12, 11, 10, 9, 8, 7)
    pts = []
    for side in (0, 1):
        sgn = -1.0 if side == 0 else 1.0
        for r, cnt in enumerate(row_counts):
            cy = sgn * (r + 0.5) * dy
            for c in range(cnt):
                cx = (c - 0.5 * (cnt - 1)) * dx
                pts.append((cx, cy))
    pos = np.array(pts, dtype=np.float32)
    d = np.abs(pos[:, None, :] + pos[None, :, :]).sum(axis=-1)
    mirror = d.argmin(axis=1)
    return pos, mirror


class Agent:
    def __init__(self, folder: str):
        with open(os.path.join(folder, "agent.json"), encoding="utf-8") as f:
            self.info = json.load(f)
        with np.load(os.path.join(folder, "policy.npz")) as data:
            self.data = {k: data[k] for k in data.files}

        self.table = self.data.get("actions")
        self.pads = self.data["pads"]
        self.blocks = self.info.get("blocks")
        if self.blocks is None:
            self.layers = [(self.data[f"weight{i}"], self.data[f"bias{i}"]) for i in range(self.info["layers"])]
            self.norms = [(self.data[f"norm_w{i}"], self.data[f"norm_b{i}"] if f"norm_b{i}" in self.data else None)
                          for i in range(self.info["layers"] - 1) if f"norm_w{i}" in self.data]

        self.arch = self.info.get("arch", "actor_critic")
        self.gru = self.info.get("gru")
        self.attention = self.info.get("attention")
        self.action_spec = self.info.get("action") or {"kind": "lookup", "control_dim": 8, "n_actions": 90}
        self.control_dim = int(self.action_spec.get("control_dim", 8))
        self.prev_action_dim = int(self.info.get("prev_action_dim", 8))
        self.mask_actions = bool(self.info.get("mask_actions", False))
        self.max_team = int(self.info["max_team_size"])
        self.obs_kind = self.info.get("obs", "default")
        self.frame_stack = max(1, int(self.info.get("frame_stack", 1)))
        self.mode = str(self.info.get("mode", "soccar")).lower()
        self.mode_obs = self.info.get("mode_obs")
        self.mode_extra_dim = int(self.mode_obs["extra_dim"]) if isinstance(self.mode_obs, dict) else 0
        car_w = 26 if self.obs_kind == "ext" else 19
        self.base_dim = int(self.info.get("base_dim", 9 + self.prev_action_dim + 34 + car_w * 2 * self.max_team))
        self.frame_dim = int(self.info.get("frame_dim", self.base_dim + self.mode_extra_dim))
        self.activation = self.info.get("activation", "relu")
        self.norm = self.info.get("norm", "none")
        self.random = np.random.default_rng()
        self.pad_order = None
        self.pad_order_mirrored = None
        self._ds_tile_pos = None
        self._ds_mirror_idx = None
        if self.mode == "dropshot" or (isinstance(self.mode_obs, dict) and self.mode_obs.get("mode") == "dropshot"):
            self._ds_tile_pos, self._ds_mirror_idx = _build_dropshot_tiles()
        self.start()

    def reset_hidden(self):
        """Zero out GRU hidden state (no-op for stateless MLP models)."""
        if self.gru is not None:
            self.gru_hidden = np.zeros((int(self.gru["num_layers"]), int(self.gru["hidden_size"])), dtype=np.float32)
        else:
            self.gru_hidden = None

    def reset_frame_stack(self):
        """Clear FrameStackObs ring buffer so the next observation repeats across all k slots."""
        self._frame_buf = None
        self._frame_ptr = 0

    def start(self):
        """Called at every kickoff / goal / match reset / round pause."""
        self.controls = np.zeros(self.control_dim, np.float32)
        self.next_frame = None
        self._last_frame = None
        self._last_phase = None
        self._last_scores = None
        self._last_touch_sec = -1.0
        self._last_touch_team = -1
        self.reset_hidden()
        self.reset_frame_stack()

    def set_field(self, field_info):
        """RLBot lists the boost pads in its own order: find the training order by position."""
        pads_in = getattr(field_info, "boost_pads", None) or []
        there = np.array([(p.location.x, p.location.y) for p in pads_in], np.float32).reshape(-1, 2)
        strict_soccar = self.mode in ("soccar", "heatseeker", "snowday", "rumble")
        if len(there) == 0:
            if strict_soccar:
                raise RuntimeError(f"this map has 0 boost pads instead of {len(self.pads)}; use a standard Soccar map")
            # Dropshot or custom map with no boost pads -> safely zero-filled
            self.pad_order = np.full(len(self.pads), -1, dtype=np.int64)
            self.pad_order_mirrored = np.full(len(self.pads), -1, dtype=np.int64)
            return

        dist = np.linalg.norm(self.pads[:, None, :2] - there[None], axis=-1)
        dist_m = np.linalg.norm(-self.pads[:, None, :2] - there[None], axis=-1)
        if strict_soccar:
            if len(there) < len(self.pads):
                raise RuntimeError(f"this map has {len(there)} boost pads instead of {len(self.pads)}; use a standard Soccar map")
            if dist.min(1).max() > 200:
                raise RuntimeError("the boost pads are not where they are on a standard Soccar map")
            self.pad_order = dist.argmin(1)
            self.pad_order_mirrored = dist_m.argmin(1)
        else:
            # Extra modes (Hoops / Dropshot / custom): map matching pads safely, -1 for absent pads
            best = dist.argmin(1)
            best_m = dist_m.argmin(1)
            self.pad_order = np.where(dist.min(1) <= 300.0, best, -1).astype(np.int64)
            self.pad_order_mirrored = np.where(dist_m.min(1) <= 300.0, best_m, -1).astype(np.int64)

    @staticmethod
    def on_ground(player):
        return str(player.air_state).split(".")[-1] == "OnGround"

    def has_flip(self, player):
        if self.on_ground(player):
            return True
        used = player.has_dodged or player.has_double_jumped
        return not used and (not player.has_jumped or player.dodge_timeout > 0)

    def _observe_mode(self, packet, index, me, ball, turn):
        """Pure-NumPy ModeObs feature extractor matching eclipse_rl.modes_rl.ModeObs."""
        if self.mode_extra_dim <= 0 or not isinstance(self.mode_obs, dict):
            return np.zeros(0, dtype=np.float32)

        mode = str(self.mode_obs.get("mode", self.mode)).lower()
        bp = np.array(vec(ball.location), dtype=np.float32) * turn
        bv = np.array(vec(ball.velocity), dtype=np.float32) * turn
        bw = np.array(vec(ball.angular_velocity), dtype=np.float32) * turn
        cp = np.array(vec(me.physics.location), dtype=np.float32) * turn

        if mode == "hoops":
            opp_rim = np.array((0.0, _HOOPS_RIM_Y, _HOOPS_RIM_Z), dtype=np.float32)
            own_rim = np.array((0.0, -_HOOPS_RIM_Y, _HOOPS_RIM_Z), dtype=np.float32)
            d_co = opp_rim - cp
            d_cw = own_rim - cp
            d_bo = opp_rim - bp
            d_bw = own_rim - bp
            n_co = math.sqrt(max(float(np.dot(d_co, d_co)), 1e-6))
            n_cw = math.sqrt(max(float(np.dot(d_cw, d_cw)), 1e-6))
            n_bo = math.sqrt(max(float(np.dot(d_bo, d_bo)), 1e-6))
            n_bw = math.sqrt(max(float(np.dot(d_bw, d_bw)), 1e-6))
            feats = np.array([
                d_co[0] * POS, d_co[1] * POS, d_co[2] * POS, n_co * POS,
                d_cw[0] * POS, d_cw[1] * POS, d_cw[2] * POS, n_cw * POS,
                d_bo[0] * POS, d_bo[1] * POS, d_bo[2] * POS, n_bo * POS,
                d_bw[0] * POS, d_bw[1] * POS, d_bw[2] * POS, n_bw * POS,
                (float(bp[2]) - _HOOPS_RIM_Z) / 1000.0,
                (float(cp[2]) - _HOOPS_RIM_Z) / 1000.0,
            ], dtype=np.float32)

        elif mode == "heatseeker":
            # 1) Explicit target_team if exposed on packet (0=Blue goal, 1=Orange goal, -1=neutral)
            explicit_tt = getattr(packet, "target_team", None)
            if explicit_tt is not None:
                tt = int(explicit_tt)
                if tt < 0:
                    target_dir = 0.0
                else:
                    target_dir = 1.0 if tt != int(me.team) else -1.0
            else:
                # 2) Infer from latest_touch across players
                best_sec = self._last_touch_sec
                best_team = self._last_touch_team
                for p in getattr(packet, "players", ()):
                    lt = getattr(p, "latest_touch", None)
                    if lt is not None:
                        sec = float(getattr(lt, "game_seconds", 0.0))
                        if sec > best_sec and sec > 0.0:
                            best_sec = sec
                            best_team = int(p.team)
                if best_sec > 0.0 and best_team >= 0:
                    self._last_touch_sec = best_sec
                    self._last_touch_team = best_team
                    target_dir = 1.0 if best_team == int(me.team) else -1.0
                else:
                    # 3) Fallback: infer from canonical ball velocity along Y (+Y = opponent goal)
                    if bv[1] > 150.0:
                        target_dir = 1.0
                    elif bv[1] < -150.0:
                        target_dir = -1.0
                    else:
                        target_dir = 0.0

            is_att = 1.0 if target_dir > 0.5 else 0.0
            is_def = 1.0 if target_dir < -0.5 else 0.0
            spd_ratio = min(max(float(np.linalg.norm(bv)) / _HS_MAX_SPEED, 0.0), 1.5)
            to_opp = np.array((0.0, _HS_GOAL_Y, _HS_GOAL_Z), dtype=np.float32) - bp
            to_own = np.array((0.0, -_HS_GOAL_Y, _HS_GOAL_Z), dtype=np.float32) - bp
            v_opp = float(np.dot(bv, to_opp / max(float(np.linalg.norm(to_opp)), 1.0))) / _HS_MAX_SPEED
            v_own = float(np.dot(bv, to_own / max(float(np.linalg.norm(to_own)), 1.0))) / _HS_MAX_SPEED
            feats = np.array([target_dir, is_att, is_def, spd_ratio, v_opp, v_own], dtype=np.float32)

        elif mode == "snowday":
            spd_xy = math.hypot(float(bv[0]), float(bv[1]))
            if spd_xy > 10.0:
                hx, hy = float(bv[0]) / max(spd_xy, 1.0), float(bv[1]) / max(spd_xy, 1.0)
            else:
                hx, hy = 0.0, 0.0
            feats = np.array([
                hx, hy,
                min(max(spd_xy / 6000.0, 0.0), 1.5),
                min(max(float(bw[2]) / 6.0, -2.0), 2.0),
                min(max(math.hypot(float(bw[0]), float(bw[1])) / 6.0, 0.0), 2.0),
                min(max(float(bw[0]) / 6.0, -2.0), 2.0),
                min(max(float(bw[1]) / 6.0, -2.0), 2.0),
                min(max((float(bp[2]) - _PUCK_HALF_H) / 500.0, 0.0), 4.0),
            ], dtype=np.float32)

        elif mode == "dropshot":
            tiles = getattr(packet, "tiles", None)
            charge = getattr(packet, "ball_charge", None)
            if tiles is None and charge is None:
                feats = np.zeros(22, dtype=np.float32)
            else:
                ch = float(charge) if charge is not None else 0.0
                c0 = min(max(ch * 0.5, 0.0), 1.0)
                c1 = 1.0 if (0.5 <= ch < 1.5) else 0.0
                c2 = 1.0 if (ch >= 1.5) else 0.0
                if tiles is None:
                    feats = np.zeros(22, dtype=np.float32)
                    feats[0], feats[1], feats[2] = c0, c1, c2
                else:
                    if self._ds_tile_pos is None:
                        self._ds_tile_pos, self._ds_mirror_idx = _build_dropshot_tiles()
                    tiles_arr = np.asarray(tiles, dtype=np.float32).reshape(140)
                    t_view = tiles_arr[self._ds_mirror_idx] if int(me.team) == 1 else tiles_arr
                    own_t = t_view[:70]
                    opp_t = t_view[70:]
                    own_pos = self._ds_tile_pos[:70]
                    opp_pos = self._ds_tile_pos[70:]

                    def _zones(t_side, p_side):
                        x = p_side[:, 0]
                        return [
                            float((t_side[x < -1152.0] * 0.5).mean()),
                            float((t_side[np.abs(x) <= 1152.0] * 0.5).mean()),
                            float((t_side[x > 1152.0] * 0.5).mean()),
                        ]

                    def _nearest_hole(t_side, p_side):
                        open_m = t_side >= 1.5
                        if not np.any(open_m):
                            return 0.0, 0.0, 0.0, 0.0, 0.0
                        pts = p_side[open_m]
                        dv = pts - bp[:2]
                        dists = np.linalg.norm(dv, axis=-1)
                        k = int(np.argmin(dists))
                        d = float(dists[k])
                        ux, uy = float(dv[k, 0]) / max(d, 1.0), float(dv[k, 1]) / max(d, 1.0)
                        nd = min(max(d / 6000.0, 0.0), 1.5)
                        over = 1.0 if d <= _DS_HEX_R else 0.0
                        return 1.0, ux, uy, nd, over

                    h_opp, ox, oy, od, over_opp = _nearest_hole(opp_t, opp_pos)
                    h_own, wx, wy, wd, over_own = _nearest_hole(own_t, own_pos)
                    feats = np.array([
                        c0, c1, c2,
                        float((opp_t * 0.5).mean()),
                        float((opp_t >= 1.5).mean()),
                        float((own_t * 0.5).mean()),
                        float((own_t >= 1.5).mean()),
                        *_zones(opp_t, opp_pos),
                        *_zones(own_t, own_pos),
                        h_opp, ox, oy, od * h_opp,
                        h_own, wx, wy, wd * h_own,
                        over_opp - over_own,
                    ], dtype=np.float32)

        elif mode == "rumble":
            # RLBot v5 GamePacket does not expose private Rumble powerup state by default
            has_pwr_attr = getattr(me, "powerup", None) is not None
            if not has_pwr_attr:
                feats = np.zeros(24, dtype=np.float32)
                feats[0] = 1.0
            else:
                feats = np.zeros(24, dtype=np.float32)
                my_pwr = max(0, min(11, int(getattr(me, "powerup", 0))))
                my_tmr = min(max(float(getattr(me, "powerup_timer", 0.0)) / 10.0, 0.0), 1.0)
                my_act = 1.0 if float(getattr(me, "powerup_active", 0.0)) > 0.5 else 0.0
                feats[my_pwr] = 1.0
                feats[12] = my_tmr
                feats[13] = 1.0 if (my_pwr > 0 and my_act == 0.0) else 0.0
                feats[14] = my_act
                feats[15] = my_act * my_tmr

                any_freeze = 0.0
                own_spikes = 0.0
                opp_spikes = 0.0
                mate_has, mate_act = [], []
                opp_has, opp_act, opp_act_tmr = [], [], []
                for pi, p in enumerate(getattr(packet, "players", ())):
                    pwr = max(0, min(11, int(getattr(p, "powerup", 0))))
                    tmr = min(max(float(getattr(p, "powerup_timer", 0.0)) / 10.0, 0.0), 1.0)
                    act = 1.0 if float(getattr(p, "powerup_active", 0.0)) > 0.5 else 0.0
                    if pwr == 8 and act > 0.5:
                        any_freeze = 1.0
                    if pwr == 1 and act > 0.5:
                        if int(p.team) == int(me.team):
                            own_spikes = 1.0
                        else:
                            opp_spikes = 1.0
                    if int(p.team) == int(me.team):
                        if pi != index:
                            mate_has.append(1.0 if pwr > 0 else 0.0)
                            mate_act.append(act)
                    else:
                        opp_has.append(1.0 if pwr > 0 else 0.0)
                        opp_act.append(act)
                        opp_act_tmr.append(act * tmr)

                feats[16] = any_freeze
                feats[17] = own_spikes
                feats[18] = opp_spikes
                feats[19] = float(np.mean(mate_has)) if mate_has else 0.0
                feats[20] = float(np.mean(mate_act)) if mate_act else 0.0
                feats[21] = float(np.mean(opp_has)) if opp_has else 0.0
                feats[22] = float(np.mean(opp_act)) if opp_act else 0.0
                feats[23] = float(np.max(opp_act_tmr)) if opp_act_tmr else 0.0
        else:
            feats = np.zeros(self.mode_extra_dim, dtype=np.float32)

        if len(feats) != self.mode_extra_dim:
            out = np.zeros(self.mode_extra_dim, dtype=np.float32)
            n = min(len(feats), self.mode_extra_dim)
            out[:n] = feats[:n]
            return out
        return feats

    def observe_frame(self, packet, index):
        """Single-frame observation (DefaultObs/ExtObs + optional ModeObs) from own team's view."""
        me = packet.players[index]
        turn = np.array((-1, -1, 1) if me.team == 1 else (1, 1, 1), np.float32)

        def car(p):
            forward, up = axes(p.physics.rotation)
            base = (
                np.multiply(vec(p.physics.location), turn) * POS, np.multiply(forward, turn), np.multiply(up, turn),
                np.multiply(vec(p.physics.velocity), turn) * VEL, np.multiply(vec(p.physics.angular_velocity), turn) * ANG,
                (p.boost * 0.01, self.on_ground(p), self.has_flip(p), p.demolished_timeout >= 0))
            if self.obs_kind == "ext":
                air_state = str(p.air_state).split(".")[-1]
                is_jumping = float(air_state == "Jumping")
                is_flipping = float(air_state == "Dodging")
                has_jumped = float(getattr(p, "has_jumped", False))
                dodge_to = float(getattr(p, "dodge_timeout", 0.0))
                air_t = max(0.0, 1.25 - dodge_to) if (has_jumped and dodge_to > 0.0) else 0.0
                base = base + ((has_jumped, is_jumping, is_flipping, air_t / 1.5, 0.0, 0.0, 0.0),)
            return np.concatenate(base)

        car_w = 26 if self.obs_kind == "ext" else 19

        def group(players, slots):
            """At most `slots` cars, the ones closest to us if there are more. Empty slots are zero."""
            if len(players) > slots:
                here = np.array(vec(me.physics.location))
                near = sorted(range(len(players)), key=lambda i: np.linalg.norm(np.array(vec(players[i].physics.location)) - here))
                players = [players[i] for i in sorted(near[:slots])]
            return [car(p) for p in players] + [np.zeros(car_w)] * (slots - len(players))

        ball = packet.balls[0].physics
        order = self.pad_order_mirrored if me.team == 1 else self.pad_order
        pkt_pads = getattr(packet, "boost_pads", ())
        n_pkt_pads = len(pkt_pads)
        if order is None:
            order = list(range(len(self.pads)))
        pads_obs = []
        for idx in order:
            ii = int(idx)
            if 0 <= ii < n_pkt_pads:
                bp_pad = pkt_pads[ii]
                if self.obs_kind == "ext":
                    pads_obs.append(1.0 if bp_pad.is_active else max(0.0, min(1.0, 1.0 - float(getattr(bp_pad, "timer", 10.0)) * 0.1)))
                else:
                    pads_obs.append(float(bp_pad.is_active))
            else:
                pads_obs.append(0.0)

        mates = [p for i, p in enumerate(packet.players) if i != index and p.team == me.team]
        opponents = [p for p in packet.players if p.team != me.team]
        prev = self.controls[:self.prev_action_dim]
        parts = [
            np.multiply(vec(ball.location), turn) * POS, np.multiply(vec(ball.velocity), turn) * VEL,
            np.multiply(vec(ball.angular_velocity), turn) * ANG, prev,
            pads_obs, car(me),
            *group(mates, self.max_team - 1), *group(opponents, self.max_team),
        ]
        if self.mode_extra_dim > 0:
            parts.append(self._observe_mode(packet, index, me, ball, turn))
        return np.concatenate(parts).astype(np.float32)

    def push_frame(self, frame):
        """Push a single frame into the FrameStackObs ring buffer and return `[oldest, ..., newest]`."""
        frame = np.asarray(frame, dtype=np.float32)
        if self.frame_stack <= 1:
            return frame
        k = self.frame_stack
        if self._frame_buf is None or self._frame_buf.shape != (k, len(frame)):
            self._frame_buf = np.broadcast_to(frame[None, :], (k, len(frame))).copy()
            self._frame_ptr = 1 % k
            return self._frame_buf.reshape(-1).copy()
        slot = self._frame_ptr
        self._frame_buf[slot] = frame
        self._frame_ptr = (slot + 1) % k
        order = [(slot + 1 + i) % k for i in range(k)]
        return self._frame_buf[order].reshape(-1).copy()

    def observe(self, packet, index):
        """Everything from the view of the own team (plus FrameStackObs when frame_stack > 1)."""
        frame = self.observe_frame(packet, index)
        if self.frame_stack > 1:
            return self.push_frame(frame)
        return frame

    def _encode_attention(self, obs):
        d = self.data
        att = self.attention
        dim, heads, car_dim, n_other = att["dim"], att["heads"], att["car_dim"], att["n_other"]
        hd = dim // heads
        ball = obs[0:9]
        prev = obs[9:17]
        pads = obs[17:51]
        self_car = obs[51:51 + car_dim]
        other = obs[51 + car_dim:51 + (1 + n_other) * car_dim].reshape(n_other, car_dim)

        self_tok = (np.concatenate((ball, prev, self_car)) @ d["enc_self_w"].T + d["enc_self_b"])[None, :]
        ball_tok = (ball @ d["enc_ball_w"].T + d["enc_ball_b"])[None, :]
        car_toks = np.concatenate((other, d["enc_car_role"]), axis=-1) @ d["enc_car_w"].T + d["enc_car_b"]
        if "enc_big_pad_w" in d:
            big_tok = (pads[:6] @ d["enc_big_pad_w"].T + d["enc_big_pad_b"])[None, :]
            small_tok = (pads[6:] @ d["enc_small_pad_w"].T + d["enc_small_pad_b"])[None, :]
            pad_toks = np.concatenate((big_tok, small_tok), axis=0)
        else:
            pad_toks = np.concatenate((pads[:, None], d["enc_pad_meta"]), axis=-1) @ d["enc_pad_w"].T + d["enc_pad_b"]

        q_in = np.concatenate((self_tok, ball_tok), axis=0)                   # [2, D]
        kv_in = np.concatenate((self_tok, car_toks, pad_toks), axis=0)        # [L, D]
        L = kv_in.shape[0]
        qn = _apply_norm(q_in, "rmsnorm", d["enc_q_norm_w"], None)
        kvn = _apply_norm(kv_in, "rmsnorm", d["enc_kv_norm_w"], None)

        q = (qn @ d["enc_q_w"].T).reshape(2, heads, hd).transpose(1, 0, 2)    # [H, 2, hd]
        kv = kvn @ d["enc_kv_w"].T
        k = kv[:, :dim].reshape(L, heads, hd).transpose(1, 0, 2)              # [H, L, hd]
        v = kv[:, dim:].reshape(L, heads, hd).transpose(1, 0, 2)              # [H, L, hd]

        scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(hd)                   # [H, 2, L]
        car_empty = np.abs(other).sum(axis=-1) == 0.0
        mask = np.zeros(L, dtype=np.float32)
        mask[1:1 + n_other] = np.where(car_empty, -1e4, 0.0)
        scores = scores + mask[None, None, :]
        scores = scores - scores.max(axis=-1, keepdims=True)
        w_att = np.exp(scores)
        w_att = w_att / w_att.sum(axis=-1, keepdims=True)
        out = (w_att @ v).transpose(1, 0, 2).reshape(2, dim)
        out = q_in + (out @ d["enc_o_w"].T + d["enc_o_b"])
        return _apply_norm(out.reshape(-1), "rmsnorm", d["enc_out_norm_w"], None).astype(np.float32)

    def _run_blocks(self, x):
        d = self.data
        for spec in self.blocks:
            i, kind, nm = spec["idx"], spec["kind"], spec["norm"]
            nw = d.get(f"b{i}_norm_w")
            nb = d.get(f"b{i}_norm_b")
            if kind == "linear":
                x = d[f"b{i}_w"] @ x + d[f"b{i}_b"]
                x = _apply_norm(x, nm, nw, nb)
                x = _apply_act(x, spec["act"])
            elif kind == "res_mlp":
                h = _apply_norm(x, nm, nw, nb)
                h = _apply_act(d[f"b{i}_w"] @ h + d[f"b{i}_b"], spec["act"])
                x = x + h
            elif kind == "swiglu":
                if spec["residual"]:
                    h = _apply_norm(x, nm, nw, nb)
                    gu = d[f"b{i}_gu_w"] @ h + d[f"b{i}_gu_b"]
                    mid = len(gu) // 2
                    h = _apply_act(gu[:mid], "silu") * gu[mid:]
                    x = x + (d[f"b{i}_dn_w"] @ h + d[f"b{i}_dn_b"])
                else:
                    gu = d[f"b{i}_gu_w"] @ x + d[f"b{i}_gu_b"]
                    mid = len(gu) // 2
                    h = _apply_act(gu[:mid], "silu") * gu[mid:]
                    x = _apply_norm(h, nm, nw, nb)
        return x.astype(np.float32)

    def _gru_step(self, x):
        """Exact PyTorch nn.GRU single-step recurrence in pure NumPy."""
        d = self.data
        num_layers = int(self.gru["num_layers"])
        H = int(self.gru["hidden_size"])
        if self.gru_hidden is None:
            self.reset_hidden()
        cur = x.astype(np.float32)
        next_h = np.empty_like(self.gru_hidden)
        for layer in range(num_layers):
            h_prev = self.gru_hidden[layer]
            gi = d[f"gru_ih_l{layer}"] @ cur + d[f"gru_bih_l{layer}"]
            gh = d[f"gru_hh_l{layer}"] @ h_prev + d[f"gru_bhh_l{layer}"]
            r = _sigmoid(gi[:H] + gh[:H])
            z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
            n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
            cur = ((1.0 - z) * n + z * h_prev).astype(np.float32)
            next_h[layer] = cur
        self.gru_hidden = next_h
        pn = self.gru.get("post_norm", "none")
        if pn != "none":
            cur = _apply_norm(cur, pn, d.get("gru_post_norm_w"), d.get("gru_post_norm_b"))
        return (d["gru_head_w"] @ cur + d["gru_head_b"]).astype(np.float32)

    def _mask_scores(self, scores, obs):
        if not self.mask_actions:
            return scores
        # Newest frame lives at the end of a FrameStackObs vector
        cur_obs = obs[-self.frame_dim:] if (self.frame_stack > 1 and len(obs) >= self.frame_dim) else obs
        if len(cur_obs) < 69:
            return scores
        no_boost = cur_obs[66] <= 1e-5
        on_ground = cur_obs[67] > 0.5
        has_flip = cur_obs[68] > 0.5
        on_roof = (cur_obs[59] < 0.0) and (cur_obs[53] < (60.0 / 2300.0))
        no_flip_air = (not on_ground) and (not has_flip) and (not on_roof)

        def _mask_base(sc, spec):
            kind = spec["kind"]
            if kind == "lookup" and "mask_ground_invalid" in self.data:
                inv = np.zeros_like(sc, dtype=bool)
                if on_ground:
                    inv |= self.data["mask_ground_invalid"]
                elif no_flip_air:
                    inv |= self.data["mask_noflip_invalid"]
                return np.where(inv, -1e4, sc)
            if kind == "multi_discrete" and spec.get("is_default_rl", False) and len(sc) == 21:
                out = sc.copy()
                if on_ground:
                    out[6] = -1e4
                    out[8] = -1e4
                    out[12] = -1e4
                    out[14] = -1e4
                if no_flip_air:
                    out[16] = -1e4
                if spec.get("mask_boost", False) and no_boost:
                    out[18] = -1e4
                return out
            return sc

        kind = self.action_spec["kind"]
        if kind in ("lookup", "multi_discrete"):
            return _mask_base(scores, self.action_spec)
        if kind == "rumble" and self.action_spec.get("factored", True):
            out = scores.copy()
            out[:-2] = _mask_base(out[:-2], self.action_spec["base"])
            return out
        return scores

    def policy(self, obs):
        """Scores/parameters of all actions. Advances GRU hidden state when using GRUActorCritic."""
        obs = np.asarray(obs, dtype=np.float32)
        if self.gru is not None:
            x = self._run_blocks(obs) if self.blocks else obs
            scores = self._gru_step(x)
            return self._mask_scores(scores, obs)

        x = self._encode_attention(obs) if self.attention is not None else obs
        if self.blocks is not None:
            return self._mask_scores(self._run_blocks(x), obs)

        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i + 1 < len(self.layers):
                if i < len(self.norms):
                    nw, nb = self.norms[i]
                    x = _apply_norm(x, self.norm, nw, nb)
                x = _apply_act(x, self.activation)
        return self._mask_scores(x, obs)

    def _sample_categorical(self, logits, deterministic):
        if deterministic:
            return int(np.argmax(logits))
        p = np.exp(logits.astype(np.float64) - float(np.max(logits)))
        p = p / p.sum()
        return int(self.random.choice(len(p), p=p))

    def _decode_spec(self, scores, spec, deterministic):
        kind = spec["kind"]
        if kind == "lookup":
            idx = self._sample_categorical(scores, deterministic)
            return self.table[idx].astype(np.float32)

        if kind == "multi_discrete":
            sizes = spec["branch_sizes"]
            values = spec["branch_values"]
            ctl = np.empty(len(sizes), dtype=np.float32)
            off = 0
            for i, sz in enumerate(sizes):
                lg = scores[off:off + sz]
                a = self._sample_categorical(lg, deterministic)
                ctl[i] = values[i][a]
                off += sz
            return ctl

        if kind == "continuous":
            d = int(spec["action_dim"])
            bin_d = int(spec["binary_dims"])
            an_d = int(spec["analog_dims"])
            bin_mode = spec.get("binary_mode", "threshold")
            lmin = float(spec.get("log_std_min", -5.0))
            lmax = float(spec.get("log_std_max", 2.0))
            def_ls = float(spec.get("default_log_std", -0.5))
            eps = float(spec.get("eps", 1e-5))
            u_max = math.atanh(1.0 - eps)

            if len(scores) == 2 * d:
                mean = scores[:d].astype(np.float32)
                log_std = np.clip(scores[d:2 * d].astype(np.float32), lmin, lmax)
            else:
                mean = scores[:d].astype(np.float32)
                log_std = np.full(d, max(lmin, min(lmax, def_ls)), dtype=np.float32)

            if deterministic:
                u = mean
            else:
                u = mean + np.exp(log_std) * self.random.standard_normal(d).astype(np.float32)
            a = np.tanh(np.clip(u, -u_max, u_max)).astype(np.float32)
            if bin_d == 0:
                return np.clip(a, -1.0, 1.0)
            analog = np.clip(a[:an_d], -1.0, 1.0)
            raw_bin = a[an_d:]
            if bin_mode == "threshold":
                binary = (raw_bin > 0.0).astype(np.float32)
            else:
                binary = np.clip(0.5 * (np.clip(raw_bin, -1.0, 1.0) + 1.0), 0.0, 1.0).astype(np.float32)
            return np.concatenate((analog, binary)).astype(np.float32)

        if kind == "rumble":
            factored = bool(spec.get("factored", True))
            base_spec = spec["base"]
            if factored:
                base_ctl = self._decode_spec(scores[:-2], base_spec, deterministic)
                use_item = float(self._sample_categorical(scores[-2:], deterministic))
                return np.append(base_ctl, np.float32(use_item)).astype(np.float32)
            idx = self._sample_categorical(scores, deterministic)
            base_n = int(base_spec["n_actions"])
            base_ctl = self.table[idx % base_n].astype(np.float32)
            use_item = float(idx // base_n)
            return np.append(base_ctl, np.float32(use_item)).astype(np.float32)

        raise ValueError(f"Unsupported action kind: {kind!r}")

    def decode_action(self, scores, deterministic=None):
        """Convert policy output vector into simulator/RLBot controls (8 floats, or 9 for Rumble)."""
        det = self.info["deterministic"] if deterministic is None else bool(deterministic)
        return self._decode_spec(np.asarray(scores, dtype=np.float32), self.action_spec, det)

    def _check_auto_reset(self, packet):
        """Auto-reset hidden state & frame stack on kickoff/goal/match-reset/round-pause.

        Returns True if the match is currently paused/inactive (bot should output zero controls).
        """
        mi = getattr(packet, "match_info", None)
        frame = getattr(mi, "frame_num", None) if mi is not None else None
        raw_phase = getattr(mi, "match_phase", None) if mi is not None else None
        phase = str(raw_phase).split(".")[-1] if raw_phase is not None else None

        teams = getattr(packet, "teams", None)
        scores = tuple(int(getattr(t, "score", 0)) for t in teams) if teams else None

        if phase in _RESET_PHASES:
            self.start()
            self._last_phase = phase
            self._last_frame = frame
            self._last_scores = scores
            return True

        need_reset = False
        if self._last_frame is not None and frame is not None and frame < self._last_frame:
            need_reset = True
        if phase == "Kickoff" and self._last_phase is not None and self._last_phase != "Kickoff":
            need_reset = True
        if scores is not None and self._last_scores is not None and scores != self._last_scores:
            need_reset = True

        if need_reset:
            self.start()

        self._last_frame = frame
        self._last_phase = phase
        self._last_scores = scores
        return False

    def act(self, packet, index):
        """Controls for this packet. Decides every `tick_skip` ticks, as in training, and keeps the keys in between."""
        if self._check_auto_reset(packet):
            return self.controls
        frame = packet.match_info.frame_num
        if self.next_frame is not None and self.next_frame - self.info["tick_skip"] <= frame < self.next_frame:
            return self.controls
        if packet.balls:
            scores = self.policy(self.observe(packet, index))
            self.controls = self.decode_action(scores)
        self.next_frame = frame + self.info["tick_skip"]
        return self.controls
