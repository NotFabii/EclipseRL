"""The trained agent without PyTorch: turns an RLBot game packet into controls. Needs only numpy.

Supports DefaultObs, ExtObs, MLPs (relu/silu/gelu), Residual SwiGLU, RMSNorm/LayerNorm, EntityAttentionEncoder,
and action masking. If you trained with custom observations or actions, adapt Agent.observe() and Agent.act().
"""
import json
import math
import os

import numpy as np

POS, VEL, ANG = 1 / 2300, 1 / 2300, 1 / math.pi


def axes(rotation):
    """Forward and up vector of a car."""
    cp, sp = math.cos(rotation.pitch), math.sin(rotation.pitch)
    cy, sy = math.cos(rotation.yaw), math.sin(rotation.yaw)
    cr, sr = math.cos(rotation.roll), math.sin(rotation.roll)
    return (cp * cy, cp * sy, sp), (-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr)


def vec(v):
    return v.x, v.y, v.z


def _apply_norm(x, kind, w, b):
    if kind == "layernorm":
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + 1e-5) * w + b
    if kind == "rmsnorm":
        return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6) * w
    return x


def _apply_act(x, act):
    if act == "relu":
        return np.maximum(x, 0)
    if act == "silu":
        return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if act == "gelu":
        return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
    return x


class Agent:
    def __init__(self, folder: str):
        with open(os.path.join(folder, "agent.json"), encoding="utf-8") as f:
            self.info = json.load(f)
        with np.load(os.path.join(folder, "policy.npz")) as data:
            self.data = {k: data[k] for k in data.files}
        self.table, self.pads = self.data["actions"], self.data["pads"]
        self.blocks = self.info.get("blocks")
        if self.blocks is None:
            self.layers = [(self.data[f"weight{i}"], self.data[f"bias{i}"]) for i in range(self.info["layers"])]
            self.norms = [(self.data[f"norm_w{i}"], self.data[f"norm_b{i}"] if f"norm_b{i}" in self.data else None)
                          for i in range(self.info["layers"] - 1) if f"norm_w{i}" in self.data]
        self.attention = self.info.get("attention")
        self.mask_actions = bool(self.info.get("mask_actions", False))
        self.max_team = self.info["max_team_size"]
        self.obs_kind = self.info.get("obs", "default")
        self.activation = self.info.get("activation", "relu")
        self.norm = self.info.get("norm", "none")
        self.random = np.random.default_rng()
        self.pad_order = None
        self.start()

    def start(self):
        """At every kickoff."""
        self.controls = np.zeros(8, np.float32)     # throttle steer pitch yaw roll jump boost handbrake
        self.next_frame = None

    def set_field(self, field_info):
        """RLBot lists the boost pads in its own order: find the training order by position."""
        there = np.array([(p.location.x, p.location.y) for p in field_info.boost_pads], np.float32).reshape(-1, 2)
        if len(there) < len(self.pads):
            raise RuntimeError(f"this map has {len(there)} boost pads instead of {len(self.pads)}; use a standard Soccar map")
        dist = np.linalg.norm(self.pads[:, None, :2] - there[None], axis=-1)
        if dist.min(1).max() > 200:
            raise RuntimeError("the boost pads are not where they are on a standard Soccar map")
        self.pad_order = dist.argmin(1)
        self.pad_order_mirrored = np.linalg.norm(-self.pads[:, None, :2] - there[None], axis=-1).argmin(1)

    @staticmethod
    def on_ground(player):
        return str(player.air_state).split(".")[-1] == "OnGround"

    def has_flip(self, player):
        if self.on_ground(player):
            return True
        used = player.has_dodged or player.has_double_jumped
        return not used and (not player.has_jumped or player.dodge_timeout > 0)

    def observe(self, packet, index):
        """Everything from the view of the own team: orange sees the field turned by 180 degrees."""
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
        mates = [p for i, p in enumerate(packet.players) if i != index and p.team == me.team]
        opponents = [p for p in packet.players if p.team != me.team]
        if self.obs_kind == "ext":
            pads_obs = [1.0 if packet.boost_pads[i].is_active else max(0.0, min(1.0, 1.0 - float(getattr(packet.boost_pads[i], "timer", 10.0)) * 0.1))
                        for i in order]
        else:
            pads_obs = [float(packet.boost_pads[i].is_active) for i in order]
        return np.concatenate((
            np.multiply(vec(ball.location), turn) * POS, np.multiply(vec(ball.velocity), turn) * VEL,
            np.multiply(vec(ball.angular_velocity), turn) * ANG, self.controls,
            pads_obs, car(me),
            *group(mates, self.max_team - 1), *group(opponents, self.max_team))).astype(np.float32)

    def _encode_attention(self, obs):
        d = self.data
        att = self.attention
        dim, heads, car_dim, n_other = att["dim"], att["heads"], att["car_dim"], att["n_other"]
        hd = dim // heads
        ball = obs[0:9]
        prev = obs[9:17]
        pads = obs[17:51]
        self_car = obs[51:51 + car_dim]
        other = obs[51 + car_dim:].reshape(n_other, car_dim)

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

    def _mask_scores(self, scores, obs):
        if not self.mask_actions or len(obs) < 69:
            return scores
        on_ground = obs[67] > 0.5
        has_flip = obs[68] > 0.5
        on_roof = (obs[59] < 0.0) and (obs[53] < (60.0 / 2300.0))
        inv = np.zeros_like(scores, dtype=bool)
        if on_ground:
            inv |= self.data["mask_ground_invalid"]
        elif (not has_flip) and (not on_roof):
            inv |= self.data["mask_noflip_invalid"]
        return np.where(inv, -1e4, scores)

    def policy(self, obs):
        """Scores of all actions."""
        x = self._encode_attention(obs) if self.attention is not None else obs
        if self.blocks is not None:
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
            return self._mask_scores(x, obs)

        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i + 1 < len(self.layers):
                if i < len(self.norms):
                    nw, nb = self.norms[i]
                    x = _apply_norm(x, self.norm, nw, nb)
                x = _apply_act(x, self.activation)
        return self._mask_scores(x, obs)

    def act(self, packet, index):
        """Controls for this packet. Decides every `tick_skip` ticks, as in training, and keeps the keys in between."""
        frame = packet.match_info.frame_num
        if self.next_frame is not None and self.next_frame - self.info["tick_skip"] <= frame < self.next_frame:
            return self.controls
        if packet.balls:
            scores = self.policy(self.observe(packet, index))
            if self.info["deterministic"]:
                action = int(scores.argmax())
            else:
                p = np.exp(scores.astype(np.float64) - scores.max())
                action = int(self.random.choice(len(p), p=p / p.sum()))
            self.controls = self.table[action]
        self.next_frame = frame + self.info["tick_skip"]
        return self.controls
