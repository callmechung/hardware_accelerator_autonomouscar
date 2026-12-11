#!/usr/bin/env python3
"""lane_post.py - PS-side ego-lane post-processing (Step 6C) for Hough v1 peaks.

Implements steps (a)-(f) on the 16 packed 32-bit PEAK words from hough_wrapper:
  word = [28:18] votes (11b) | [17:8] rho_addr (10b) | [7:0] theta (8b)
  rho  = 2.0 * (rho_addr - 367), origin at image center (W/2, H/2).

Can be imported directly in flowa_bringup.ipynb (KV260) or run on PC to preview
on board/data/frame_XX.npz before copying board.zip to the board:
  python board/lane_post.py --data board/data --out board/lane_preview
"""
import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

RHO_OFF = 367


@dataclass
class LaneConfig:
    W: int = 1280
    H: int = 720
    y_top: int = 450
    y_bot: int = 719

    # (a) Decode / angle guards
    min_votes: int = 61           # PS-side vote floor (Hough v1 has no FLOOR register; N_VALID uses its own rule)
    rel_vote_floor: float = 0.12  # looser than PL N_VALID (0.25) so dashed lines survive
    min_horiz_deg: float = 6.0    # drop 84..96 deg (blocks 87..94, keeps 76 & 98..103, avoids cos=0)
    min_vert_deg: float = 10.0    # drop nearly vertical poles 0..9 and 171..179 deg

    # (b) Greedy vote-weighted clustering
    dtheta_max: float = 12.0      # deg from cluster weighted angle
    dx_bot_max: float = 150.0     # px at y_bot (thick/slightly curved lines fan out at bottom)
    dx_top_max: float = 65.0      # px at y_top (tighter near vanishing point)

    # (c)-(d) Geometric, vanishing point & ego-lane constraints
    x_bot_margin: float = 350.0   # allow lines crossing slightly outside [0, W]
    center_margin: float = 160.0  # allow car slightly off-center / lane change
    min_width_px: float = 350.0   # min ego lane width at y_bot
    max_width_px: float = 1600.0  # max ego lane width at y_bot (wide-FOV dashcam + extrapolation below the hood)
    nominal_width_px: float = 850.0
    vp_y_min_frac: float = 0.40   # 288 px at H=720 (BDD horizon ~330..500)
    vp_y_max_frac: float = 0.72   # 518 px at H=720
    vp_x_min_frac: float = 0.30   # 384 px at W=1280 (camera looks along the road)
    vp_x_max_frac: float = 0.70   # 896 px at W=1280
    vp_x_tol_frac: float = 0.20   # confidence: vp_x deviation from W/2 that scores 0
    pair_width_weight: float = 1.0  # pair score: prefer the innermost pair that brackets the vehicle


def unpack_peak(word: int) -> Tuple[int, int, int]:
    """Return (votes, theta_deg, rho_addr) from a 32-bit PEAK register word."""
    w = int(word)
    return (w >> 18) & 0x7FF, w & 0xFF, (w >> 8) & 0x3FF


def x_at_y(rho: float, theta_deg: float, y: float, x0: float, y0: float) -> float:
    rad = math.radians(theta_deg)
    return x0 + (rho - (y - y0) * math.sin(rad)) / math.cos(rad)


def line_from_endpoints(
    x_bot: float, x_top: float, y_bot: float, y_top: float, x0: float, y0: float
) -> Tuple[float, float]:
    """Reconstruct exact (theta_deg in [0, 180), rho) passing through (x_bot, y_bot)-(x_top, y_top)."""
    dx = x_top - x_bot
    dy = y_top - y_bot  # negative
    theta_deg = math.degrees(math.atan2(dx, -dy)) % 180.0
    rad = math.radians(theta_deg)
    rho = (x_bot - x0) * math.cos(rad) + (y_bot - y0) * math.sin(rad)
    return theta_deg, rho


def intersect_lines(
    l_bot: float, l_top: float, r_bot: float, r_top: float, y_bot: float, y_top: float
) -> Optional[Tuple[float, float]]:
    """Intersection (vp_x, vp_y) of two lines defined at y_bot and y_top."""
    denom = (l_top - l_bot) - (r_top - r_bot)
    if abs(denom) < 1e-6:
        return None
    t = (r_bot - l_bot) / denom
    vp_x = l_bot + t * (l_top - l_bot)
    vp_y = y_bot + t * (y_top - y_bot)
    return vp_x, vp_y


def decode_peaks(peaks: Sequence[int], cfg: LaneConfig) -> List[Dict]:
    """Step (a): decode all non-zero PEAK[0..15] words into image-space lines."""
    x0, y0 = cfg.W * 0.5, cfg.H * 0.5
    raw = []
    max_v = 0
    for wd in peaks:
        v, th, ad = unpack_peak(wd)
        if v >= cfg.min_votes:
            max_v = max(max_v, v)
            raw.append((v, th, ad))

    if not raw:
        return []

    v_floor = max(cfg.min_votes, int(round(max_v * cfg.rel_vote_floor)))
    lines = []
    for v, th, ad in raw:
        if v < v_floor:
            continue
        if abs(th - 90.0) < cfg.min_horiz_deg:
            continue
        if th < cfg.min_vert_deg or th > (180.0 - cfg.min_vert_deg):
            continue
        rho = 2.0 * (ad - RHO_OFF)
        xb = x_at_y(rho, float(th), float(cfg.y_bot), x0, y0)
        xt = x_at_y(rho, float(th), float(cfg.y_top), x0, y0)
        if not (-cfg.x_bot_margin <= xb <= cfg.W + cfg.x_bot_margin):
            continue
        lines.append({
            "votes": v,
            "theta": float(th),
            "rho": rho,
            "rho_addr": ad,
            "x_bot": xb,
            "x_top": xt,
            "side": "left" if th < 90.0 else "right",
        })
    lines.sort(key=lambda d: d["votes"], reverse=True)
    return lines


def cluster_lines(lines: List[Dict], cfg: LaneConfig) -> List[Dict]:
    """Step (b): greedy vote-weighted clustering of duplicate peaks belonging to one lane marking."""
    x0, y0 = cfg.W * 0.5, cfg.H * 0.5
    groups: List[List[Dict]] = []
    centers: List[Dict] = []

    for ln in lines:
        best_idx = -1
        best_cost = float("inf")
        for i, c in enumerate(centers):
            if c["side"] != ln["side"]:
                continue
            dth = abs(ln["theta"] - c["theta"])
            dxb = abs(ln["x_bot"] - c["x_bot"])
            dxt = abs(ln["x_top"] - c["x_top"])
            if dth <= cfg.dtheta_max and (dxb <= cfg.dx_bot_max or dxt <= cfg.dx_top_max):
                cost = dth / cfg.dtheta_max + dxb / cfg.dx_bot_max
                if cost < best_cost:
                    best_cost = cost
                    best_idx = i
        if best_idx < 0:
            groups.append([ln])
            centers.append(dict(ln))
        else:
            groups[best_idx].append(ln)
            g = groups[best_idx]
            w_sum = sum(m["votes"] for m in g)
            xb = sum(m["x_bot"] * m["votes"] for m in g) / w_sum
            xt = sum(m["x_top"] * m["votes"] for m in g) / w_sum
            th, rho = line_from_endpoints(xb, xt, cfg.y_bot, cfg.y_top, x0, y0)
            centers[best_idx] = {
                "side": ln["side"],
                "theta": th,
                "rho": rho,
                "x_bot": xb,
                "x_top": xt,
                "votes_sum": w_sum,
                "votes_max": max(m["votes"] for m in g),
                "n_peaks": len(g),
            }

    # Normalize single-member clusters to the same schema
    out = []
    for g, c in zip(groups, centers):
        if "votes_sum" not in c:
            c = {
                "side": c["side"],
                "theta": c["theta"],
                "rho": c["rho"],
                "x_bot": c["x_bot"],
                "x_top": c["x_top"],
                "votes_sum": c["votes"],
                "votes_max": c["votes"],
                "n_peaks": 1,
            }
        out.append(c)
    return out


def _pair_metrics(
    left: Optional[Dict],
    right: Optional[Dict],
    vp: Optional[Tuple[float, float]],
    cfg: LaneConfig,
    ref_width: Optional[float] = None,
) -> Dict:
    """Step (e): compute offset, heading, confidence and status."""
    x0 = cfg.W * 0.5
    w_nom = ref_width if ref_width is not None else cfg.nominal_width_px

    if left is not None and right is not None:
        width = right["x_bot"] - left["x_bot"]
        c_bot = 0.5 * (left["x_bot"] + right["x_bot"])
        c_top = 0.5 * (left["x_top"] + right["x_top"])
        offset = x0 - c_bot  # > 0: vehicle is to the right of lane center
        heading = math.degrees(math.atan2(c_top - c_bot, cfg.y_bot - cfg.y_top))
        v_score = min(1.0, (left["votes_max"] + right["votes_max"]) / 500.0)
        w_err = abs(width - w_nom) / w_nom
        vp_score = 0.0
        if vp is not None:
            vp_score = max(0.0, 1.0 - abs(vp[0] - x0) / (cfg.vp_x_tol_frac * cfg.W))
        conf = max(0.1, min(1.0, 0.4 * v_score + 0.3 * max(0.0, 1.0 - w_err) + 0.3 * vp_score))
        status, lost = "both", False
    elif left is not None:
        width = w_nom
        c_bot = left["x_bot"] + 0.5 * w_nom
        c_top = left["x_top"] + 0.5 * (w_nom * 0.35)
        offset = x0 - c_bot
        heading = math.degrees(math.atan2(left["x_top"] - left["x_bot"], cfg.y_bot - cfg.y_top))
        conf = max(0.1, min(0.5, left["votes_max"] / 500.0))
        status, lost = "left_only", False
    elif right is not None:
        width = w_nom
        c_bot = right["x_bot"] - 0.5 * w_nom
        c_top = right["x_top"] - 0.5 * (w_nom * 0.35)
        offset = x0 - c_bot
        heading = math.degrees(math.atan2(right["x_top"] - right["x_bot"], cfg.y_bot - cfg.y_top))
        conf = max(0.1, min(0.5, right["votes_max"] / 500.0))
        status, lost = "right_only", False
    else:
        return {
            "status": "lost",
            "lane_lost": True,
            "left": None,
            "right": None,
            "vp": None,
            "lane_center_bot": None,
            "lane_width_bot": None,
            "offset_px": None,
            "heading_deg": None,
            "confidence": 0.0,
        }

    return {
        "status": status,
        "lane_lost": lost,
        "left": left,
        "right": right,
        "vp": vp,
        "lane_center_bot": float(c_bot),
        "lane_width_bot": float(width),
        "offset_px": float(offset),
        "heading_deg": float(heading),
        "confidence": float(conf),
    }


def detect_ego_lane(peaks: Sequence[int], cfg: Optional[LaneConfig] = None) -> Dict:
    """Stateless single-frame ego-lane detector (Steps a -> e)."""
    cfg = cfg or LaneConfig()
    x0 = cfg.W * 0.5
    lines = decode_peaks(peaks, cfg)
    clusters = cluster_lines(lines, cfg)

    lefts = [c for c in clusters if c["side"] == "left" and c["x_bot"] <= x0 + cfg.center_margin]
    rights = [c for c in clusters if c["side"] == "right" and c["x_bot"] >= x0 - cfg.center_margin]

    vp_ymin, vp_ymax = cfg.vp_y_min_frac * cfg.H, cfg.vp_y_max_frac * cfg.H
    vp_xmin, vp_xmax = cfg.vp_x_min_frac * cfg.W, cfg.vp_x_max_frac * cfg.W

    # Step (c)-(d): find valid (left, right) pairs intersecting near a plausible vanishing point
    best_pair = None
    best_score = float("inf")
    for l in lefts:
        for r in rights:
            width = r["x_bot"] - l["x_bot"]
            if not (cfg.min_width_px <= width <= cfg.max_width_px):
                continue
            vp = intersect_lines(l["x_bot"], l["x_top"], r["x_bot"], r["x_top"], cfg.y_bot, cfg.y_top)
            if vp is None:
                continue
            if not (vp_xmin <= vp[0] <= vp_xmax and vp_ymin <= vp[1] <= vp_ymax):
                continue
            # Prefer the innermost pair bracketing x0 (ego lane, not the whole road), gently rewarding stronger votes
            center_err = abs(0.5 * (l["x_bot"] + r["x_bot"]) - x0)
            outside_pen = 0.0
            if l["x_bot"] > x0:
                outside_pen += 2.0 * (l["x_bot"] - x0)
            if r["x_bot"] < x0:
                outside_pen += 2.0 * (x0 - r["x_bot"])
            vote_bonus = 0.15 * min(l["votes_max"], r["votes_max"])
            score = 0.5 * center_err + cfg.pair_width_weight * width + outside_pen - vote_bonus
            if score < best_score:
                best_score = score
                best_pair = (l, r, vp)

    if best_pair is not None:
        res = _pair_metrics(best_pair[0], best_pair[1], best_pair[2], cfg)
    else:
        # Fallback: single visible boundary closest to vehicle center
        best_l = min(lefts, key=lambda c: abs(x0 - c["x_bot"])) if lefts else None
        best_r = min(rights, key=lambda c: abs(c["x_bot"] - x0)) if rights else None
        if best_l is not None and best_r is not None:
            # Both existed individually but failed VP/width -> keep the stronger side
            if best_l["votes_max"] >= best_r["votes_max"]:
                best_r = None
            else:
                best_l = None
        res = _pair_metrics(best_l, best_r, None, cfg)

    res["raw_lines"] = lines
    res["clusters"] = clusters
    return res


@dataclass
class LaneTracker:
    """Step (f): EMA temporal smoother with jump gating & brief dropout hold for video."""
    cfg: LaneConfig = field(default_factory=LaneConfig)
    alpha: float = 0.35
    max_hold: int = 5
    max_jump_px: float = 160.0

    _left: Optional[Dict] = None
    _right: Optional[Dict] = None
    _miss_l: int = 0
    _miss_r: int = 0
    _last_width: float = 850.0

    def reset(self) -> None:
        self._left = None
        self._right = None
        self._miss_l = 0
        self._miss_r = 0
        self._last_width = self.cfg.nominal_width_px

    def _blend(self, prev: Optional[Dict], cur: Optional[Dict], miss: int) -> Tuple[Optional[Dict], int]:
        x0, y0 = self.cfg.W * 0.5, self.cfg.H * 0.5
        if cur is None:
            if prev is not None and miss < self.max_hold:
                return prev, miss + 1
            return None, self.max_hold
        if prev is None:
            return dict(cur), 0
        # Gate sudden 1-frame glitches unless we already missed frames
        if miss == 0 and abs(cur["x_bot"] - prev["x_bot"]) > self.max_jump_px:
            return prev, 1
        a = self.alpha
        xb = a * cur["x_bot"] + (1.0 - a) * prev["x_bot"]
        xt = a * cur["x_top"] + (1.0 - a) * prev["x_top"]
        th, rho = line_from_endpoints(xb, xt, self.cfg.y_bot, self.cfg.y_top, x0, y0)
        merged = dict(cur)
        merged.update({"x_bot": xb, "x_top": xt, "theta": th, "rho": rho})
        return merged, 0

    def update(self, peaks: Sequence[int]) -> Dict:
        det = detect_ego_lane(peaks, self.cfg)
        self._left, self._miss_l = self._blend(self._left, det["left"], self._miss_l)
        self._right, self._miss_r = self._blend(self._right, det["right"], self._miss_r)

        vp = None
        if self._left is not None and self._right is not None:
            w = self._right["x_bot"] - self._left["x_bot"]
            if self.cfg.min_width_px <= w <= self.cfg.max_width_px:
                self._last_width = 0.2 * w + 0.8 * self._last_width
                vp = intersect_lines(
                    self._left["x_bot"], self._left["x_top"],
                    self._right["x_bot"], self._right["x_top"],
                    self.cfg.y_bot, self.cfg.y_top,
                )
        res = _pair_metrics(self._left, self._right, vp, self.cfg, ref_width=self._last_width)
        res["raw_lines"] = det["raw_lines"]
        res["clusters"] = det["clusters"]
        return res


def ego_lane_mask(res: Dict, cfg: Optional[LaneConfig] = None) -> np.ndarray:
    """Step (g) helper: binary uint8 (0/1) polygon mask of ego lane for IoU vs DPU FSNet."""
    cfg = cfg or LaneConfig()
    mask = np.zeros((cfg.H, cfg.W), dtype=np.uint8)
    if res["left"] is None or res["right"] is None:
        return mask
    x0, y0 = cfg.W * 0.5, cfg.H * 0.5
    y_draw_top = cfg.y_top
    if res["vp"] is not None:
        y_draw_top = max(cfg.y_top, min(cfg.y_bot - 20, int(round(res["vp"][1])) + 20))
    lx_t = x_at_y(res["left"]["rho"], res["left"]["theta"], y_draw_top, x0, y0)
    rx_t = x_at_y(res["right"]["rho"], res["right"]["theta"], y_draw_top, x0, y0)
    pts = np.array([
        [round(res["left"]["x_bot"]), cfg.y_bot],
        [round(lx_t), y_draw_top],
        [round(rx_t), y_draw_top],
        [round(res["right"]["x_bot"]), cfg.y_bot],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def draw_ego_lane(
    bgr: np.ndarray, res: Dict, cfg: Optional[LaneConfig] = None, show_raw: bool = True
) -> np.ndarray:
    """Overlay raw Hough lines (optional), clustered ego lane polygon, centerline and HUD."""
    cfg = cfg or LaneConfig()
    img = bgr.copy()
    x0, y0 = cfg.W * 0.5, cfg.H * 0.5

    y_draw_top = cfg.y_top
    if res["vp"] is not None:
        y_draw_top = max(cfg.y_top, min(cfg.y_bot - 20, int(round(res["vp"][1])) + 20))

    if show_raw:
        for ln in res.get("raw_lines", []):
            xt = x_at_y(ln["rho"], ln["theta"], y_draw_top, x0, y0)
            cv2.line(img, (int(round(ln["x_bot"])), cfg.y_bot), (int(round(xt)), y_draw_top), (140, 140, 140), 1)

    if res["left"] is not None and res["right"] is not None:
        lx_t = x_at_y(res["left"]["rho"], res["left"]["theta"], y_draw_top, x0, y0)
        rx_t = x_at_y(res["right"]["rho"], res["right"]["theta"], y_draw_top, x0, y0)
        poly = np.array([
            [int(round(res["left"]["x_bot"])), cfg.y_bot],
            [int(round(lx_t)), y_draw_top],
            [int(round(rx_t)), y_draw_top],
            [int(round(res["right"]["x_bot"])), cfg.y_bot],
        ], dtype=np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [poly], (0, 200, 0))
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)

        c_bot = int(round(0.5 * (res["left"]["x_bot"] + res["right"]["x_bot"])))
        c_top = int(round(0.5 * (lx_t + rx_t)))
        cv2.line(img, (c_bot, cfg.y_bot), (c_top, y_draw_top), (0, 255, 255), 2)

    for side, color in (("left", (255, 200, 0)), ("right", (0, 140, 255))):
        ln = res[side]
        if ln is not None:
            xt = x_at_y(ln["rho"], ln["theta"], y_draw_top, x0, y0)
            cv2.line(img, (int(round(ln["x_bot"])), cfg.y_bot), (int(round(xt)), y_draw_top), color, 4)

    if res["vp"] is not None:
        vx, vy = int(round(res["vp"][0])), int(round(res["vp"][1]))
        cv2.drawMarker(img, (vx, vy), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)

    # Vehicle center reference tick at bottom
    cv2.line(img, (int(x0), cfg.y_bot), (int(x0), cfg.y_bot - 30), (255, 255, 255), 2)

    if res["lane_lost"]:
        hud = "LANE LOST"
        hud_col = (0, 0, 255)
    else:
        side_str = "R" if res["offset_px"] >= 0 else "L"
        hud = (
            f"{res['status']} | off {abs(res['offset_px']):.0f}px {side_str} | "
            f"w {res['lane_width_bot']:.0f}px | hdg {res['heading_deg']:+.1f}deg | "
            f"conf {res['confidence']:.2f}"
        )
        hud_col = (0, 255, 0) if res["status"] == "both" else (0, 220, 255)

    cv2.rectangle(img, (10, 10), (760, 52), (0, 0, 0), -1)
    cv2.putText(img, hud, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, hud_col, 2)
    return img


def summary_dict(res: Dict) -> Dict:
    """Compact JSON-serializable summary (strips raw_lines/clusters)."""
    return {
        k: res[k]
        for k in ("status", "lane_lost", "lane_center_bot", "lane_width_bot", "offset_px", "heading_deg", "confidence", "vp")
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Preview Step 6C ego-lane detection on board/data/*.npz")
    ap.add_argument("--data", required=True, help="folder containing meta.json, frame_XX.npz, rgb_XX.png")
    ap.add_argument("--out", default="", help="optional output folder for lane_XX_preview.png")
    a = ap.parse_args()

    data = Path(a.data)
    meta = json.loads((data / "meta.json").read_text())
    cfg = LaneConfig(W=meta["W"], H=meta["H"])
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    for f in meta["frames"]:
        k = f["k"]
        fr = np.load(data / f"frame_{k:02d}.npz")
        res = detect_ego_lane(fr["peaks"], cfg)
        off_s = f"{res['offset_px']:+6.1f}" if res["offset_px"] is not None else "  None"
        w_s = f"{res['lane_width_bot']:6.1f}" if res["lane_width_bot"] is not None else "  None"
        print(
            f"frame {k:02d} {f['name']:28s} {res['status']:10s} "
            f"clusters={len(res['clusters']):2d}  off={off_s}px  w={w_s}px  conf={res['confidence']:.2f}"
        )
        if out:
            bgr = cv2.imread(str(data / f"rgb_{k:02d}.png"))
            cv2.imwrite(str(out / f"lane_{k:02d}_preview.png"), draw_ego_lane(bgr, res, cfg))


if __name__ == "__main__":
    main()