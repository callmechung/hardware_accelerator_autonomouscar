"""Model run on still images (Step 6A, decision 1): T_high by Otsu from the four histogram sources, T_low,
double threshold and hysteresis, side by side. Python model only, no RTL.

A still image has no frame before it, so each image uses the T_high of its own histogram (the IP will use the
T_high of the frame before; see thresh_golden.py).

Usage (from D:\\autocar\\fpga_ip, venv on; needs numpy and Pillow; Matplotlib optional):
    python golden/img_thresh.py --src D:/dataset/bdd100k_seg_v1 --dir build/thresh_img [--max N]
                                [--low 1/2|2/5|1/3] [--hyst K] [--shift 1|2|3] [--tie first|last]
                                [--coef 709|601] [--no-hist] [--save-binary]
    --low    T_low = floor(T_high * a / b)                                          default 1/2
    --hyst   K >= 1: K window stages of hysteresis (the streaming form); 0: exact   default 1
    --shift  bin = value >> shift: 1 -> 766 bins, 2 -> 383, 3 -> 192               default 1
    --tie    Otsu tie rule: first = smallest t (like cv2), last = largest t          default first
  All four defaults are only there to run the model; Step 6A has not decided them.

For every image (in name order): gray -> Sobel -> NMS (bit-exact golden models), then for each of the four
cases of thresh_golden.CASES (sobel_keep0, sobel_drop0, nms_keep0, nms_drop0):
    T_high = Otsu on that case's histogram; T_low = rule of --low
    labels on the NMS output: strong (v > T_high), weak (T_low < v <= T_high)
    edges = hysteresis of the labels (--hyst). This is the binary image of the chain.
Also the exact hysteresis, as a reference: how much of it the K stages keep.

Writes in --dir (made if missing; files of the same name are overwritten):
    thresholds.csv       one line per image: size, zeros (Sobel, NMS), then per case: T_high, T_low, ties,
                         strong, weak, edges (= the binary image), edges_exact
    <name>_edges.png     2 x 3 tiles at half size: colour image | Sobel keep 0 | Sobel drop 0
                                                   NMS output   | NMS keep 0   | NMS drop 0
                         case tiles: white = strong, green = weak kept by the K stages,
                                     orange = weak that only exact hysteresis keeps, dark red = weak dropped
                         the binary image = white + green
    <name>_hist.png      histograms of Sobel L1 and of the NMS output (log scale) with T_high (solid) and
                         T_low (dotted) of the four cases (needs Matplotlib; skipped with --no-hist)
    <name>_<case>.png    the binary image of each case, 0 / 255 (only with --save-binary)
and prints T_high / T_low of every image, then a summary per case.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from thresh_golden import (CASES, LOW_RULES, SHIFTS, STRONG, TIES, WEAK, binarize, chain, hysteresis, nbins,
                           thresholds)
from img_sobel import IMG_EXT
from sobel_golden import L1_MAX

CASE_LABEL = {
    "sobel_keep0": "Sobel L1, keep 0",
    "sobel_drop0": "Sobel L1, drop 0",
    "nms_keep0": "NMS, keep 0",
    "nms_drop0": "NMS, drop 0",
}
COL_STRONG = (255, 255, 255)
COL_KEPT = (60, 220, 60)
COL_EXACT_ONLY = (255, 150, 0)
COL_DROPPED = (130, 30, 30)


# ---------------------------------------------------------------- pictures

def font(size):
    try:
        return ImageFont.load_default(size=size)       # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def tile(img, label, size):
    """img: H x W uint8 (gray) or H x W x 3 uint8 (RGB) -> RGB tile of `size` (w, h), label on top."""
    resample = getattr(Image, "Resampling", Image).BILINEAR
    im = Image.fromarray(img).convert("RGB").resize(size, resample)
    if label:
        d = ImageDraw.Draw(im)
        f = font(max(12, size[1] // 20))
        x0, y0, x1, y1 = d.multiline_textbbox((6, 4), label, font=f)
        d.rectangle((x0 - 4, y0 - 3, x1 + 4, y1 + 3), fill=(0, 0, 0))
        d.multiline_text((6, 4), label, fill=(255, 210, 0), font=f)
    return im


def grid(tiles, cols, legend=""):
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    strip = max(18, h // 14) if legend else 0
    out = Image.new("RGB", (w * cols, h * rows + strip))
    for k, t in enumerate(tiles):
        out.paste(t, ((k % cols) * w, (k // cols) * h))
    if legend:
        ImageDraw.Draw(out).text((8, h * rows + 2), legend, fill=(230, 230, 230), font=font(max(11, strip - 6)))
    return out


def case_picture(lab, edges, exact):
    """Colour picture of the double threshold + hysteresis result of one case (uint8 H x W x 3)."""
    pic = np.zeros(lab.shape + (3,), dtype=np.uint8)
    weak = lab == WEAK
    pic[weak] = COL_DROPPED
    if exact is not None:
        pic[weak & exact] = COL_EXACT_ONLY
    pic[weak & edges] = COL_KEPT
    pic[lab == STRONG] = COL_STRONG
    return pic


# ---------------------------------------------------------------- histogram plot

def plot_hist(path, l1, out, res, shift, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from thresh_golden import histogram

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, src, vals in ((axes[0], "sobel", l1), (axes[1], "nms", out)):
        h = histogram(vals, shift)
        x = np.arange(h.size) << shift
        ax.step(x, np.maximum(h, 0.8), where="post", color="0.3", linewidth=0.8)
        if h[0] > 0:
            ax.plot([0], [h[0]], marker="o", color="0.3", linestyle="none", label=f"bin 0: {int(h[0]):,}")
        for case, col in ((f"{src}_keep0", "tab:red"), (f"{src}_drop0", "tab:blue")):
            t_hi, t_lo = res[case]["T_high"], res[case]["T_low"]
            if t_hi is not None:
                ax.axvline(t_hi, color=col, linestyle="-",
                           label=f"{CASE_LABEL[case]}: T_high = {t_hi}, T_low = {t_lo}")
                ax.axvline(t_lo, color=col, linestyle=":")
        name = "Sobel L1" if src == "sobel" else "NMS output"
        ax.set_yscale("log")
        ax.set_ylabel("pixels per bin")
        ax.set_title(f"{name}: h(0) = {int(np.count_nonzero(vals == 0)):,} of {vals.size:,} pixels", fontsize=10)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=9, loc="upper right")
    axes[1].set_xlabel("value (L1 units; one bin = %d values); solid = T_high, dotted = T_low" % (1 << shift))
    axes[1].set_xlim(0, L1_MAX)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="folder of images (.jpg .jpeg .png .bmp)")
    p.add_argument("--dir", default="build/thresh_img", help="output folder")
    p.add_argument("--max", type=int, default=0, help="at most N images (0 = all)")
    p.add_argument("--low", choices=tuple(LOW_RULES), default="1/2", help="T_low = floor(T_high * a / b)")
    p.add_argument("--hyst", type=int, default=1, help="hysteresis stages K (0 = exact)")
    p.add_argument("--shift", type=int, choices=SHIFTS, default=1, help="bin = value >> shift (1 = 766 bins)")
    p.add_argument("--tie", choices=TIES, default="first")
    p.add_argument("--coef", choices=("709", "601"), default="709")
    p.add_argument("--no-hist", action="store_true", help="do not draw <name>_hist.png")
    p.add_argument("--save-binary", action="store_true", help="also write <name>_<case>.png (0 / 255)")
    a = p.parse_args()
    if a.hyst < 0:
        raise SystemExit("--hyst must be >= 0")

    src = sorted(q for q in Path(a.src).iterdir() if q.suffix.lower() in IMG_EXT)
    if a.max:
        src = src[: a.max]
    if not src:
        print(f"no image in {a.src}")
        return 1
    out_dir = Path(a.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_ok = not a.no_hist
    if hist_ok:
        try:
            import matplotlib                                                # noqa: F401  (optional)
        except ImportError:
            print("Matplotlib not installed: no <name>_hist.png")
            hist_ok = False

    k_txt = "exact" if a.hyst == 0 else f"K = {a.hyst}"
    head = ["image", "width", "height", "zero_sobel", "zero_nms"]
    for c in CASES:
        head += [f"{n}_{c}" for n in ("T_high", "T_low", "ties", "strong", "weak", "edges", "edges_exact")]
    rows, stats = [], {c: [] for c in CASES}
    t0 = time.time()
    print(f"bins = {nbins(a.shift)}, tie = {a.tie}, T_low = {a.low} x T_high, hysteresis {k_txt}")
    print("each cell: T_high / T_low")
    print(f"{'#':>4} {'image':<24}" + "".join(f"{c:>14}" for c in CASES))
    for k, path in enumerate(src):
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int64)
        hgt, w = rgb.shape[:2]
        n_px = w * hgt
        _, l1, out = chain(rgb, a.coef)
        res = {}
        for c, (t_hi, ties) in thresholds(l1, out, a.shift, a.tie).items():
            t_lo, lab, edges = binarize(out, t_hi, a.low, a.hyst)
            exact = edges if a.hyst == 0 else hysteresis(lab, 0)
            res[c] = {"T_high": t_hi, "T_low": t_lo, "ties": ties, "lab": lab, "edges": edges, "exact": exact,
                      "strong": int(np.count_nonzero(lab == STRONG)), "weak": int(np.count_nonzero(lab == WEAK)),
                      "n_edges": int(np.count_nonzero(edges)), "n_exact": int(np.count_nonzero(exact))}
            stats[c].append((t_hi, t_lo, res[c]["n_edges"] / n_px, res[c]["n_edges"] / max(res[c]["n_exact"], 1)))

        row = [path.name, w, hgt, int(np.count_nonzero(l1 == 0)), int(np.count_nonzero(out == 0))]
        for c in CASES:
            r = res[c]
            row += ["none" if r["T_high"] is None else r["T_high"], "none" if r["T_low"] is None else r["T_low"],
                    r["ties"], r["strong"], r["weak"], r["n_edges"], r["n_exact"]]
        rows.append(row)

        size = (max(1, w // 2), max(1, hgt // 2))
        tiles = [tile(rgb.astype(np.uint8), "colour image", size),
                 tile(np.minimum(out, 255).astype(np.uint8), "NMS output, min(value, 255)", size)]
        for c in CASES:
            r = res[c]
            if r["T_high"] is None:
                lab_txt = f"{CASE_LABEL[c]}\nno valid T_high"
            else:
                lab_txt = (f"{CASE_LABEL[c]}: T_high = {r['T_high']}, T_low = {r['T_low']}\n"
                           f"edges = {r['n_edges']:,} ({100 * r['n_edges'] / n_px:.1f}%), "
                           f"{100 * r['n_edges'] / max(r['n_exact'], 1):.0f}% of exact")
            tiles.append(tile(case_picture(r["lab"], r["edges"], None if a.hyst == 0 else r["exact"]), lab_txt, size))
            if a.save_binary:
                Image.fromarray(np.where(r["edges"], 255, 0).astype(np.uint8)).save(out_dir / f"{path.stem}_{c}.png")
        legend = (f"white = strong (> T_high)   green = weak kept by hysteresis ({k_txt})   "
                  f"orange = weak kept only by exact hysteresis   dark red = weak dropped   "
                  f"binary image = white + green")
        grid([tiles[0], tiles[2], tiles[3], tiles[1], tiles[4], tiles[5]], 3, legend).save(
            out_dir / f"{path.stem}_edges.png")
        if hist_ok:
            plot_hist(out_dir / f"{path.stem}_hist.png", l1, out, res, a.shift, f"{path.name}  ({w} x {hgt})")

        cells = "".join(f"{'none' if res[c]['T_high'] is None else str(res[c]['T_high']) + ' / ' + str(res[c]['T_low']):>14}"
                        for c in CASES)
        print(f"{k + 1:>4} {path.name[:24]:<24}{cells}")

    with open(out_dir / "thresholds.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(head)
        wr.writerows(rows)

    print(f"\n{len(rows)} images, {time.time() - t0:.1f} s")
    print(f"{'case':<13} {'T_high med (min..max)':>22} {'T_low med':>10} {'edges, median':>14} "
          f"{'of exact, median':>17}")
    for c in CASES:
        v = [s for s in stats[c] if s[0] is not None]
        if not v:
            print(f"{c:<13} no valid T_high")
            continue
        th = np.array([s[0] for s in v], dtype=np.int64)
        tl = np.array([s[1] for s in v], dtype=np.int64)
        print(f"{c:<13} {f'{int(np.median(th))} ({th.min()}..{th.max()})':>22} {int(np.median(tl)):>10} "
              f"{f'{100 * np.median([s[2] for s in v]):.2f}%':>14} {f'{100 * np.median([s[3] for s in v]):.0f}%':>17}")
    print("edges = pixels of the binary image (share of the frame); of exact = edges / edges of exact hysteresis")
    print(f"written: {out_dir / 'thresholds.csv'}, *_edges.png" + (", *_hist.png" if hist_ok else "")
          + (", *_<case>.png" if a.save_binary else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())