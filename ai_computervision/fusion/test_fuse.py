"""Kiem thu tong hop (khong can board): python test_fuse.py"""
import math
import numpy as np
import cv2
import fuse_lane as fl   # phai import truoc: no them duong dan toi lane_post.py cua TV2
import lane_post as lp

LC = lp.LaneConfig()
X0, Y0 = LC.W * 0.5, LC.H * 0.5


def peak(x_bot, x_top, votes):
    th, rho = lp.line_from_endpoints(x_bot, x_top, LC.y_bot, LC.y_top, X0, Y0)
    th_i = int(round(th)) % 180
    ad = int(round(rho / 2.0)) + lp.RHO_OFF
    return (votes << 18) | (ad << 8) | th_i


def xline(xb, xt, y):
    return xt + (y - LC.y_top) * (xb - xt) / (LC.y_bot - LC.y_top)


def make_pred(L, R, y_from=360, adj=True, obstacle=None):
    """Mat na luoi 320x640: ego = giua duong trai L=(xb,xt) va phai R=(xb,xt); lan ke class 3; con lai duong = 1."""
    p = np.zeros((fl.NET_H, fl.NET_W), np.uint8)
    p[int(330 / fl.SY):] = 1
    for r in range(int(y_from / fl.SY), fl.NET_H):
        y = (r + 0.5) * fl.SY
        xl, xr = xline(*L, y) / fl.SX, xline(*R, y) / fl.SX
        if adj:
            p[r, max(0, int(xl - 280 / fl.SX)):max(0, int(xl))] = 3
            p[r, min(fl.NET_W, int(xr)):min(fl.NET_W, int(xr + 280 / fl.SX))] = 3
        p[r, max(0, int(round(xl))):min(fl.NET_W, int(round(xr)))] = 2
    if obstacle:
        x0, x1, y0, y1 = obstacle
        p[int(y0 / fl.SY):int(y1 / fl.SY), int(x0 / fl.SX):int(x1 / fl.SX)] = 0
    return p


L_TRUE, R_TRUE = (330.0, 591.0), (1050.0, 704.0)
peaks_good = [peak(*L_TRUE, 300), peak(*R_TRUE, 300)]
def pad(p): return p + [0] * (16 - len(p))


def run():
    cfg = fl.FuseConfig()
    ai = fl.AIMask(make_pred(L_TRUE, R_TRUE))
    # A. hai ben deu dung va khop AI -> giu nguyen Hough
    base = lp.detect_ego_lane(pad(peaks_good), LC)
    r = fl.fuse_frame(pad(peaks_good), ai, cfg, LC)
    assert base['status'] == 'both' and r['status'] == 'both', (base['status'], r['status'])
    assert r['src_left'] == 'hough' and r['src_right'] == 'hough' and not r['changed'], r
    assert abs(r['lane_center_bot'] - base['lane_center_bot']) < 1e-6
    print(f"A khop AI: giu Hough, offset {r['offset_px']:+.1f}px, conf {r['confidence']:.2f}")

    # B. vet nut/rao gia manh gan tam: lane_post chon sai, AI sua
    fake = peak(560.0, 640.0, 450)
    pk = pad(peaks_good + [fake])
    base = lp.detect_ego_lane(pk, LC)
    r = fl.fuse_frame(pk, ai, cfg, LC, base=base)
    print(f"B duong gia: lane_post width {base['lane_width_bot']:.0f}px offset {base['offset_px']:+.0f}  ->  fusion width {r['lane_width_bot']:.0f}px offset {r['offset_px']:+.0f}, nguon {r['src_left']}/{r['src_right']}")
    true_w = R_TRUE[0] - L_TRUE[0]
    assert abs(r['lane_width_bot'] - true_w) < 40, r['lane_width_bot']
    assert abs(base['lane_width_bot'] - true_w) > 100, 'tinh huong kiem thu khong lam lane_post sai: doi duong gia'
    assert r['changed'] and r['src_left'] == 'hough_alt'

    # C. thieu ben phai: Hough chi con ben trai -> AI cho ben phai
    pk = pad([peak(*L_TRUE, 300)])
    base = lp.detect_ego_lane(pk, LC)
    r = fl.fuse_frame(pk, ai, cfg, LC, base=base)
    print(f"C thieu ben phai: lane_post {base['status']} -> fusion {r['status']} nguon {r['src_left']}/{r['src_right']}, "
          f"width {r['lane_width_bot']:.0f}, conf {r['confidence']:.2f}")
    assert base['status'] == 'left_only' and r['status'] == 'both' and r['src_right'] == 'ai'
    assert abs(r['lane_width_bot'] - true_w) < 80 and r['confidence'] <= cfg.ai_conf_cap + 1e-9

    # D. khong co duong nao: Hough lost, AI thay lan -> ca hai ben ao
    base = lp.detect_ego_lane(pad([]), LC)
    r = fl.fuse_frame(pad([]), ai, cfg, LC, base=base)
    print(f"D Hough mat het: lane_post {base['status']} -> fusion {r['status']} nguon {r['src_left']}/{r['src_right']}, conf {r['confidence']:.2f}")
    assert base['status'] == 'lost' and r['status'] == 'both' and r['src_left'] == 'ai' and r['src_right'] == 'ai'

    # E. AI khong thay lan (toan nen): ket qua = lane_post
    empty = fl.AIMask(np.zeros((fl.NET_H, fl.NET_W), np.uint8))
    pk = pad(peaks_good + [fake])
    base = lp.detect_ego_lane(pk, LC)
    r = fl.fuse_frame(pk, empty, cfg, LC, base=base)
    assert not r['ai_ok'] and r['status'] == base['status'] and r['lane_center_bot'] == base['lane_center_bot']
    r2 = fl.fuse_frame(pk, None, cfg, LC, base=base)
    assert not r2['fused'] and r2['lane_center_bot'] == base['lane_center_bot']
    print("E AI khong thay lan / khong co AI: giu nguyen lane_post")

    # F. vat can trong lan (xe truoc)
    ai_o = fl.AIMask(make_pred(L_TRUE, R_TRUE, obstacle=(560, 740, 450, 560)))
    r = fl.fuse_frame(pad(peaks_good), ai_o, cfg, LC)
    assert r['obstacle_in_lane'] and r['status'] == 'both', (r['obstacle_in_lane'], r['status'])
    assert not fl.fuse_frame(pad(peaks_good), ai, cfg, LC)['obstacle_in_lane']
    print("F vat can trong lan: bao dung")

    # G. mat na chi co dai hang (cat tu hau xu ly nhanh) cho cung ket qua voi mat na day du
    row0 = int(round(cfg.band_top / fl.SY)) - 2
    ai_b = fl.AIMask(ai.pred[row0:], row0)
    pk = pad(peaks_good + [fake])
    a = fl.fuse_frame(pk, ai, cfg, LC); b = fl.fuse_frame(pk, ai_b, cfg, LC)
    assert abs(a['lane_center_bot'] - b['lane_center_bot']) < 1e-6 and a['src_left'] == b['src_left']
    print("G mat na dai hang == mat na day du")

    # H. FusedTracker chay nhieu khung, khong loi
    tr = fl.FusedTracker(cfg=LC)
    for k in range(10):
        res = tr.update(pk, ai)
    assert res['status'] == 'both'
    print(f"H tracker 10 khung: {res['status']} off {res['offset_px']:+.1f} conf {res['confidence']:.2f}")

    # I. toc do
    import time
    t = time.perf_counter()
    for _ in range(200):
        fl.fuse_frame(pk, ai, cfg, LC)
    print(f"I thoi gian fuse_frame (PC): {(time.perf_counter() - t) / 200 * 1e3:.2f} ms/khung")
    print('TAT CA DAT')


if __name__ == '__main__':
    run()
