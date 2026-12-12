"""Snap a rough four-click calibration onto the real nut, fret wires and strings.

Clicking four exact points on a small video is hard: in the first real test (2026-12-12) the nut ended up 14 mm
inside the headstock and the grid was skewed, so fingers were judged a fret off. The nut, the metal fret wires and
the strings are the most visible lines in the picture, so we let the picture correct the clicks:

  1. straighten the neck with the rough calibration (world mm -> rectified image, PX px/mm);
  2. find bright thin vertical bars across the board (ridge filter). The nut is the widest bar near u = 0; wires are
     numbered 1, 2, 3 ... in order towards the body, stopping at the first gap (hand, sleeve). Counting instead of
     fitting the 12-TET spacing matters: the rough grid is projectively distorted, so spacings in the rectified
     image do not follow 12-TET, and a spacing fit happily calls the nut "fret 1";
  3. each bar's exact position near the 6th-string edge and near the 1st-string edge gives its tilt;
  4. strings: the six thin horizontal lines near the nut and near the last wire found;
  5. bar x string-6 / string-1 intersections -> image <-> world pairs -> new homography (RANSAC); a second pass from
     the better grid.
"""
import cv2
import numpy as np

from fretcoach import fret_distance

PX = 4.0   # rectified pixels per mm


def _span(u, scale, span0):
    return span0 + 0.35 * u / (scale / 17.817)


def _string_v(s, u, scale, span0):
    sp = _span(u, scale, span0)
    return -(sp - span0) / 2 + (6 - s) * sp / 5.0


def _peaks(prof, min_dist, thr):
    """Local maxima above thr, at least min_dist apart (strongest first kept), with their width at half height."""
    idx = [i for i in range(2, len(prof) - 2)
           if prof[i] >= thr and prof[i] == prof[max(0, i - min_dist):i + min_dist + 1].max()]
    out = []
    for i in sorted(idx, key=lambda i: -prof[i]):
        if all(abs(i - j) >= min_dist for j, _ in out):
            half = prof[i] / 2
            l = i
            while l > 0 and prof[l] > half:
                l -= 1
            r = i
            while r < len(prof) - 1 and prof[r] > half:
                r += 1
            out.append((i, r - l))
    return sorted(out)


def refine(img, H, scale_mm, span_nut_mm, far_fret=5, passes=2, hand_pts=None, debug=None):
    """img: BGR frame; H: rough image->world homography (world mm: u along the neck from the nut, v across from the
    6th string). Returns (H_new or None, info)."""
    info = {"passes": []}
    Hc = H.copy()
    good = None                       # last pass that passed the checks

    def moved_mm(Ha, Hb):
        """how far the grid at frets 1-3 moves between two models (mm, judged in Hb's world)"""
        us = [float(fret_distance(f, scale_mm)) for f in (0.5, 1.5, 2.5)]
        probe = np.float32([[u, _string_v(s, u, scale_mm, span_nut_mm)] for u in us for s in (6, 1)])
        q = cv2.perspectiveTransform(probe.reshape(-1, 1, 2), np.linalg.inv(Ha))
        return float(np.linalg.norm(cv2.perspectiveTransform(q, Hb).reshape(-1, 2) - probe, axis=1).max())

    u0, v0 = -55.0, -8.0
    u1 = float(fret_distance(far_fret + 2, scale_mm))
    v1 = _span(u1, scale_mm, span_nut_mm) + 8.0
    for p in range(passes):
        T = np.array([[PX, 0, -u0 * PX], [0, PX, -v0 * PX], [0, 0, 1]], float)
        M = T @ Hc                                   # image -> rectified
        Minv = np.linalg.inv(M)
        W, Hh = int((u1 - u0) * PX), int((v1 - v0) * PX)
        gray = cv2.cvtColor(cv2.warpPerspective(img, M, (W, Hh)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        mask = np.zeros(gray.shape, np.uint8)
        if hand_pts is not None and len(hand_pts):
            hp = cv2.perspectiveTransform(np.float32(hand_pts).reshape(-1, 1, 2), M).reshape(-1, 2)
            cv2.fillConvexPoly(mask, cv2.convexHull(hp.astype(np.int32)), 255)
            mask = cv2.dilate(mask, np.ones((31, 31), np.uint8))
        vert = np.maximum(gray - cv2.blur(gray, (25, 1)), 0)   # vertical bright lines (nut, wires)
        horz = np.maximum(gray - cv2.blur(gray, (1, 13)), 0)   # horizontal bright lines (strings)
        vert[mask > 0] = 0
        horz[mask > 0] = 0
        y = lambda v: int((v - v0) * PX)
        u_of = lambda x: x / PX + u0
        rep = {"pass": p}
        # ---- bars across the board: a wire is bright in most rows between the strings -> a low percentile over
        #      rows ignores string crossings and dot inlays (bright in few rows only)
        # widen each row's lines by +-6 px first: in the rough grid the wires are still tilted
        band = cv2.dilate(vert[y(3):y(span_nut_mm - 3)], np.ones((1, 13), np.uint8))
        prof = np.percentile(band, 40, axis=0)
        prof = np.convolve(prof, np.ones(3) / 3, "same")
        med = float(np.median(prof))
        noise = 1.4826 * float(np.median(np.abs(prof - med))) + 1e-3
        top2 = float(np.mean(np.sort(prof)[-3:]))
        pk = _peaks(prof, min_dist=int(4 * PX), thr=max(med + 8 * noise, 0.2 * top2))
        rep["bars"] = len(pk)
        near = [(i, wd) for i, wd in pk if abs(u_of(i)) < 45]
        if not near:
            info["passes"].append(rep)
            info.update(ok=False, why="找不到琴枕（白色那條）：確認琴枕在畫面中、沒有被擋住")
            break
        nut = max(near, key=lambda t: (t[1], prof[t[0]]))[0]      # the nut is the widest bar
        bars = [nut]
        exp_gap = float(fret_distance(1, scale_mm)) * PX
        for i, wd in pk:
            if i <= bars[-1] + 0.5 * exp_gap or len(bars) > far_fret + 1:
                continue
            gap = i - bars[-1]
            # a real wire is one bright line on dark wood: its surroundings (a third of a fret either side) are dark.
            # Texture (a knitted sleeve, skin) is bright all around -> not a wire
            side = int(max(6, (i - bars[-1]) / 3))
            around = np.concatenate([prof[max(0, i - side):max(0, i - 4)], prof[i + 5:i + side]])
            if around.size and prof[i] < 3 * (float(np.median(around)) + noise):
                if i - bars[-1] > 1.3 * exp_gap * 0.5:
                    pass
                continue
            lo_r = 0.65 if len(bars) == 1 else 0.82   # the first gap is only guessed; later ones follow the last
            if lo_r * exp_gap <= gap <= 1.3 * exp_gap:
                bars.append(i)
                exp_gap = gap * 0.95        # 12-TET: each spacing ~5.6 % shorter; perspective covered by the range
            elif gap > 1.3 * exp_gap:
                break                       # hidden wire (hand, sleeve): stop counting here
            else:
                continue                    # too close: texture between wires, skip it
        rep["nut_u_mm"] = round(u_of(nut), 1)
        rep["wires"] = len(bars) - 1
        if len(bars) < 4:
            info["passes"].append(rep)
            info.update(ok=False, why=f"只看到 {len(bars) - 1} 條琴格線（至少要 3 條）：確認第 1–3 格沒有被手或衣袖擋住")
            break
        # ---- strings: in narrow column strips (tilt negligible) find the six rows; then a straight line per
        #      parameter along the neck (robust fit), so a rotated rough grid is fine
        strips = []
        for xc in np.arange(bars[0] + 12, bars[-1] - 8, 16):
            if min(abs(xc - b) for b in bars) < 9:
                continue                                    # a fret wire crosses this strip
            cols = slice(int(xc - 8), int(xc + 8))
            if (mask[:, cols] > 0).mean() > 0.1:
                continue
            rp = np.median(horz[:, cols], axis=1)
            u_true = float(fret_distance(np.interp(xc, bars, np.arange(len(bars))), scale_mm))
            vs = np.array([_string_v(st, u_true, scale_mm, span_nut_mm) for st in range(6, 0, -1)])
            # all (c, k) at once: rows of the six strings for every candidate, score = weakest of the six
            rpm = np.maximum(np.maximum(rp, np.roll(rp, 1)), np.roll(rp, -1))
            C = np.arange(-12, 12.01, 0.25)[:, None, None]
            K = np.arange(0.7, 1.3, 0.01)[None, :, None]
            yy = ((C + K * vs[None, None, :]) - v0) * PX
            okm = (yy.min(axis=2) >= 2) & (yy.max(axis=2) <= len(rp) - 3)
            sc = rpm[np.clip(yy.astype(int), 0, len(rp) - 1)].min(axis=2)
            sc[~okm] = -1e9
            ci, ki = np.unravel_index(int(np.argmax(sc)), sc.shape)
            best = (float(sc[ci, ki]), float(C[ci, 0, 0]), float(K[0, ki, 0]))
            rmed = float(np.median(rp))
            rnoise = 1.4826 * float(np.median(np.abs(rp - rmed))) + 1e-3
            if best[0] > rmed + 3 * rnoise:
                strips.append((float(xc), best[1], best[2]))
        rep["string_strips"] = len(strips)
        lin = None
        if len(strips) >= 4:
            X = np.array(strips)
            keep = np.ones(len(X), bool)
            for _ in range(3):                              # drop strips that disagree with the line fit
                pc = np.polyfit(X[keep, 0], X[keep, 1], 1)
                pk_ = np.polyfit(X[keep, 0], X[keep, 2], 1)
                r = np.abs(np.polyval(pc, X[:, 0]) - X[:, 1]) + 20 * np.abs(np.polyval(pk_, X[:, 0]) - X[:, 2])
                keep = r < max(1.0, 2.5 * np.median(r[keep]))
                if keep.sum() < 4:
                    break
            if keep.sum() >= 4:
                lin = (pc, pk_)
            rep["string_strips_kept"] = int(keep.sum())

        def v_cur(s, x):
            """current-world v of string s at rectified column x"""
            u_true = float(fret_distance(np.interp(x, bars, np.arange(len(bars))), scale_mm))
            if lin is None:
                return _string_v(s, u_of(x), scale_mm, span_nut_mm)
            return np.polyval(lin[0], x) + np.polyval(lin[1], x) * _string_v(s, u_true, scale_mm, span_nut_mm)

        # ---- intersections: each bar near string 6 and near string 1 (tilt), extended to the string rows
        pairs_img, pairs_world = [], []
        for n, xb0 in enumerate(bars):
            u_true = float(fret_distance(n, scale_mm))
            y6, y1 = (v_cur(6, xb0) - v0) * PX, (v_cur(1, xb0) - v0) * PX
            ra = slice(int(y6 + 1), int(y6 + (y1 - y6) * 0.3))
            rb = slice(int(y1 - (y1 - y6) * 0.3), int(y1 - 1))
            lo, hi = int(xb0 - 10), int(xb0 + 11)
            pa, pb = np.median(vert[ra, lo:hi], axis=0), np.median(vert[rb, lo:hi], axis=0)
            if n == 0:
                # the nut is a bar a few mm wide; u = 0 is its board-side edge, where the bright bar ends
                xa_, xb_ = lo + float(np.argmin(np.diff(pa))) + 0.5, lo + float(np.argmin(np.diff(pb))) + 0.5
            else:
                xa_, xb_ = lo + float(np.argmax(pa)), lo + float(np.argmax(pb))
            if abs(xa_ - xb_) > 14:
                continue
            ya, yb = (ra.start + ra.stop) / 2, (rb.start + rb.stop) / 2
            for s, yy in ((6, y6), (1, y1)):
                xx = xa_ + (xb_ - xa_) * (yy - ya) / (yb - ya)
                pairs_img.append(cv2.perspectiveTransform(np.float32([[[xx, yy]]]), Minv).ravel())
                pairs_world.append([u_true, _string_v(s, u_true, scale_mm, span_nut_mm)])
        if debug:
            dv = cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            for i, wd in pk:
                cv2.line(dv, (i, 0), (i, 8), (0, 0, 255), 2)
            for n, b in enumerate(bars):
                cv2.putText(dv, str(n), (b - 4, 24), 0, 0.6, (0, 255, 0), 2)
            for s in range(6, 0, -1):
                cv2.line(dv, (bars[0], int((v_cur(s, bars[0]) - v0) * PX)),
                         (bars[-1], int((v_cur(s, bars[-1]) - v0) * PX)), (255, 0, 255), 1)
            for q in pairs_img:
                r = cv2.perspectiveTransform(np.float32([[q]]), M).ravel().astype(int)
                cv2.circle(dv, tuple(r), 4, (0, 255, 255), 1)
            cv2.imwrite(f"{debug}_pass{p}.jpg", dv)
        rep["pairs"] = len(pairs_img)
        if len(pairs_img) < 8:
            info["passes"].append(rep)
            info.update(ok=False, why="琴格線和弦的位置對不起來")
            break
        Hn, inl = cv2.findHomography(np.float32(pairs_img), np.float32(pairs_world), cv2.RANSAC, 1.5)
        rep["inliers"] = int(inl.sum()) if inl is not None else 0
        info["passes"].append(rep)
        if Hn is None or rep["inliers"] < 6:
            info.update(ok=False, why="琴格線和弦的位置對不起來")
            break
        step = moved_mm(Hn, Hc)
        rep["step_mm"] = round(step, 1)
        if step > (40 if good is None else 8):
            # the first pass may fix a sloppy click (up to 40 mm); later passes only polish. A big jump means
            # wrong lines were picked (texture past the hand): keep the previous result
            info.update(ok=False, why="自動對齊的結果和你點的位置差太多，沒有採用：請重新點四下")
            break
        Hc = good = Hn
        info.pop("why", None)
    if good is None:
        info["ok"] = False
        return None, info
    info["moved_mm_at_fret2"] = round(moved_mm(good, H), 1)
    info["ok"] = True
    info.pop("why", None)
    return good, info
