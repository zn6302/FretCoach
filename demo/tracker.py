"""Markerless fretboard tracking for a moving guitar.

The calibration (four clicks) defines the fretboard in a reference frame. Every later frame we estimate the
homography G: reference image -> current image, and the board model becomes H_t = H_ref @ inv(G).

Methods (compared in experiments_shake.py):
  "none"    calibrate once, never update
  "sift"    every frame: SIFT features inside the fretboard (hand removed), matched to the reference, RANSAC
  "orb"     the same with ORB (faster, less distinctive)
  "klt"     Lucas-Kanade optical flow of corner points frame to frame. Each tracked point remembers where it
            was in the *reference* image, so G is always fitted ref -> current directly (no chaining of
            frame-to-frame homographies, which is what makes naive flow trackers drift)
  "hybrid"  klt every frame + SIFT re-anchoring to the reference every `anchor_every` frames or whenever the
            flow looks unhealthy; the anchor replaces the point set with exact reference coordinates
All methods can add a One Euro filter (Casiez et al., CHI 2012) on the four projected board corners, and all
reject implausible homographies (too few inliers, board jumps, board shape distorted) and report `lost`.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

BOARD_POLY_MM = np.float32([[-4, -6], [175, -8], [175, 51], [-4, 49]])  # nut .. ~fret 5, plus a margin


class OneEuro:
    """One Euro filter for a vector signal: cutoff = min_cutoff + beta * |speed|."""

    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x = self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, np.float64)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.dc, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.mc + self.beta * np.abs(self.dx)
        a = np.vectorize(self._alpha)(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x

    def reset(self):
        self.x = self.dx = self.t = None


def board_mask(H_img2world, shape, hand_pts=None, grow_px=40, hand_px=30):
    """Fretboard polygon (grown) minus the fretting hand."""
    poly = cv2.perspectiveTransform(BOARD_POLY_MM.reshape(-1, 1, 2), np.linalg.inv(H_img2world)).reshape(-1, 2)
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
    if grow_px:
        mask = cv2.dilate(mask, np.ones((2 * grow_px + 1,) * 2, np.uint8))
    if hand_pts is not None and len(hand_pts):
        hand = np.zeros_like(mask)
        cv2.fillConvexPoly(hand, cv2.convexHull(np.asarray(hand_pts, np.float32).astype(np.int32)), 255)
        hand = cv2.dilate(hand, np.ones((2 * hand_px + 1,) * 2, np.uint8))
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(hand))
    return mask


class FretboardTracker:
    def __init__(self, ref_bgr, H_ref, hand_pts=None, method="hybrid", smooth=True, anchor_every=15,
                 one_euro=(1.5, 0.01), min_inliers=12, max_jump_px=60.0):
        self.method, self.smooth = method, smooth
        self.H_ref = np.asarray(H_ref, np.float64)                  # ref image -> world (mm)
        self.anchor_every, self.min_inliers, self.max_jump = anchor_every, min_inliers, max_jump_px
        self.ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        self.shape = ref_bgr.shape
        m = board_mask(self.H_ref, self.shape, hand_pts, grow_px=0)
        self.feat = cv2.SIFT_create(nfeatures=1500) if method in ("sift", "hybrid") else cv2.ORB_create(nfeatures=2000)
        self.norm = cv2.NORM_L2 if method in ("sift", "hybrid") else cv2.NORM_HAMMING
        self.matcher = cv2.BFMatcher(self.norm)
        self.kp_ref, self.des_ref = self.feat.detectAndCompute(self.ref_gray, m)
        self.G = np.eye(3)                                         # ref image -> current image
        self.prev_gray = self.ref_gray
        self.pts_cur = self.pts_ref = None
        self._init_points(self.ref_gray, m, np.eye(3))
        self.filter = OneEuro(*one_euro)
        self.frame = 0
        self.lost_frames = 0
        self.last = {"ok": True, "inliers": 0, "source": "init"}
        self.corners_ref = cv2.perspectiveTransform(
            np.float32([[0, 0], [0, 43], [120, -1], [120, 44]]).reshape(-1, 1, 2), np.linalg.inv(self.H_ref)
        ).reshape(-1, 2)

    # ---- helpers -------------------------------------------------------------------------------
    def _init_points(self, gray, mask, G):
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=400, qualityLevel=0.01, minDistance=7, mask=mask)
        if pts is None:
            self.pts_cur = self.pts_ref = np.zeros((0, 1, 2), np.float32)
            return
        self.pts_cur = pts.astype(np.float32)
        self.pts_ref = cv2.perspectiveTransform(self.pts_cur.astype(np.float64), np.linalg.inv(G)).astype(np.float32)

    def _match_ref(self, gray, mask):
        kp, des = self.feat.detectAndCompute(gray, mask)
        if des is None or len(kp) < 8 or self.des_ref is None:
            return None, 0, None
        pairs = self.matcher.knnMatch(self.des_ref, des, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            return None, 0, None
        src = np.float32([self.kp_ref[m.queryIdx].pt for m in good])
        dst = np.float32([kp[m.trainIdx].pt for m in good])
        G, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if G is None:
            return None, 0, None
        inl = inl.ravel().astype(bool)
        return G, int(inl.sum()), (src[inl], dst[inl])

    def _klt(self, gray):
        if self.pts_cur is None or len(self.pts_cur) < 8:
            return None, 0
        nxt, st, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.pts_cur, None, winSize=(21, 21),
                                                maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, nxt, None, winSize=(21, 21), maxLevel=3)
        fb = np.linalg.norm((back - self.pts_cur).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)        # forward-backward check
        if good.sum() < 8:
            return None, 0
        G, inl = cv2.findHomography(self.pts_ref[good], nxt[good], cv2.RANSAC, 2.0)
        if G is None:
            return None, 0
        keep = np.where(good)[0][inl.ravel().astype(bool)]
        self.pts_cur, self.pts_ref = nxt[keep], self.pts_ref[keep]
        return G, len(keep)

    def _plausible(self, G):
        c = cv2.perspectiveTransform(self.corners_ref.reshape(-1, 1, 2).astype(np.float64), G).reshape(-1, 2)
        prev = cv2.perspectiveTransform(self.corners_ref.reshape(-1, 1, 2).astype(np.float64), self.G).reshape(-1, 2)
        # the longer we have been lost, the further the guitar may have gone since our last good estimate
        if np.max(np.linalg.norm(c - prev, axis=1)) > self.max_jump * (1 + self.lost_frames):
            return False
        # nut line and fret line should stay roughly parallel and the board should not flip
        a, b = c[1] - c[0], c[3] - c[2]
        cosang = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        along = c[2] - c[0]
        return cosang > 0.94 and np.cross(a, along) * np.cross(self.corners_ref[1] - self.corners_ref[0],
                                                               self.corners_ref[2] - self.corners_ref[0]) > 0

    # ---- main ----------------------------------------------------------------------------------
    def update(self, frame_bgr, hand_pts=None, t=None):
        """Returns H (image -> world mm) for this frame and a status dict."""
        t = self.frame / 30.0 if t is None else t
        self.frame += 1
        if self.method == "none":
            return self.H_ref, {"ok": True, "inliers": 0, "source": "none"}
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        H_cur = self.H_ref @ np.linalg.inv(self.G)
        # search area: where the board was, grown; grows further while lost (whole frame after ~1/3 s)
        mask = (board_mask(H_cur, self.shape, hand_pts, grow_px=40 + 40 * min(self.lost_frames, 8))
                if self.lost_frames < 10 else board_mask(H_cur, self.shape, hand_pts, grow_px=0) * 0 + 255)
        G, n, src = None, 0, "lost"
        if self.method in ("sift", "orb"):
            G, n, _ = self._match_ref(gray, mask)
            src = self.method
        else:
            G, n = self._klt(gray)
            src = "klt"
            need_anchor = self.method == "hybrid" and (self.frame % self.anchor_every == 0 or G is None
                                                       or n < 40 or self.lost_frames > 0)
            if need_anchor:
                Ga, na, pairs = self._match_ref(gray, mask)
                if Ga is not None and na >= self.min_inliers and self._plausible(Ga):
                    G, n, src = Ga, na, "anchor"
                    self._init_points(gray, board_mask(self.H_ref @ np.linalg.inv(Ga), self.shape, hand_pts, grow_px=0), Ga)
            elif G is not None and len(self.pts_cur) < 60:          # replenish points from the current frame
                self._init_points(gray, board_mask(self.H_ref @ np.linalg.inv(G), self.shape, hand_pts, grow_px=0), G)
        ok = G is not None and n >= self.min_inliers and self._plausible(G)
        if ok:
            self.G = G
            self.lost_frames = 0
        else:
            self.lost_frames += 1
        self.prev_gray = gray
        G_use = self.G
        if self.smooth:
            c = cv2.perspectiveTransform(self.corners_ref.reshape(-1, 1, 2).astype(np.float64), self.G).reshape(-1)
            if self.lost_frames == 0 and src == "anchor" and self.filter.x is not None and \
                    np.max(np.abs(c - self.filter.x)) > 8:
                self.filter.reset()                                 # big correction: do not smear it
            cs = self.filter(c, t).reshape(-1, 2)
            G_use = cv2.getPerspectiveTransform(self.corners_ref.astype(np.float32), cs.astype(np.float32))
        self.last = {"ok": ok, "inliers": n, "source": src if ok else "hold", "lost_frames": self.lost_frames}
        return self.H_ref @ np.linalg.inv(G_use), self.last

    @property
    def lost(self):
        return self.lost_frames > 15   # half a second without a trustworthy estimate -> ask to recalibrate
