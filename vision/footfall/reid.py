"""Appearance re-identification on top of a motion tracker.

SORT/ByteTrack lose a person behind an occluder and give them a new id when they reappear,
which double counts them at the line. ReIDLinker keeps an appearance embedding per identity and,
when the tracker starts a new track, links it back to a recently lost identity if they look alike.
"""
from collections import deque

import numpy as np

from footfall.geometry import iou_matrix


class OSNetEmbedder:
    """OSNet from torchreid. weights: "msmt17" (trained to tell people apart), "imagenet"
    (generic features, what the first version used), or a path to a .pth file."""

    def __init__(self, name="osnet_x0_25", weights="msmt17", device=None):
        import torch
        import torchreid
        from footfall.weights import osnet
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torchreid.models.build_model(name, num_classes=1, pretrained=False)
        path = osnet(name, weights) if weights in ("msmt17", "imagenet") else weights
        state = torch.load(path, map_location="cpu", weights_only=True)
        own = self.model.state_dict()  # the classifier head differs per training set and is not used
        self.model.load_state_dict({k: v for k, v in state.items() if k in own and v.shape == own[k].shape},
                                   strict=False)
        self.model.eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __call__(self, frame, boxes):
        """-> NxD L2-normalised embeddings, one batched forward pass for all crops."""
        import cv2
        if len(boxes) == 0:
            return np.empty((0, 0))
        h, w = frame.shape[:2]
        crops = []
        for x1, y1, x2, y2 in np.asarray(boxes)[:, :4].astype(int):
            crop = frame[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)]
            if crop.size == 0:
                crop = np.zeros((256, 128, 3), np.uint8)
            crops.append(cv2.resize(crop, (128, 256))[:, :, ::-1])  # BGR -> RGB, standard ReID size
        x = self.torch.from_numpy(np.stack(crops).copy()).permute(0, 3, 1, 2).float() / 255
        x = ((x - self.mean) / self.std).to(self.device)
        with self.torch.no_grad():
            feats = self.model(x).cpu().numpy()
        return feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)


class ReIDLinker:
    """Maps tracker ids to stable identities.

    threshold   cosine similarity needed to link a new track to a lost identity
    max_gap     frames an identity stays linkable after it was last seen
    ema         weight of a new embedding in the identity's running average
    motion_gate only refresh the gallery while the person moves and is not overlapped by
                someone else, so the stored look is not a blend of two people
    speed       how far a hidden person can walk, in body heights per frame (0.05 at 30 fps is
                1.5 heights/s, about twice walking pace). A new track further than that from
                where the identity was last seen cannot be them, however similar they look.
    ambiguity   skip the link if the runner-up is within this of the best match
    """

    def __init__(self, embedder, threshold=0.7, max_gap=150, ema=0.3, motion_gate=True,
                 motion_px=10, history=5, refresh_every=5, speed=0.05, ambiguity=0.05):
        self.embed = embedder
        self.threshold, self.max_gap, self.ema, self.speed = threshold, max_gap, ema, speed
        self.ambiguity = ambiguity
        self.last_box = {}
        self.motion_gate, self.motion_px, self.refresh_every = motion_gate, motion_px, refresh_every
        self.id_map, self.gallery, self.last_seen = {}, {}, {}
        self.trail = {}
        self.history = history
        self.relinks = 0
        self._next = 1

    def _moving(self, ident):
        t = self.trail[ident]
        return len(t) >= 2 and np.hypot(*np.subtract(t[-1], t[0])) >= self.motion_px

    def update(self, tracks, frame, frame_idx):
        """tracks: Mx7 [x1,y1,x2,y2,id,conf,cls] -> same array with ids replaced by identities."""
        tracks = np.array(tracks, dtype=float).reshape(-1, 7)
        if len(tracks) == 0:
            return tracks
        tids = tracks[:, 4].astype(int)
        new = [i for i, t in enumerate(tids) if t not in self.id_map]
        overlap = iou_matrix(tracks[:, :4], tracks[:, :4])
        np.fill_diagonal(overlap, 0)
        clear = overlap.max(axis=1) < 0.2
        refresh = [i for i, t in enumerate(tids) if t in self.id_map and clear[i]
                   and frame_idx % self.refresh_every == 0
                   and (not self.motion_gate or self._moving(self.id_map[t]))]
        rows = new + refresh
        feats = dict(zip(rows, self.embed(frame, tracks[rows, :4]))) if rows else {}

        active = {self.id_map[t] for t in tids if t in self.id_map}
        for i in new:
            ident = self._match(feats[i], tracks[i, :4], active, frame_idx)
            if ident is None:
                ident = self._next
                self._next += 1
                self.gallery[ident] = feats[i]
            else:
                self.relinks += 1
            self.id_map[tids[i]] = ident
            active.add(ident)
        for i in refresh:
            ident = self.id_map[tids[i]]
            g = (1 - self.ema) * self.gallery[ident] + self.ema * feats[i]
            self.gallery[ident] = g / max(np.linalg.norm(g), 1e-12)

        out = tracks.copy()
        for i, t in enumerate(tids):
            ident = self.id_map[t]
            out[i, 4] = ident
            self.last_seen[ident] = frame_idx
            self.last_box[ident] = tracks[i, :4]
            cx, cy = (tracks[i, 0] + tracks[i, 2]) / 2, (tracks[i, 1] + tracks[i, 3]) / 2
            self.trail.setdefault(ident, deque(maxlen=self.history)).append((cx, cy))
        return out

    def _reachable(self, ident, box, frame_idx):
        last = self.last_box[ident]
        height = last[3] - last[1]
        gap = frame_idx - self.last_seen[ident]
        dist = np.hypot((box[0] + box[2] - last[0] - last[2]) / 2, (box[1] + box[3] - last[1] - last[3]) / 2)
        return dist <= height * (1 + self.speed * gap)

    def _match(self, feat, box, active, frame_idx):
        candidates = [i for i, seen in self.last_seen.items()
                      if i not in active and frame_idx - seen <= self.max_gap
                      and self._reachable(i, box, frame_idx)]
        if not candidates:
            return None
        sims = np.array([self.gallery[i] for i in candidates]) @ feat
        order = np.argsort(sims)[::-1]
        best = sims[order[0]]
        if best < self.threshold or (len(sims) > 1 and best - sims[order[1]] < self.ambiguity):
            return None
        return candidates[order[0]]
