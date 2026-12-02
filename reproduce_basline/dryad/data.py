"""Disjoint real-person partitions, one-to-one virtual pairing and 3+1 protocol."""
from collections import defaultdict
from pathlib import Path
import json
import re

import numpy as np

from scripts.common.runtime import sha256
from reproduce_basline.protocol import assert_disjoint, bank, identity_batches
from .prepare import parse_name

SPLITS = ("train", "validation", "test")


class Data:
    def __init__(self, face_path, finger_path):
        self.arrays, self.files, self.groups, self.hashes = {}, {}, {}, {}
        for modality, path in (("face", face_path), ("fingerprint", finger_path)):
            self.hashes[str(Path(path).resolve())] = sha256(path)
            with np.load(path, allow_pickle=False) as z:
                x, files = z["embeddings"].copy(), z["files"].tolist()
            if x.shape != (len(files), 512) or x.dtype != np.float32:
                raise ValueError("Expected float32 embeddings [N,512]")
            if len(set(files)) != len(files) or not np.isfinite(x).all():
                raise ValueError("Nonfinite or duplicate input")
            if not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4):
                raise ValueError("Expected L2-normalized frozen features")
            groups = defaultdict(list)
            for i, file in enumerate(files):
                if modality == "face":
                    match = re.fullmatch(r"i(\d+)[a-z][a-e]-.+", Path(file).stem)
                    if not match:
                        raise ValueError("Expected original MUCT image: " + file)
                    key = match[1]
                else:
                    person, finger, _ = parse_name(file)
                    key = (str(person), str(finger))
                groups[key].append(i)
            self.arrays[modality], self.files[modality], self.groups[modality] = x, files, dict(groups)
        if len(self.files["face"]) != 3755 or len(self.groups["face"]) != 276:
            raise ValueError("Expected complete MUCT source cache")
        fingers = self.groups["fingerprint"]
        if len(fingers) != 150 or len({key[0] for key in fingers}) != 150:
            raise ValueError("Need one finger for each of 150 Dryad participants")
        if {key[1] for key in fingers} != {'2'}:
            raise ValueError("This protocol predeclares right index finger ID2")
        for key, indices in fingers.items():
            if len(indices) != 4 or {parse_name(self.files['fingerprint'][i])[2] for i in indices} != {1, 2, 3, 4}:
                raise ValueError("Incomplete four captures: " + str(key))
        audit_path = Path(finger_path).parent/'duplicate_audit.json'
        audit = json.loads(audit_path.read_text())
        manifest_path = audit_path.parent/'manifest.json'
        if sha256(manifest_path) != audit['manifest_sha256']:
            raise ValueError('Duplicate audit does not match the source manifest')
        self.excluded_people = set(audit['excluded_people'])
        self.hashes[str(audit_path.resolve())] = sha256(audit_path)
        self.hashes[str(manifest_path.resolve())] = sha256(manifest_path)

    def assert_unchanged(self):
        if any(sha256(path) != digest for path, digest in self.hashes.items()):
            raise RuntimeError("Input archives changed")


def participants(data, split_seed=2026, pairing_seed=17):
    rng = np.random.default_rng(split_seed)
    faces = rng.permutation(sorted(data.groups["face"])).tolist()
    fingers = sorted(data.groups["fingerprint"], key=lambda x: int(x[0]))
    order = rng.permutation(len(fingers))
    fingers = [fingers[i] for i in order]
    groups, split_info = {}, dict(unused_face_people=faces[150:], face_people={}, fingerprint_people={})
    for split, start, stop in zip(SPLITS, (0, 90, 120), (90, 120, 150)):
        f, p = faces[start:stop], fingers[start:stop]
        # Preserve original real-person partition boundaries; remove known
        # duplicate participants and the final surplus face(s) BEFORE pairing.
        p = [key for key in p if key[0] not in getattr(data, 'excluded_people', set())]
        split_info['unused_face_people'].extend(f[len(p):])
        f = f[:len(p)]
        split_info["face_people"][split] = f
        split_info["fingerprint_people"][split] = [key[0] for key in p]
        pairing = np.random.default_rng(np.random.SeedSequence([pairing_seed, SPLITS.index(split)]))
        p = [p[i] for i in pairing.permutation(len(p))]
        groups[split] = [dict(split=split, face_person=a, fingerprint_person=b[0], finger_id=b[1]) for a, b in zip(f, p)]
    # Pairing changes associations within partitions, never membership.
    for field in ("face_person", "fingerprint_person"):
        values = [u[field] for group in groups.values() for u in group]
        if len(values) != len(set(values)):
            raise ValueError("Participant reuse / split leakage")
    split_info['excluded_duplicate_fingerprint_people'] = sorted(getattr(data, 'excluded_people', set()), key=int)
    return groups, split_info


def make_plan(data, users, split, sample_seed=2026, epoch=0, fold=0):
    if fold not in range(4):
        raise ValueError("Four held-out fingerprint captures")
    ef, ep, qf, qp, labels = [], [], [], [], []
    for index, u in enumerate(users):
        # User-specific seeds avoid changes caused merely by pairing/order/batching.
        rng_f = np.random.default_rng(np.random.SeedSequence([sample_seed, int(u['face_person']), epoch, 1]))
        face = rng_f.permutation(data.groups['face'][u['face_person']]).tolist()
        finger = sorted(data.groups['fingerprint'][u['fingerprint_person'], u['finger_id']],
                        key=lambda i: parse_name(data.files['fingerprint'][i])[2])
        heldout = (epoch-1) % 4 if split == 'train' else fold
        ef.append(face[:3]); ep.append([row for j, row in enumerate(finger) if j != heldout])
        # Training visits all available query faces through identity-balanced sampling.
        # Evaluation fixes three face enrollment images and uses four distinct query faces.
        face_queries = face[3:] if split == 'train' else [face[3+fold]]
        for query in face_queries:
            qf.append(query); qp.append(finger[heldout]); labels.append(index)
    plan = dict(split=split, users=users, enrollment=3, sample_seed=sample_seed, epoch=epoch, fold=fold,
                enroll_face=ef, enroll_finger=ep, query_face=qf, query_finger=qp, labels=labels)
    assert_disjoint(plan)
    return plan
