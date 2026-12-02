"""Real-person splits, enrollment-only means, disjoint query captures."""
from dataclasses import asdict

import numpy as np
import torch

from scripts.common.data import make_users, SPLITS


def participants(data, split_seed=17, smoke=False):
    users, splits = make_users(data, split_seed)
    groups = {s: [asdict(u) for u in users if u.split == s] for s in SPLITS}
    if smoke:
        # Keep four virtual users with distinct fingers, spanning people if possible.
        for split, group in groups.items():
            selected, seen = [], set()
            for u in group:
                key = (u["fingerprint_person"], u["finger_id"])
                if key not in seen:
                    selected.append(u); seen.add(key)
                if len(selected) == 4:
                    break
            groups[split] = selected
    seen_face, seen_person = {}, {}
    for split, group in groups.items():
        for u in group:
            for seen, key in ((seen_face, u["face_person"]), (seen_person, u["fingerprint_person"])):
                if key in seen and seen[key] != split:
                    raise ValueError("A real participant crosses partitions")
                seen[key] = split
    return groups, splits


def make_plan(data, users, split, enrollment, seed, epoch=0):
    if enrollment not in (1, 5):
        raise ValueError("Supported enrollment sizes are 1 and 5")
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, SPLITS.index(split)]))
    face_order = {u["face_person"]: rng.permutation(data.groups["face"][u["face_person"]]).tolist() for u in users}
    fingers = sorted({(u["fingerprint_person"], u["finger_id"]) for u in users})
    finger_order = {key: rng.permutation(data.groups["fingerprint"][key]).tolist() for key in fingers}
    enroll_face, enroll_finger, query_face, query_finger, labels = [], [], [], [], []
    for i, u in enumerate(users):
        f = face_order[u["face_person"]]
        p = finger_order[u["fingerprint_person"], u["finger_id"]]
        if min(len(f), len(p)) <= enrollment:
            raise ValueError("No held-out query after enrollment")
        enroll_face.append(f[:enrollment]); enroll_finger.append(p[:enrollment])
        f, p = f[enrollment:], p[enrollment:]
        count = max(len(f), len(p)) if split == "train" else min(len(f), len(p))
        for j in range(count):
            query_face.append(f[j % len(f)]); query_finger.append(p[j % len(p)]); labels.append(i)
    plan = dict(split=split, users=users, enrollment=enrollment, seed=seed, epoch=epoch,
                enroll_face=enroll_face, enroll_finger=enroll_finger,
                query_face=query_face, query_finger=query_finger, labels=labels)
    assert_disjoint(plan)
    return plan


def assert_disjoint(plan):
    for i, (f, p, label) in enumerate(zip(plan["query_face"], plan["query_finger"], plan["labels"])):
        if f in plan["enroll_face"][label] or p in plan["enroll_finger"][label]:
            raise ValueError(f"Enrollment/query overlap at {i}")
    # Reusing a finger for virtual users never crosses its enrollment/query split.
    if set(sum(plan["enroll_finger"], [])) & set(plan["query_finger"]):
        raise ValueError("Shared finger capture leaked across enrollment/query")


def bank(data, plan, device):
    def tensor(modality, indices, average=False):
        x = data.arrays[modality][np.asarray(indices)]
        if average:
            x = x.mean(1)  # Arithmetic mean; no extra renormalization.
        return torch.as_tensor(x, dtype=torch.float32, device=device)
    return dict(ef=tensor("face", plan["enroll_face"], True),
                ep=tensor("fingerprint", plan["enroll_finger"], True),
                qf=tensor("face", plan["query_face"]), qp=tensor("fingerprint", plan["query_finger"]),
                labels=torch.tensor(plan["labels"], dtype=torch.long, device=device))


def identity_batches(plan, batch_size, rounds, rng):
    labels = np.asarray(plan["labels"])
    choices = [np.flatnonzero(labels == i) for i in range(len(plan["users"]))]
    for _ in range(rounds):
        order = rng.permutation(len(choices))
        chunks = [order[s:s + batch_size] for s in range(0, len(order), batch_size)]
        if len(chunks) > 1 and len(chunks[-1]) == 1:
            tail = chunks.pop()
            chunks[-1] = np.concatenate((chunks[-1], tail))
        for users in chunks:
            yield users, np.asarray([rng.choice(choices[i]) for i in users])
