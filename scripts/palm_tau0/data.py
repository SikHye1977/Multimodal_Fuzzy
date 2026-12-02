"""True-paired palm ROI audit and person-disjoint enrollment protocol."""
from collections import defaultdict
import hashlib
from io import BytesIO
from pathlib import PurePosixPath
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image


PATTERN = re.compile(r"^(\d{3})_?P_([PV])([LR])(\d{2})\.bmp$", re.I)


def load_archive(path):
    members = defaultdict(dict)
    with ZipFile(path) as archive:
        for member in archive.namelist():
            parts = PurePosixPath(member).parts
            if len(parts) != 3 or parts[0] not in ("DB_Print", "DB_Vein"):
                continue
            match = PATTERN.fullmatch(parts[-1])
            if not match:
                continue
            person, modality, side, capture = match.groups()
            expected = "P" if parts[0] == "DB_Print" else "V"
            if person != parts[1] or modality.upper() != expected:
                raise ValueError(f"Inconsistent palm filename: {member}")
            key = (person, side.upper(), int(capture))
            if expected in members[key]:
                raise ValueError(f"Repeated palm key: {key}")
            members[key][expected] = member
        if any(set(v) != {"P", "V"} for v in members.values()):
            raise ValueError("An unmatched palm ROI was found; inspect archive before training")
        rows, images = [], {"palmprint": [], "palmvein": []}
        for key, names in sorted(members.items()):
            row = dict(person=key[0], hand=key[1], capture=key[2], identity=f"{key[0]}_{key[1]}")
            for code, modality in (("P", "palmprint"), ("V", "palmvein")):
                payload = archive.read(names[code])
                with Image.open(BytesIO(payload)) as source:
                    image = source.convert("RGB")
                pixel_hash = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                row[modality] = dict(member=names[code], size=list(image.size),
                                     file_sha256=hashlib.sha256(payload).hexdigest(), pixel_sha256=pixel_hash)
                images[modality].append(image)
            rows.append(row)
    # Connected components preserve transitive duplicates across either modality.
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        for modality in images:
            key = (modality, row[modality]["pixel_sha256"])
            if key in seen:
                j = seen[key]
                if rows[j]["identity"] != row["identity"]:
                    raise ValueError("Duplicate pixels across palm identities; review before splitting")
                a, b = root(i), root(j)
                parent[max(a, b)] = min(a, b)
            seen[key] = i
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    keep = sorted(min(v) for v in groups.values())
    duplicate_groups = [[rows[i] for i in v] for v in groups.values() if len(v) > 1]
    kept = [dict(rows[i], index=j) for j, i in enumerate(keep)]
    images = {name: [values[i] for i in keep] for name, values in images.items()}
    audit = dict(raw_paired_palm_rois=len(rows), deduplicated_paired_rois=len(kept),
                 people=len({r["person"] for r in kept}), hands=len({r["identity"] for r in kept}),
                 duplicate_groups=duplicate_groups,
                 pairing="same filename person + hand + capture number; simultaneity not independently verified")
    return kept, images, audit


def split_people(rows, seed=17):
    people = np.asarray(sorted({r["person"] for r in rows}))
    if len(people) != 98:
        raise ValueError(f"Expected the audited 98-person dataset, found {len(people)}")
    shuffled = np.random.default_rng(seed).permutation(people)
    split = {"train": sorted(shuffled[:58].tolist()), "val": sorted(shuffled[58:78].tolist()),
             "test": sorted(shuffled[78:].tolist())}
    assert not (set(split["train"]) & set(split["val"]) or set(split["train"]) & set(split["test"]) or set(split["val"]) & set(split["test"]))
    return split


def enrollment_plan(rows, people, seed=101, enroll_count=5):
    grouped = defaultdict(list)
    for row in rows:
        if row["person"] in people:
            grouped[row["identity"]].append(row["index"])
    rng = np.random.default_rng(seed)
    users, enrollment, query, labels = [], [], [], []
    for identity, indices in sorted(grouped.items()):
        if len(indices) <= enroll_count:
            raise ValueError(f"Not enough disjoint enrollment/query images: {identity}")
        selected = rng.permutation(indices).tolist()
        label = len(users)
        users.append(dict(identity=identity, person=rows[selected[0]]["person"], hand=rows[selected[0]]["hand"]))
        enrollment.append(selected[:enroll_count])
        query.extend(selected[enroll_count:])
        labels.extend([label] * (len(selected) - enroll_count))
    flat_enroll = {i for batch in enrollment for i in batch}
    assert not flat_enroll.intersection(query)
    assert all(rows[q]["identity"] == users[label]["identity"] for q, label in zip(query, labels))
    return dict(users=users, enrollment=enrollment, query=query, labels=labels,
                enrollment_count=enroll_count, query_count=len(query), seed=seed)
