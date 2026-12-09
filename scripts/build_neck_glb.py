"""Build web/static/models/neck.glb from BodyParts3D 4.3 OBJ meshes.

Groups meshes by tissue (skin, bone, disc, cartilage, airway, muscle, thyroid), crops the
whole-body skin to head/neck/upper chest, converts mm -> scene units and writes a minimal
glTF 2.0 binary (positions + indices only; normals are computed in the browser).
Usage: python build_neck_glb.py <bp3d_dir> <out.glb>
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

GROUPS = {
    "skin": ["FJ2810"],
    "bone": ["FJ3200", "FJ3274", "FJ3380", "FJ3309", "FJ3281", "FJ3386", "FJ3269", "FJ3375", "FJ3287",
             "FJ3392", "FJ3289", "FJ3394", "FJ6383", "FJ6470", "FJ3176", "FJ3177", "FJ3161", "FJ3164",
             "FJ3167", "FJ3170", "FJ3172", "FJ3158", "FJ3160", "FJ3163", "FJ3237", "FJ3362", "FJ3228",
             "FJ3334", "FJ3229", "FJ3336", "FJ3290", "FJ2772"],
    "disc": ["FJ3202", "FJ3213", "FJ3218", "FJ3219", "FJ3220", "FJ3221"],
    "cartilage": ["FJ2808", "FJ2440"],
    "airway": ["FJ2541"],
    "muscle": ["FJ1573", "FJ1595"],
    "thyroid": ["FJ3670", "FJ3671", "FJ3672"],
    "pituitary": ["FJ1796"],
    "hypothalamus": ["FJ1760", "FJ1760~mirror"],   # source has one half; mirror for the other
    "vessels": ["FJ1682M", "FJ3564", "FJ3485", "FJ3585"],
}
CENTER_MM = np.array([0.0, -100.0, 1395.0])  # roughly the thyroid
SCALE = 0.01                                    # 1 scene unit = 10 cm
SKIN_MIN_Z, SKIN_MAX_ABS_X = 1240.0, 215.0     # crop: upper chest up, no arms


def read_obj(path):
    V, F = [], []
    for line in open(path, encoding="utf-8", errors="ignore"):
        if line.startswith("v "):
            V.append(line.split()[1:4])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            for k in range(1, len(idx) - 1):
                F.append((idx[0], idx[k], idx[k + 1]))
    return np.array(V, np.float64), np.array(F, np.int64)


def crop_skin(V, F):
    ok = (V[:, 2] >= SKIN_MIN_Z) & (np.abs(V[:, 0]) <= SKIN_MAX_ABS_X)
    F = F[ok[F].all(1)]
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


def weld(V, F):
    """Merge duplicate vertices so the browser computes smooth normals."""
    key = np.round(V, 3)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    F = inv.ravel()[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[first], F


def to_scene(V):
    v = V - CENTER_MM
    return (np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1) * SCALE).astype(np.float32)  # [x, z, -y]


def main(src, out):
    src = Path(src)
    blobs, views, accessors, meshes, nodes = [], [], [], [], []
    offset = 0

    def add_view(data: bytes, target):
        nonlocal offset
        pad = (-len(data)) % 4
        blobs.append(data + b"\0" * pad)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        offset += len(data) + pad
        return len(views) - 1

    for name, ids in GROUPS.items():
        allV, allF, base = [], [], 0
        for i in ids:
            mirror = i.endswith("~mirror")
            V, F = read_obj(src / f"{i.split('~')[0]}.obj")
            if mirror:
                V = V * np.array([-1.0, 1.0, 1.0])
                F = F[:, ::-1]
            if name == "skin":
                V, F = crop_skin(V, F)
            V, F = weld(V, F)
            allV.append(V)
            allF.append(F + base)
            base += len(V)
        V = to_scene(np.concatenate(allV))
        F = np.concatenate(allF)
        idx_type, ctype = (np.uint16, 5123) if len(V) < 65535 else (np.uint32, 5125)
        pv = add_view(V.tobytes(), 34962)
        iv = add_view(F.astype(idx_type).ravel().tobytes(), 34963)
        accessors.append({"bufferView": pv, "componentType": 5126, "count": len(V), "type": "VEC3",
                          "min": V.min(0).tolist(), "max": V.max(0).tolist()})
        accessors.append({"bufferView": iv, "componentType": ctype, "count": int(F.size), "type": "SCALAR"})
        meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": len(accessors) - 2},
                                                     "indices": len(accessors) - 1}]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})
        print(f"{name:10s} {len(V):7d} verts {len(F):7d} tris")

    binary = b"".join(blobs)
    gltf = {
        "asset": {"version": "2.0", "generator": "ThyroScan build_neck_glb.py",
                  "copyright": "BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 Japan"},
        "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes, "meshes": meshes, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    glb = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binary))
    glb += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(binary), 0x004E4942) + binary
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(glb)
    print(f"wrote {out}: {len(glb) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
