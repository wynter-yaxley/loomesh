"""Independently verify LooMesh's embedded, uncompressed GLB export profile."""

import json
import struct
import subprocess

import cv2
import numpy as np


def validate_format(path):
    script = """
    const file = require('fs').readFileSync(process.argv[1])
    require('gltf-validator').validateBytes(new Uint8Array(file))
        .then(result => console.log(JSON.stringify(result.issues)))
        .catch(error => { console.error(error); process.exitCode=1 })
    """
    output = subprocess.check_output(["node", "-e", script, str(path)], timeout=180)
    issues = json.loads(output)
    if issues["numErrors"]:
        raise ValueError(f"Khronos validation failed: {issues['messages'][:3]}")
    return issues["numWarnings"]


def read_glb(path):
    data = path.read_bytes()
    magic, version, size, n, tag = struct.unpack_from("<4sIII4s", data)
    if (magic, version, size, tag) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("invalid GLB header")
    doc = json.loads(data[20 : 20 + n])
    length, tag = struct.unpack_from("<I4s", data, 20 + n)
    if tag != b"BIN\x00" or length != len(data) - 28 - n:
        raise ValueError("invalid GLB binary chunk")
    return doc, memoryview(data)[28 + n :]


def _buffer(doc, buf, index):
    view = doc["bufferViews"][index]
    start = view.get("byteOffset", 0)
    return buf[start : start + view["byteLength"]]


def _array(doc, buf, index):
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[acc["componentType"]])
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    step = view.get("byteStride", width * dtype.itemsize)
    return np.ndarray(
        (acc["count"], width),
        dtype=dtype,
        buffer=_buffer(doc, buf, acc["bufferView"]),
        offset=acc.get("byteOffset", 0),
        strides=(step, dtype.itemsize),
    )


def _texture(doc, buf, slot):
    if slot.get("texCoord", 0) != 0 or slot.get("scale", 1) != 1 or "extensions" in slot:
        raise ValueError("unexpected texture transform")
    source = doc["textures"][slot["index"]]["source"]
    image = doc["images"][source]
    if "uri" in image or image["mimeType"] != "image/png":
        raise ValueError("texture must be embedded PNG")
    return cv2.imdecode(np.frombuffer(_buffer(doc, buf, image["bufferView"]), "u1"), cv2.IMREAD_COLOR)


def _material(doc, buf, primitive, images):
    if "material" not in primitive:
        raise ValueError("missing material")
    mat = doc["materials"][primitive["material"]]
    pbr = mat["pbrMetallicRoughness"]
    if pbr.get("baseColorFactor", [1] * 4) != [1] * 4 or pbr.get("roughnessFactor", 1) != 1:
        raise ValueError("unexpected PBR factor")
    slots = pbr["baseColorTexture"], pbr["metallicRoughnessTexture"], mat["normalTexture"]
    for name, slot, img in zip(("albedo", "roughness", "normal"), slots, images, strict=True):
        if img is None or not np.array_equal(_texture(doc, buf, slot), img):
            raise ValueError(f"incorrect {name} texture")


def verify_mesh(doc, buf, mesh, images):
    """Compare indexed triangle corners so legal splits at UV seams are immaterial."""
    node = doc["nodes"][doc["scenes"][doc.get("scene", 0)]["nodes"][0]]
    if {"matrix", "scale", "translation", "rotation"} & node.keys() or len(doc["meshes"]) != 1:
        raise ValueError("unexpected scene transform or mesh")
    (primitive,) = doc["meshes"][node["mesh"]]["primitives"]
    attrs = primitive["attributes"]
    if "TEXCOORD_0" not in attrs:
        raise ValueError("missing UVs")
    indices = _array(doc, buf, primitive["indices"]).ravel()
    faces = mesh["faces"].ravel()
    if primitive.get("mode", 4) != 4 or len(indices) != len(faces):
        raise ValueError("triangle count changed")
    xyz = _array(doc, buf, attrs["POSITION"])[indices]
    expected = mesh["vertices"][faces][:, [0, 2, 1]]
    expected[:, 2] *= -1
    if not np.allclose(xyz, expected, atol=1e-6, rtol=0):
        raise ValueError("geometry or units changed")
    uv = _array(doc, buf, attrs["TEXCOORD_0"])[indices]
    reference = mesh["uvs"][faces]
    reference[:, 1] = 1 - reference[:, 1]
    if not np.allclose(uv, reference, atol=1e-6, rtol=0):
        raise ValueError("UV orientation changed")
    tangents = _array(doc, buf, attrs["TANGENT"])
    normals = _array(doc, buf, attrs["NORMAL"])
    if not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-4) or not np.allclose(
        np.sum(normals * tangents[:, :3], axis=1), 0, atol=1e-4
    ):
        raise ValueError("invalid tangent frame")
    _material(doc, buf, primitive, images)
