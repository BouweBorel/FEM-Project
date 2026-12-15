#!/usr/bin/env python3
"""Compatibility wrapper v2 for Salome2Py 0.6.0 and the bonus105.comm model.

Run with the Python interpreter in Salome2Py's pipx environment.
Does not modify the installed package or input files.
"""
import ast
import importlib.util
import sys
import sysconfig
from collections import defaultdict
import re

import h5py
from pathlib import Path

import numpy as np


def calls(text, name):
    return [n for n in ast.walk(ast.parse(text))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == name]


def keywords(call):
    if not isinstance(call, ast.Call):
        raise ValueError("Expected a Code_Aster command or _F(...)")
    if any(k.arg is None for k in call.keywords):
        raise ValueError("Expanded keyword arguments are not supported")
    return {k.arg: k.value for k in call.keywords}


def items(value):
    if isinstance(value, (ast.List, ast.Tuple)):
        return value.elts
    return [value]


def factors(value):
    if value is None:
        return []
    out = items(value)
    if any(not isinstance(n, ast.Call) or not isinstance(n.func, ast.Name)
           or n.func.id != "_F" for n in out):
        raise ValueError("Expected _F(...) factor(s)")
    return [keywords(n) for n in out]


def groups(value):
    names = [ast.literal_eval(n) for n in items(value)]
    if not all(isinstance(n, str) for n in names):
        raise ValueError("Expected literal mesh group names")
    return names


def parse_materials(text):
    result = []
    for stmt in ast.parse(text).body:
        if not isinstance(stmt, ast.Assign):
            continue
        call = stmt.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == "DEFI_MATERIAU"):
            continue
        elas = keywords(call).get("ELAS")
        if elas is None:
            continue
        params = keywords(elas)
        E, nu = (float(ast.literal_eval(params[k])) for k in ("E", "NU"))
        for target in stmt.targets:
            if isinstance(target, ast.Name):
                result.append((target.id, E, nu))
    if not result:
        raise ValueError("No supported DEFI_MATERIAU/ELAS definitions")
    return result


def parse_group_material_assignments(text):
    mapping = {}
    for call in calls(text, "AFFE_MATERIAU"):
        for block in factors(keywords(call).get("AFFE")):
            if "MATER" not in block:
                continue
            names = items(block["MATER"])
            if len(names) != 1 or not isinstance(names[0], ast.Name):
                raise ValueError("Expected exactly one named material per AFFE factor")
            name = names[0].id
            if "GROUP_MA" in block:
                for group in groups(block["GROUP_MA"]):
                    mapping[group] = name
            elif "TOUT" in block and ast.literal_eval(block["TOUT"]) == "OUI":
                mapping["__ALL__"] = name
    if not mapping:
        raise ValueError("No supported AFFE_MATERIAU assignments")
    return mapping


def parse_boundary(text, kind, directions):
    result = []
    for call in calls(text, "AFFE_CHAR_MECA"):
        for block in factors(keywords(call).get(kind)):
            allowed_groups = ("GROUP_NO", "GROUP_MA") if kind == "DDL_IMPO" else ("GROUP_MA",)
            keys = [k for k in allowed_groups if k in block]
            if len(keys) != 1:
                raise ValueError(f"{kind}: expected one supported group selector")
            comps = {k: float(ast.literal_eval(block[k])) for k in directions if k in block}
            if not comps:
                raise ValueError(f"{kind}: no supported components")
            result.append({"groups": groups(block[keys[0]]), "components": comps,
                           "selector": keys[0]})
    return result


def parse_ddl_impo_blocks(text):
    return parse_boundary(text, "DDL_IMPO", ("DX", "DY", "DZ"))


def parse_force_face_blocks(text):
    return parse_boundary(text, "FORCE_FACE", ("FX", "FY", "FZ"))


def extend_node_groups(text, coords, group_nodes):
    # Reconstruct the two CREA_GROUP_NO patterns used by bonus105.comm.
    # This is not a general implementation of Code_Aster DEFI_GROUP.
    for call in calls(text, "DEFI_GROUP"):
        for block in factors(keywords(call).get("CREA_GROUP_NO")):
            if "GROUP_MA" in block:
                if ("CRIT_NOEUD" in block
                        and ast.literal_eval(block["CRIT_NOEUD"]) != "TOUS"):
                    raise ValueError("Only CRIT_NOEUD='TOUS' is supported")
                names = groups(block["GROUP_MA"])
                if "NOM" in block and len(names) != 1:
                    raise ValueError("Named multi-group creation is not supported")
                for name in names:
                    if not group_nodes.get(name):
                        raise ValueError(f"MED element group {name!r} is missing or empty")
                    dest = ast.literal_eval(block["NOM"]) if "NOM" in block else name
                    group_nodes[dest] = set(group_nodes[name])
            elif "OPTION" in block and ast.literal_eval(block["OPTION"]) == "PLAN":
                point = np.asarray(ast.literal_eval(block["POINT"]), dtype=float)
                normal = np.asarray(ast.literal_eval(block["VECT_NORMALE"]), dtype=float)
                tol = float(ast.literal_eval(block["PRECISION"]))
                norm = np.linalg.norm(normal)
                if norm == 0 or tol < 0:
                    raise ValueError("Invalid plane normal or tolerance")
                distance = np.abs((coords - point) @ (normal / norm))
                name = ast.literal_eval(block["NOM"])
                group_nodes[name] = set(np.flatnonzero(distance <= tol).tolist())
            else:
                raise ValueError("Unsupported CREA_GROUP_NO definition")
    return group_nodes


def checked_groups(original, text):
    def build(mesh, family_map):
        node_groups, triangle_groups = original(mesh, family_map)
        node_groups = extend_node_groups(text, np.asarray(mesh.points), node_groups)
        for block in parse_ddl_impo_blocks(text):
            for name in block["groups"]:
                if not node_groups.get(name):
                    raise ValueError(f"DDL_IMPO group {name!r} is missing or empty; "
                                     f"available groups: {sorted(node_groups)}")
                print(f"Constraint group {name}: {len(node_groups[name])} nodes")
        for block in parse_force_face_blocks(text):
            for name in block["groups"]:
                tris = triangle_groups.get(name, [])
                if not tris or not sum(len(t) for t in tris):
                    raise ValueError(f"FORCE_FACE group {name!r} has no triangles; "
                                     f"available triangle groups: {sorted(triangle_groups)}")
                if any(t.shape[1] != 3 for t in tris):
                    raise ValueError(f"FORCE_FACE group {name!r}: expected 3-node triangles")
                print(f"Traction group {name}: {sum(len(t) for t in tris)} triangles")
        return node_groups, triangle_groups
    return build


def load_family_name_map(med_path):
    """Find the actual mesh name and preserve all element-family groups."""
    with h5py.File(med_path, "r") as handle:
        ensemble = handle.get("ENS_MAA")
        if ensemble is None or len(ensemble) != 1:
            raise ValueError("Expected exactly one mesh under MED ENS_MAA")
        mesh_name = next(iter(ensemble))
        mesh = ensemble[mesh_name]
        candidates = [mesh.get("FAS"), handle.get(f"FAS/{mesh_name}")]
        candidates.extend(child.get("FAS") for child in mesh.values()
                          if isinstance(child, h5py.Group))
        families = next((f["ELEME"] for f in candidates
                         if f is not None and "ELEME" in f), None)
        if families is None:
            raise ValueError(f"No MED element families for mesh {mesh_name!r}; "
                             f"root FAS entries: {list(handle.get('FAS', {}))}")
        mapping = {}
        print(f"MED mesh name: {mesh_name}")
        print(f"MED family path: {families.name}")
        for key, family in families.items():
            if "NUM" in family.attrs:
                family_id = int(np.asarray(family.attrs["NUM"]).item())
            else:
                match = re.match(r"FAM_(-?\d+)(?:_|$)", key)
                if not match:
                    raise ValueError(f"Missing family NUM attribute: {family.name}")
                family_id = int(match.group(1))
            dataset = family.get("GRO/NOM")
            if dataset is None:
                continue
            raw = dataset[()]
            names = []
            for row in np.atleast_1d(raw):
                if isinstance(row, (str, np.str_)):
                    name = str(row).split("\x00", 1)[0].strip()
                else:
                    data = bytes(row) if isinstance(row, (bytes, np.bytes_)) else np.asarray(row, dtype=np.uint8).tobytes()
                    name = data.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
                if name and name not in names:
                    names.append(name)
            if family_id in mapping:
                raise ValueError(f"Duplicate MED element family ID {family_id}")
            mapping[family_id] = tuple(names)
            print(f"  Family {family_id}: {', '.join(names) or '(unnamed)'}")
        return mapping


def material_index_builder(mod, mesh_cache):
    def build(family_map, material_rows, group_assignments):
        mesh = mesh_cache["mesh"]
        idx, block = mod.locate_volume_block(mesh)
        tags = cell_tags(mesh, idx)
        lookup = {name: i for i, (name, _, _) in enumerate(material_rows, 1)}
        result = {}
        for tag in np.unique(tags):
            family_id = int(tag)
            names = family_map.get(family_id, ())
            choices = {group_assignments[n] for n in names if n in group_assignments}
            if len(choices) > 1:
                raise ValueError(f"Conflicting materials for MED family {family_id}: {names}")
            material = next(iter(choices), group_assignments.get("__ALL__"))
            if material not in lookup:
                raise ValueError(f"No valid material for tetrahedral family {family_id}, "
                                 f"groups={names}; COMM assignments={group_assignments}; "
                                 f"MED families={family_map}")
            result[family_id] = lookup[material]
            print(f"Tetrahedral family {family_id}: {np.count_nonzero(tags == tag)} "
                  f"elements -> {material}")
        if not result:
            raise ValueError("No tetrahedral material assignments")
        return result
    return build


def cell_tags(mesh, idx):
    tags_all = mesh.cell_data.get("cell_tags")
    if tags_all is None or len(tags_all) != len(mesh.cells):
        raise ValueError("MED cell_tags are absent or not aligned with cell blocks")
    tags = np.asarray(tags_all[idx], dtype=int).reshape(-1)
    if len(tags) != len(mesh.cells[idx].data):
        raise ValueError(f"MED cell tag count mismatch for {mesh.cells[idx].type}")
    return tags


def build_group_maps(mesh, family_map):
    nodes = defaultdict(set)
    triangles = defaultdict(list)
    for idx, block in enumerate(mesh.cells):
        tags = cell_tags(mesh, idx)
        data = np.asarray(block.data, dtype=int)
        for tag in np.unique(tags):
            names = family_map.get(int(tag), ())
            selected = data[tags == tag]
            for name in names:
                nodes[name].update(selected.ravel().tolist())
                if block.type == "triangle":
                    triangles[name].append(selected)
    for name in sorted(nodes):
        print(f"MED group {name}: {len(nodes[name])} nodes, "
              f"{sum(len(t) for t in triangles[name])} linear triangles")
    return nodes, triangles


def main():
    installed = Path(sysconfig.get_path("purelib")) / "main.py"
    if not installed.is_file():
        raise SystemExit("Run this wrapper with the Salome2Py pipx environment's Python.")
    spec = importlib.util.spec_from_file_location("_salome2py_installed", installed)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    args = mod.build_cli_parser().parse_args()
    if not args.comm_path.is_file():
        raise SystemExit(f"Command file not found: {args.comm_path}")
    text = args.comm_path.read_text()
    mod.parse_materials = parse_materials
    mod.parse_group_material_assignments = parse_group_material_assignments
    mod.parse_ddl_impo_blocks = parse_ddl_impo_blocks
    mod.parse_force_face_blocks = parse_force_face_blocks
    mod.load_family_name_map = load_family_name_map
    original_load = mod.load_salome_mesh
    mesh_cache = {}

    def load_mesh(path):
        mesh = original_load(path)
        mesh_cache["mesh"] = mesh
        return mesh

    mod.load_salome_mesh = load_mesh
    mod.build_tag_to_material_index = material_index_builder(mod, mesh_cache)
    mod.build_group_node_and_triangle_maps = checked_groups(build_group_maps, text)

    # Absolute MED path prevents the empty case-directory name bug.
    argv = [str(args.med_path.resolve()), str(args.comm_path.resolve())]
    if args.mater:
        argv.append("-m")
    if args.boundary:
        argv.append("-b")
    if args.output is not None:
        argv.extend(["-o", str(args.output)])
    mod.main(argv)


if __name__ == "__main__":
    main()
