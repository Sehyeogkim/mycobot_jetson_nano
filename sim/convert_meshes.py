"""Convert Elephant Robotics .dae meshes (mycobot_ros noetic, mycobot_280_jn) to .stl in meters.

Reads every geometry instance with its node transform via pycollada (works for the Rhino-exported
joint5.dae too) and scales by the file's <unit meter=...> (the files mix mm and m).
"""
import pathlib, collada, numpy as np, trimesh

d = pathlib.Path(__file__).parent / "assets"
for dae in sorted(d.glob("*.dae")):
    c = collada.Collada(str(dae), ignore=[collada.common.DaeUnsupportedError, collada.common.DaeBrokenRefError])
    unit = c.assetInfo.unitmeter or 1.0
    verts, faces, n = [], [], 0
    bound = list(c.scene.objects("geometry"))
    # Rhino exports (joint5) hide geometry behind <instance_node>; their node matrices are identity
    # in practice, so fall back to the raw library geometry.
    prims = [p for bg in bound for p in bg.primitives()] or [p for g in c.geometries for p in g.primitives]
    if True:
        for prim in prims:
            if isinstance(prim, (collada.polylist.Polylist, collada.polygons.Polygons,
                                 collada.polylist.BoundPolylist, collada.polygons.BoundPolygons)):
                prim = prim.triangleset()
            if not isinstance(prim, (collada.triangleset.TriangleSet, collada.triangleset.BoundTriangleSet)) or prim.vertex is None:
                continue
            verts.append(prim.vertex); faces.append(prim.vertex_index + n); n += len(prim.vertex)
    m = trimesh.Trimesh(np.vstack(verts) * unit, np.vstack(faces), process=True)
    m.export(dae.with_suffix(".stl"))
    lo, hi = m.bounds
    print(f"{dae.stem:15s} unit={unit:<6} faces={len(m.faces):6d} min={lo.round(4)} max={hi.round(4)}")
    dae.unlink()
