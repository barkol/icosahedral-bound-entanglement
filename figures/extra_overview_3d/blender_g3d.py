"""Blender 4.5 (headless) rendering of the surfaces of figure 1. Usage: blender -b -P blender_g3d.py --
<panel:terrain|rod> <name> <az> <el> <W> <H> <samples>. Input: data/scene.json (from prep_scene.py). Output:
render/<panel>_<name>.png (RGBA, transparent background) and render/<panel>_<name>_anchors.json (2D positions of labelled points)."""
import bpy, bmesh, json, math, sys, os
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
TU = os.path.dirname(os.path.abspath(bpy.data.filepath)) if bpy.data.filepath else os.getcwd()
args = sys.argv[sys.argv.index("--") + 1:]
panel, nazwa, az, el, W, H, SAMPLES = args[0], args[1], float(args[2]), float(args[3]), int(args[4]), int(args[5]), int(args[6])
S = json.load(open(os.path.join(TU, "data", "scene.json"))); os.makedirs(os.path.join(TU, "render"), exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
def lin(c): return [(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c]
def mat_solid(name, rgb, rough=0.55, alpha=1.0, emit=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); pb = nt.nodes.new("ShaderNodeBsdfPrincipled")
    pb.inputs["Base Color"].default_value = (*lin(rgb), 1); pb.inputs["Roughness"].default_value = rough
    if emit: pb.inputs["Emission Color"].default_value = (*lin(rgb), 1); pb.inputs["Emission Strength"].default_value = emit
    if alpha < 1:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader"); mx.inputs[0].default_value = alpha
        nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(pb.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs[0])
    else: nt.links.new(pb.outputs[0], out.inputs[0])
    return m
def mat_vcol(name, alpha=1.0, wire=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); pb = nt.nodes.new("ShaderNodeBsdfPrincipled"); at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "Col"
    pb.inputs["Roughness"].default_value = 0.5; nt.links.new(at.outputs["Color"], pb.inputs["Base Color"]); last = pb.outputs[0]
    if wire > 0:
        wf = nt.nodes.new("ShaderNodeWireframe"); wf.inputs["Size"].default_value = wire; wf.use_pixel_size = False
        dk = nt.nodes.new("ShaderNodeBsdfDiffuse"); dk.inputs["Color"].default_value = (0.02, 0.02, 0.02, 1)
        mw = nt.nodes.new("ShaderNodeMixShader"); nt.links.new(wf.outputs["Fac"], mw.inputs[0]); nt.links.new(last, mw.inputs[1]); nt.links.new(dk.outputs[0], mw.inputs[2]); last = mw.outputs[0]
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader"); mu = nt.nodes.new("ShaderNodeMath"); mu.operation = "MULTIPLY"
    mu.inputs[1].default_value = alpha; nt.links.new(at.outputs["Alpha"], mu.inputs[0]); nt.links.new(mu.outputs[0], mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(last, mx.inputs[2]); last = mx.outputs[0]
    nt.links.new(last, out.inputs[0]); return m
def obj_from(name, verts, faces, cols=None, mat=None):
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    for p in me.polygons: p.use_smooth = True
    if cols is not None:
        ca = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        for i, c in enumerate(cols): ca.data[i].color = (*lin(c[:3]), c[3] if len(c) > 3 else 1.0)
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    if mat: ob.data.materials.append(mat)
    return ob
def cyl(p0, p1, r, mat, name="c"):
    p0, p1 = Vector(p0), Vector(p1); d = p1 - p0; L = d.length
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=L, location=(p0 + p1) / 2, vertices=16)
    ob = bpy.context.active_object; ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); ob.data.materials.append(mat); ob.name = name
    for pl in ob.data.polygons: pl.use_smooth = True
    return ob
def sph(c, r, mat, name="s"):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=c, segments=48, ring_count=24); ob = bpy.context.active_object
    ob.data.materials.append(mat); ob.name = name
    for pl in ob.data.polygons: pl.use_smooth = True
    return ob
def box(lo, hi, mat, name="b"):
    cx = [(lo[i] + hi[i]) / 2 for i in range(3)]; bpy.ops.mesh.primitive_cube_add(location=cx); ob = bpy.context.active_object
    ob.scale = [(hi[i] - lo[i]) / 2 for i in range(3)]; ob.data.materials.append(mat); ob.name = name; return ob
def colt(x): i = max(0, min(63, int(round(63 * x)))); return S["col_t"][i]
INK = (0.08, 0.08, 0.08)
M_AX = mat_solid("ax", INK, 0.6); M_GR = mat_solid("grid", (0.80, 0.80, 0.80), 0.8); M_FL = mat_solid("floor", (0.84, 0.87, 0.92), 0.9)
anch = {}
if panel == "terrain":
    a, p = S["a"], S["p"]; TM = S["TMAX"]; KX, KY, KZ = 12.5, 85.0, 50.0; PM = 0.07
    X = lambda av: (av - 0.1) * KX; Y = lambda pv: pv * KY; Z = lambda tv: tv * KZ
    import numpy as np
    SUB = 8
    def fine(T):
        T = np.array(T); ai = np.interp(np.linspace(0, len(a) - 1, (len(a) - 1) * SUB + 1), range(len(a)), a)
        pi = np.interp(np.linspace(0, len(p) - 1, (len(p) - 1) * SUB + 1), range(len(p)), p)
        U = np.array([np.interp(np.linspace(0, len(p) - 1, len(pi)), range(len(p)), row) for row in T])
        V = np.array([np.interp(np.linspace(0, len(a) - 1, len(ai)), range(len(a)), U[:, j]) for j in range(U.shape[1])]).T
        return ai.tolist(), pi.tolist(), V.tolist()
    def surf(key, alpha, wire, nm, solid=True, off=0.0):
        a, p, T = fine(S[key]); verts, cols, idx = [], [], {}
        for i in range(len(a)):
            for j in range(len(p)):
                idx[(i, j)] = len(verts); verts.append((X(a[i]) - off, Y(p[j]) - off, Z(T[i][j]) + 0.004)); cols.append(colt(T[i][j] / TM) + [min(1.0, T[i][j] / 0.003)])
        faces = [(idx[(i, j)], idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]) for i in range(len(a) - 1) for j in range(len(p) - 1)
                 ]
        # side walls (p=0, a=min, a=max) for floor: block under surface
        def wall(path):
            for k in range(len(path) - 1):
                (i0, j0), (i1, j1) = path[k], path[k + 1]
                if max(T[i0][j0], T[i1][j1]) <= 1e-6: continue
                b = []
                for (i, j) in ((i0, j0), (i1, j1)):
                    b.append(len(verts)); verts.append((X(a[i]) - off, Y(p[j]) - off, 0.0)); cols.append(colt(0.0) + [min(1.0, T[i][j] / 0.003)])
                    b.append(len(verts)); verts.append((X(a[i]) - off, Y(p[j]) - off, Z(T[i][j]) + 0.004)); cols.append(colt(T[i][j] / TM) + [min(1.0, T[i][j] / 0.003)])
                faces.append((b[0], b[2], b[3], b[1]))
        if solid:
            wall([(i, 0) for i in range(len(a))]); wall([(0, j) for j in range(len(p))]); wall([(len(a) - 1, j) for j in range(len(p))])
        return obj_from(nm, verts, faces, cols, mat_vcol(nm, alpha, wire))
    xa, ya = X(1.0 - 0.1 + 0.1), Y(PM)
    box((-0.3, -0.3, -0.12), (X(0.9) + 0.3, Y(PM) + 0.3, -0.02), M_FL, "floor")
    for av in (0.1, 0.3, 0.5, 0.7, 0.9): cyl((X(av), 0, 0), (X(av), Y(PM), 0), 0.012, M_GR)
    for pv in (0.0, 0.02, 0.04, 0.06): cyl((0, Y(pv), 0), (X(0.9), Y(pv), 0), 0.012, M_GR)
    surf("t_ccnr", 1.0, 0.0, "ccnr"); surf("t_fnf", 1.0, 0.0, "fnf", off=0.03); _c = surf("t_cert", 0.55, 0.0, "cert", off=0.06); _c.visible_shadow = False
    # profile p=0 (front view) as tubes in category colors
    for key, ck in (("t_ccnr", "ccnr"), ("t_fnf", "fnf"), ("t_cert", "cert")):
        mc = mat_solid("pr_" + key, S["turbo_cat"][ck], 0.4)
        for i in range(len(a) - 1):   # line style for grayscale scale: cert continuous, FNF dashed, CCNR dotted (only spheres)
            if key == "t_cert" or (key == "t_fnf" and i % 2 == 0): cyl((X(a[i]), 0, Z(S[key][i][0])), (X(a[i + 1]), 0, Z(S[key][i + 1][0])), 0.045, mc)
        for i in range(len(a)):
            if key != "t_fnf": sph((X(a[i]), 0, Z(S[key][i][0])), 0.07 if key == "t_ccnr" else 0.045, mc)
    mo = mat_solid("opt", S["turbo_cat"]["opt"], 0.35)
    for m in S["opt_markers"]: sph((X(m["a"]), Y(m["p"]), Z(m["t"])), 0.17, mo, "opt")
    # osie
    cyl((0, 0, 0), (X(0.9), 0, 0), 0.03, M_AX); cyl((0, 0, 0), (0, Y(PM), 0), 0.03, M_AX); cyl((0, 0, 0), (0, 0, Z(0.07)), 0.03, M_AX)
    for av in (0.1, 0.5, 0.9): cyl((X(av), 0, 0), (X(av), -0.22, 0), 0.025, M_AX)
    for pv in (0.0, 0.02, 0.04, 0.06): cyl((0, Y(pv), 0), (-0.22, Y(pv), 0), 0.025, M_AX)
    for tv in (0.0, 0.03, 0.06): cyl((0, 0, Z(tv)), (-0.22, 0, Z(tv)), 0.025, M_AX)
    ia = lambda v: min(range(len(a)), key=lambda k: abs(a[k] - v))
    A3 = lambda av, pv, tv: (X(av), Y(pv), Z(tv))
    anch = {"x_ticks": {str(v): A3(v, 0, 0) for v in (0.1, 0.5, 0.9)}, "y_ticks": {str(v): A3(0.1, v, 0) for v in (0.0, 0.02, 0.04, 0.06)},
            "z_ticks": {str(v): A3(0.1, 0, v) for v in (0.0, 0.03, 0.06)},
            "x_name": A3(0.5, 0, 0), "y_name": A3(0.1, 0.03, 0), "z_name": A3(0.1, 0, 0.066),
            "cert": A3(0.20, 0.018, S["t_cert"][ia(0.2)][int(round(0.018 / (p[1] - p[0])))]), "fnf": A3(0.60, 0.0, S["t_fnf"][ia(0.6)][0]),
            "ccnr": A3(0.88, 0.0, S["t_ccnr"][ia(0.88)][0]), "opt": [A3(m["a"], m["p"], m["t"]) for m in S["opt_markers"]],
            "floor": A3(0.65, 0.055, 0.0), "box": [A3(av, pv, tv) for av in (0.1, 0.9) for pv in (0, PM) for tv in (0, 0.07)]}
    TARGET = Vector((X(0.5), Y(0.05), Z(0.025)))
else:  # rod
    I = S["ico"]; pg, mg = I["p"], I["margin"]; KX, KZ, D = 30.0, 15.0, 0.9
    verts, cols, faces = [], [], []
    for k, (pv, m) in enumerate(zip(pg, mg)):
        zc = colt(min(m / 0.1667, 1.0)); z = m * KZ
        for (y, zz) in ((0, 0), (0, z), (D, z), (D, 0)): verts.append((pv * KX, y, zz)); cols.append(zc)
    for k in range(len(pg) - 1):
        b0, b1 = 4 * k, 4 * (k + 1)
        faces += [(b0 + 0, b1 + 0, b1 + 1, b0 + 1), (b0 + 1, b1 + 1, b1 + 2, b0 + 2), (b0 + 2, b1 + 2, b1 + 3, b0 + 3)]
    obj_from("ramp", verts, faces, cols, mat_vcol("ramp", 1.0, 0.0))
    box((-0.3, -0.5, -0.14), (0.3 * KX + 0.3, D + 0.5, -0.02), M_FL, "floor")
    for pv in (0.0, 0.1, 0.2, 0.3): cyl((pv * KX, -0.5, 0), (pv * KX, D + 0.5, 0), 0.012, M_GR)
    ms = mat_solid("sep", (0.62, 0.62, 0.62), 0.6); box((I["p_sep"] * KX, 0, 0), (0.3 * KX, D, 0.09), ms, "separable")
    mw = mat_solid("win", S["turbo_cat"]["fnf"], 0.4, alpha=0.22); box((I["win"][0] * KX, -0.35, 0.0), (I["win"][1] * KX, D + 0.35, 3.2), mw, "window")
    mp = mat_solid("ppt", S["turbo_cat"]["cert"], 0.4); cyl((0, D + 0.3, 0.0), (0.3 * KX, D + 0.3, 0.0), 0.07, mp, "ppt")
    mm = mat_solid("meas", S["turbo_cat"]["opt"], 0.35); zm = mg[min(range(len(pg)), key=lambda k: abs(pg[k] - I["p_meas"]))] * KZ
    sph((I["p_meas"] * KX, D / 2, zm), 0.26, mm, "meas")
    cyl((0, -0.5, 0), (0.3 * KX, -0.5, 0), 0.03, M_AX); cyl((0, -0.5, 0), (0, -0.5, 0.18 * KZ), 0.03, M_AX)
    for pv in (0.0, 0.1, 0.2, 0.3): cyl((pv * KX, -0.5, 0), (pv * KX, -0.5, -0.22), 0.025, M_AX)
    for mv in (0.0, 0.1): cyl((0, -0.5, mv * KZ), (-0.22, -0.5, mv * KZ), 0.025, M_AX)
    A3 = lambda pv, y, z: (pv * KX, y, z)
    anch = {"x_ticks": {str(v): A3(v, -0.5, -0.22) for v in (0.0, 0.1, 0.2, 0.3)}, "z_ticks": {str(v): (-0.22, -0.5, v * KZ) for v in (0.0, 0.1)},
            "x_name": A3(0.15, -0.5, -0.22), "z_name": (0, -0.5, 0.18 * KZ), "ramp": A3(0.04, 0.0, mg[8] * KZ), "meas": (I["p_meas"] * KX, D / 2, zm),
            "win_top": A3((I["win"][0] + I["win"][1]) / 2, D / 2, 3.2), "sep": A3(0.25, D / 2, 0.09), "ppt": A3(0.10, D + 0.3, 0.0),
            "box": [A3(0, -0.5, 0), A3(0.3, D + 0.5, 0), A3(0, -0.5, 3.4), A3(0.3, D + 0.5, 3.4), A3(-0.03, -0.5, -0.5)]}
    TARGET = Vector((0.15 * KX, D / 2, 1.2))
sc = bpy.context.scene
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 0.9
bpy.ops.object.light_add(type="SUN", location=(-6, -8, 14)); su = bpy.context.active_object; su.data.energy = 2.8; su.data.angle = math.radians(18); su.rotation_euler = (math.radians(48), math.radians(8), math.radians(-35))
bpy.ops.object.camera_add(); cam = bpy.context.active_object; sc.camera = cam; cam.data.type = "ORTHO"; cam.data.sensor_fit = "HORIZONTAL"
d = 40.0; azr, elr = math.radians(az), math.radians(el)
cam.location = TARGET + Vector((d * math.cos(elr) * math.sin(azr), -d * math.cos(elr) * math.cos(azr), d * math.sin(elr)))
cam.rotation_euler = (TARGET - cam.location).to_track_quat("-Z", "Y").to_euler()
sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.resolution_percentage = 100
bpy.context.view_layer.update()
inv = cam.matrix_world.inverted(); pts = [inv @ Vector(c) for c in anch["box"]] + ([inv @ Vector(m) for m in anch.get("opt", [])])
xs, ys = [q.x for q in pts], [q.y for q in pts]; asp = H / W; mrg = 1.10
sc_w = max((max(xs) - min(xs)) * 1.06, (max(ys) - min(ys)) * 1.26 / asp); cam.data.ortho_scale = sc_w
cam.data.shift_x = ((max(xs) + min(xs)) / 2) / sc_w; cam.data.shift_y = ((max(ys) + min(ys)) / 2) / sc_w
bpy.context.view_layer.update()
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 6; sc.cycles.film_exposure = 1.0
sc.render.film_transparent = True; sc.view_settings.view_transform = "Standard"; sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"; sc.render.image_settings.color_depth = "8"
sc.render.threads_mode = "FIXED"; sc.render.threads = 24
def proj(v):
    q = world_to_camera_view(sc, cam, Vector(v)); return [float(q.x * W), float((1 - q.y) * H)]
def conv(o):
    if isinstance(o, dict): return {k: conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)) and len(o) == 3 and all(isinstance(t, (int, float)) for t in o): return proj(o)
    if isinstance(o, list): return [conv(t) for t in o]
    return o
out = os.path.join(TU, "render", f"{panel}_{nazwa}")
json.dump({"W": W, "H": H, "az": az, "el": el, "pix": conv(anch)}, open(out + "_anchors.json", "w"))
sc.render.filepath = out + ".png"; bpy.ops.render.render(write_still=True); print("RENDER OK", out)
