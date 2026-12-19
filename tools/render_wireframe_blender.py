"""Render meshes with topology edges and camera-only face fill (CLI default: 85%)."""

import argparse
import csv
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def srgb_to_linear(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
  """Blender shader inputs are linear light; palettes are far easier to read as hex."""
  channels = [int(hex_color[index:index + 2], 16) / 255.0 for index in (1, 3, 5)]
  return (*[c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
            for c in channels], alpha)


# Light, low-chroma studio palettes. SIGGRAPH geometry papers keep the surface
# near-neutral so that silhouette, curvature and topology defects stay readable
# instead of competing with hue; saturated colour is reserved for scalar-field
# overlays. `surface` is the vertical gradient read bottom -> middle -> top, so
# it should run dark to light for the shading to look lit from above.
PALETTES = {
  # The original hand-tuned ramp and the default: cool blue-grey at the bottom,
  # neutral through the middle, warm tan at the top. It already carries a
  # colour-temperature shift on top of the dark-to-light one, which is why it
  # reads with more depth than the single-hue palettes below.
  # Exact sRGB of the linear tuples used for the default clay/wireframe studio look.
  "legacy": {
    "surface": ("#819EA4", "#AAB6B3", "#CBBFAC"),
    "wireframe": "#24353F",
    "world": "#F6F6F6",
    "ground": "#FCFCFC",
  },
  # Matte neutral clay, the ZBrush/MeshLab convention. No hue of its own to
  # fight the wireframe.
  "clay": {
    "surface": ("#9C9080", "#C4B8A6", "#E8E1D5"),
    "wireframe": "#3B342A",
    "world": "#F4F2EE",
    "ground": "#FAF8F5",
  },
  # Cool blue-grey, the most common look in mesh-processing papers.
  "slate": {
    "surface": ("#75899C", "#A6B9C9", "#DAE3EB"),
    "wireframe": "#222E3A",
    "world": "#F0F3F6",
    "ground": "#F7F9FB",
  },
  # Warm terracotta, the Pixar/Disney single-object look. Reads well on print.
  "terracotta": {
    "surface": ("#B4784E", "#D9A67C", "#F0D8C2"),
    "wireframe": "#452716",
    "world": "#F7F1EA",
    "ground": "#FBF6F1",
  },
  # Celadon green, frequent in remeshing / subdivision figures.
  "celadon": {
    "surface": ("#789C8A", "#A4C2B2", "#DAE6DE"),
    "wireframe": "#1D3128",
    "world": "#F0F5F2",
    "ground": "#F7FAF8",
  },
}

# Selected once in main(); the render helpers read it rather than threading a
# palette argument through an already long call chain.
PALETTE = PALETTES["legacy"]

# The shadow should read as a faint tint pooling at the contact edge, not a cast
# silhouette. A broad emitter blurs the penumbra, and lifting the ambient world
# light fills the umbra so what is left is pale.
GROUND_KEY_SIZE = 6.0
GROUND_WORLD_LIFT = 0.40


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--manifest", required=True,
                      help="CSV with columns uid,mesh_path,out_path and optional "
                           "camera_direction,camera_up (space-separated triples) that "
                           "override --camera-direction/--camera-up per row")
  parser.add_argument("--resolution", type=int, default=768)
  parser.add_argument("--samples", type=int, default=128, help="Cycles samples per pixel")
  parser.add_argument("--device", default="OPTIX", choices=("OPTIX", "CUDA", "HIP", "METAL", "CPU"),
                      help="Cycles compute device")
  parser.add_argument("--denoiser", default="OPTIX", choices=("OPTIX", "OPENIMAGEDENOISE", "NONE"),
                      help="OPTIX denoises on the GPU; OPENIMAGEDENOISE is CPU-only and "
                           "dominates batch runtime")
  parser.add_argument("--edge-thickness", type=float, default=1.0, help="Wire size in screen pixels")
  parser.add_argument("--rotation", type=float, nargs=3, default=(-90.0, 0.0, 0.0))
  parser.add_argument(
      "--camera-direction", type=float, nargs=3, default=None,
      metavar=("X", "Y", "Z"),
      help="Viewing direction expressed in the mesh file's OWN axes, i.e. the same "
           "coordinates a viewer shows, so a three.js `camera.position - target` can "
           "be passed straight through. The MESH is rotated to present this view to a "
           "fixed studio camera, which keeps the lights in place. Only the "
           "direction matters; distance is fixed because meshes are normalized.")
  parser.add_argument(
      "--camera-up", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
      help="Screen-up vector for the requested view, in the same axes as "
           "--camera-direction. Pass the viewer's own up (three.js: (0,1,0) rotated by "
           "camera.quaternion) to reproduce its roll. This matters most for a Z-up mesh "
           "in a Y-up viewer, where the view direction can be near-parallel to the up "
           "axis and any guessed roll is unstable. Defaults to +Y in the mesh's axes.")
  parser.add_argument(
      "--ortho-scale", type=float, default=None,
      help="Orthographic frame width; smaller zooms in (default 3.25).")
  parser.add_argument(
      "--ground", action="store_true",
      help="Add a shadow-catcher floor under the mesh. Off by default; either way "
           "the key light stays broad so shadows read as a faint crevice tint "
           "rather than a hard cast silhouette.")
  parser.add_argument(
      "--palette", default="legacy", choices=tuple(PALETTES),
      help="Studio colour scheme; all are low-chroma so geometry stays readable.")
  parser.add_argument(
      "--headlight", type=float, default=0.0,
      help="Energy of a shadowless light on the camera axis. Off by default: "
           "once --self-shadow is off the uniform world already reaches every "
           "normal, and measured at 140 this only overexposes the object.")
  parser.add_argument(
      "--ambient-floor", type=float, default=0.03,
      help="Weight of a camera-ray-only emitter added to every face. Backstop "
           "for fully enclosed cavities, which no amount of ambient light can "
           "reach. Raises the darkest value off pure black; highlights barely move.")
  parser.add_argument(
      "--face-fill", type=float, default=0.85,
      help="Mix camera-visible faces with uniform same-colour illumination (0 to 1). "
           "Default 0.85 reduces dark interior/exterior contrast; 0 disables the fill, "
           "0.6 retains more shape shading, and 1 removes directional face shading. "
           "Wireframe colour, width and strength are preserved.")
  parser.add_argument(
      "--face-fill-strength", type=float, default=1.4,
      help="Brightness of the uniform face-fill colour (default 1.4). "
           "The fill affects camera rays only, not bounce lighting or cast shadows.")
  parser.add_argument(
      "--world-strength", type=float, default=1.0,
      help="Uniform ambient level. With --self-shadow off this is the light that "
           "reaches into seams and holes, so it is the main knob for how dark a "
           "crevice reads. Measured on a car grille: 1.0 lifts the gash to mid "
           "grey while keeping the key light's modelling; 1.6 and above wash the "
           "shape out. Ignored when --ground is set.")
  parser.add_argument(
      "--self-shadow", action="store_true",
      help="Let the mesh cast and receive shadows. Off by default: a shell "
           "shadows its own cavities, which is what renders a seam as a black "
           "gash. Required for --ground to show a contact shadow.")
  argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
  args = parser.parse_args(argv)
  if not 0.0 <= args.face_fill <= 1.0:
    parser.error("--face-fill must be between 0 and 1")
  if not math.isfinite(args.face_fill_strength) or args.face_fill_strength < 0.0:
    parser.error("--face-fill-strength must be finite and nonnegative")
  return args


def clear_scene() -> None:
  bpy.ops.object.select_all(action="SELECT")
  bpy.ops.object.delete()
  for material in bpy.data.materials:
    bpy.data.materials.remove(material)
  for light in bpy.data.lights:
    bpy.data.lights.remove(light)
  for camera in bpy.data.cameras:
    bpy.data.cameras.remove(camera)


def add_ambient_floor(material: bpy.types.Material, strength: float,
                      base_color: bpy.types.NodeSocket,
                      shader: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
  """Lift the darkest pixels off pure black without touching the highlights.

  Driving the emitter from the same base colour as the BSDF keeps the wireframe
  relatively darker than the surface. Gated on `Is Camera Ray` so it contributes
  nothing to bounce lighting.
  """
  nodes = material.node_tree.nodes
  links = material.node_tree.links

  light_path = nodes.new("ShaderNodeLightPath")
  gate = nodes.new("ShaderNodeMath")
  gate.operation = "MULTIPLY"
  gate.inputs[1].default_value = strength
  emission = nodes.new("ShaderNodeEmission")
  add_shader = nodes.new("ShaderNodeAddShader")

  links.new(base_color, emission.inputs["Color"])
  links.new(light_path.outputs["Is Camera Ray"], gate.inputs[0])
  links.new(gate.outputs["Value"], emission.inputs["Strength"])
  links.new(shader, add_shader.inputs[0])
  links.new(emission.outputs["Emission"], add_shader.inputs[1])
  return add_shader.outputs["Shader"]


def add_shadowless(material: bpy.types.Material,
                   shader: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
  """Make the surface invisible to shadow rays: it receives light but casts none.

  This is the actual fix for black seams. A hole or crevice in a shell is dark
  for two compounding reasons, and only killing both helps:

  1. Occlusion -- the shell blocks the key light and the world from the cavity.
  2. Orientation -- a crevice wall's normal is roughly perpendicular to the
     sight line, so even unoccluded light arrives at grazing incidence.

  A shadowless light on the camera axis only addresses (1) and measurably fails
  on deep slots such as a car grille. Turning the whole surface transparent to
  shadow rays addresses (1) for *every* light including the uniform world, so a
  crevice wall collects roughly the hemisphere of ambient light its normal
  faces, whatever that normal is. That is winding-independent, which matters
  because stitched meshes have no reliable winding.

  What it costs is self-shadowing and cast shadows, so the object goes flatter
  and needs `--ground` off. That is the usual look for a technical clay render
  anyway: shape comes from the Lambert term, not from cast shadows.
  """
  nodes = material.node_tree.nodes
  links = material.node_tree.links

  light_path = nodes.new("ShaderNodeLightPath")
  transparent = nodes.new("ShaderNodeBsdfTransparent")
  mix_shader = nodes.new("ShaderNodeMixShader")

  links.new(light_path.outputs["Is Shadow Ray"], mix_shader.inputs[0])
  links.new(shader, mix_shader.inputs[1])
  links.new(transparent.outputs["BSDF"], mix_shader.inputs[2])
  return mix_shader.outputs["Shader"]


def add_face_fill(material: bpy.types.Material, weight: float, strength: float,
                  base_color: bpy.types.NodeSocket, wire_mask: bpy.types.NodeSocket,
                  shader: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
  """Compress face lighting contrast while preserving the original wire shader."""
  nodes, links = material.node_tree.nodes, material.node_tree.links
  light_path = nodes.new("ShaderNodeLightPath")
  not_wire = nodes.new("ShaderNodeMath")
  not_wire.operation = "SUBTRACT"
  not_wire.inputs[0].default_value = 1.0
  links.new(wire_mask, not_wire.inputs[1])

  # Keep both wire pixels and non-camera rays on the original shader.
  camera_surface = nodes.new("ShaderNodeMath")
  camera_surface.operation = "MULTIPLY"
  links.new(not_wire.outputs[0], camera_surface.inputs[0])
  links.new(light_path.outputs["Is Camera Ray"], camera_surface.inputs[1])
  factor = nodes.new("ShaderNodeMath")
  factor.operation = "MULTIPLY"
  factor.inputs[1].default_value = weight
  links.new(camera_surface.outputs[0], factor.inputs[0])

  uniform = nodes.new("ShaderNodeEmission")
  uniform.inputs["Strength"].default_value = strength
  links.new(base_color, uniform.inputs["Color"])
  blend = nodes.new("ShaderNodeMixShader")
  links.new(factor.outputs[0], blend.inputs[0])
  links.new(shader, blend.inputs[1])
  links.new(uniform.outputs[0], blend.inputs[2])
  return blend.outputs[0]


def make_gradient_material(name: str, edge_thickness: float,
                           ambient_floor: float = 0.0,
                           cast_shadow: bool = True,
                           face_fill: float = 0.0,
                           face_fill_strength: float = 1.4) -> bpy.types.Material:
  material = bpy.data.materials.new(name)
  surface = [srgb_to_linear(color) for color in PALETTE["surface"]]
  material.diffuse_color = surface[1]
  material.use_nodes = True

  nodes = material.node_tree.nodes
  links = material.node_tree.links
  bsdf = nodes.get("Principled BSDF")
  bsdf.inputs["Roughness"].default_value = 0.68

  geometry = nodes.new("ShaderNodeNewGeometry")
  separate_xyz = nodes.new("ShaderNodeSeparateXYZ")
  map_range = nodes.new("ShaderNodeMapRange")
  map_range.name = "GradientRange"
  color_ramp = nodes.new("ShaderNodeValToRGB")
  wireframe = nodes.new("ShaderNodeWireframe")
  mix = nodes.new("ShaderNodeMixRGB")

  map_range.inputs["From Min"].default_value = -1.15
  map_range.inputs["From Max"].default_value = 1.15
  map_range.inputs["To Min"].default_value = 0.0
  map_range.inputs["To Max"].default_value = 1.0
  map_range.clamp = True

  ramp = color_ramp.color_ramp
  ramp.interpolation = "EASE"
  ramp.elements[0].position = 0.02
  ramp.elements[0].color = surface[0]
  ramp.elements[1].position = 1.0
  ramp.elements[1].color = surface[2]
  middle = ramp.elements.new(0.48)
  middle.color = surface[1]

  wireframe.use_pixel_size = True
  wireframe.inputs["Size"].default_value = edge_thickness
  mix.blend_type = "MIX"
  mix.inputs["Color2"].default_value = srgb_to_linear(PALETTE["wireframe"])

  links.new(geometry.outputs["Position"], separate_xyz.inputs["Vector"])
  links.new(separate_xyz.outputs["Z"], map_range.inputs["Value"])
  links.new(map_range.outputs["Result"], color_ramp.inputs["Fac"])
  links.new(color_ramp.outputs["Color"], mix.inputs["Color1"])
  links.new(wireframe.outputs["Fac"], mix.inputs["Fac"])
  links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])

  shader = bsdf.outputs["BSDF"]
  if ambient_floor > 0:
    shader = add_ambient_floor(material, ambient_floor, mix.outputs["Color"], shader)
  if not cast_shadow:
    shader = add_shadowless(material, shader)
  if face_fill > 0:
    shader = add_face_fill(material, face_fill, face_fill_strength,
                           color_ramp.outputs["Color"], wireframe.outputs["Fac"], shader)
  links.new(shader, nodes.get("Material Output").inputs["Surface"])
  return material


def fit_gradient_to_bounds(material: bpy.types.Material, mins: Vector, maxs: Vector) -> None:
  """Stretch the vertical colour ramp over the object's real Z extent.

  The ramp is mapped over a fixed [-1.15, 1.15], which is the half-extent of the
  *longest* axis after normalization. Anything flat -- a car, a table, a shoe --
  is much shorter than that vertically, so it only samples a narrow band around
  the middle of the ramp and the gradient is invisible: measured on a car, Z
  spans just 0.33-0.67 of the ramp, so neither end colour is ever reached.
  Fitting the range to the actual Z extent makes the whole palette reachable on
  every object, whatever its aspect ratio.

  Must run after the mesh is normalized and reoriented, since both change Z.
  """
  node = material.node_tree.nodes["GradientRange"]
  node.inputs["From Min"].default_value = mins.z
  node.inputs["From Max"].default_value = maxs.z


def import_obj(path: Path) -> list[bpy.types.Object]:
  before = set(bpy.context.scene.objects)
  suffix = path.suffix.lower()
  if suffix == ".ply":
    # The OBJ importer defaults to forward=-Z / up=Y and silently rotates the
    # mesh; the PLY importer defaults to forward=Y / up=Z and imports as-is.
    # Force PLY through the OBJ convention so both formats land in the same
    # orientation and --rotation means the same thing for each.
    if hasattr(bpy.ops.wm, "ply_import"):
      bpy.ops.wm.ply_import(
          filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y")
    else:
      bpy.ops.import_mesh.ply(filepath=str(path))
  elif suffix in (".glb", ".gltf"):
    # Blender's glTF importer takes no axis arguments and does not land in the same
    # convention the .obj/.ply branches are forced into: a MeshFlow .glb comes in a
    # quarter turn off, which silently rotates that column in a comparison figure.
    # Refuse instead of rendering something wrong; convert first, e.g. with
    # compare_mesh_methods.py::blender_ready_mesh (trimesh re-export to .obj).
    raise RuntimeError(
        f"glTF is not supported because its import convention disagrees with the "
        f"forced .obj/.ply convention; re-export to .obj first: {path}")
  elif bpy.app.version >= (4, 0, 0):
    bpy.ops.wm.obj_import(filepath=str(path))
  else:
    bpy.ops.import_scene.obj(filepath=str(path))
  imported = [obj for obj in bpy.context.scene.objects if obj not in before and obj.type == "MESH"]
  if not imported:
    raise RuntimeError(f"No mesh objects imported from {path}")
  return imported


def combined_bounds(objects: list[bpy.types.Object]) -> tuple[Vector, Vector]:
  points = []
  for obj in objects:
    for corner in obj.bound_box:
      points.append(obj.matrix_world @ Vector(corner))
  mins = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
  maxs = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
  return mins, maxs


def normalize_objects(objects: list[bpy.types.Object]) -> None:
  mins, maxs = combined_bounds(objects)
  center = (mins + maxs) * 0.5
  scale = 2.3 / max((maxs - mins).x, (maxs - mins).y, (maxs - mins).z)
  for obj in objects:
    obj.location = (obj.location - center) * scale
    obj.scale = tuple(component * scale for component in obj.scale)
  bpy.context.view_layer.update()


def rotate_objects(objects: list[bpy.types.Object], rotation: tuple[float, float, float]) -> None:
  rotation_rad = tuple(math.radians(angle) for angle in rotation)
  for obj in objects:
    obj.rotation_euler.rotate_axis("X", rotation_rad[0])
    obj.rotation_euler.rotate_axis("Y", rotation_rad[1])
    obj.rotation_euler.rotate_axis("Z", rotation_rad[2])
  bpy.context.view_layer.update()


STOCK_CAMERA = Vector((3.0, -4.0, 2.35))


def net_rotation(objects: list[bpy.types.Object]) -> Matrix:
  """The rotation that maps the file's vertex coordinates to Blender world axes.

  This is NOT `--rotation`: both importers are forced to the OBJ convention,
  which already rotates +90 deg about X, and `--rotation` of -90 cancels it, so
  the net transform is usually identity. Reading it back from `matrix_world`
  keeps the framing correct for any `--rotation`, instead of double-applying it.
  """
  return objects[0].matrix_world.to_quaternion().to_matrix()


def view_basis(forward: Vector, up: Vector) -> Matrix:
  """Right-handed basis whose columns are (right, up, backward) for a view.

  Columns are the view's axes in world coordinates, so `basis.transposed()`
  maps world vectors into that view's frame.
  """
  backward = -forward.normalized()
  right = up.cross(backward)
  if right.length < 1e-6:  # up parallel to the sight line: pick any valid roll
    right = backward.orthogonal()
  right.normalize()
  return Matrix((right, backward.cross(right), backward)).transposed()


def reorient_to_view(
    objects: list[bpy.types.Object],
    view_direction: Vector,
    view_up: Vector,
) -> None:
  """Spin the meshes so the requested view faces the fixed studio camera.

  The camera and lights are deliberately left alone. The lights are world-fixed,
  so orbiting the camera instead would drag the key light out of position and
  every snapshot would be lit differently. Rotating the object keeps the studio
  invariant, so every view is lit identically.
  """
  # Bring the object's requested view onto the stock camera's view, both
  # expressed as (right, up, backward) frames about the origin.
  target = view_basis(-STOCK_CAMERA, Vector((0.0, 0.0, 1.0)))
  current = view_basis(-view_direction, view_up)
  spin = (target @ current.transposed()).to_4x4()
  for obj in objects:
    # Meshes are already centered on the origin, so this rotates in place.
    obj.matrix_world = spin @ obj.matrix_world
  bpy.context.view_layer.update()


def look_at(obj: bpy.types.Object, target: Vector) -> None:
  direction = target - obj.location
  obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_shadow_ground(z: float) -> None:
  """Real diffuse floor for the mesh to sit on, lit so its shadow stays faint.

  A Cycles shadow catcher was the obvious choice (it keeps the background
  transparent) but it bakes the shadow into alpha, and that alpha pass speckles
  the mesh's antialiased wireframe edges. A plain near-white diffuse plane avoids
  the alpha path entirely.
  """
  material = bpy.data.materials.new("ground")
  material.use_nodes = True
  bsdf = material.node_tree.nodes.get("Principled BSDF")
  bsdf.inputs["Base Color"].default_value = srgb_to_linear(PALETTE["ground"])
  bsdf.inputs["Roughness"].default_value = 0.95
  # Any specular would streak a sheen under the object; the floor should only ever
  # show the soft shadow.
  bsdf.inputs["Specular IOR Level"].default_value = 0.0

  bpy.ops.mesh.primitive_plane_add(size=200.0, location=(0.0, 0.0, z))
  ground = bpy.context.object
  ground.name = "Ground"
  ground.data.materials.append(material)


def add_camera_and_lights(
    resolution: int,
    samples: int,
    device: str,
    denoiser: str,
    ortho_scale: float | None = None,
    ground: bool = False,
    headlight: float = 0.0,
    world_strength: float = 1.0,
) -> None:
  camera_data = bpy.data.cameras.new("Camera")
  camera = bpy.data.objects.new("Camera", camera_data)
  bpy.context.collection.objects.link(camera)
  # Fixed studio camera: reframing is done by rotating the meshes, which keeps
  # this camera's relationship to the lights constant.
  camera.location = STOCK_CAMERA.normalized() * 5.5
  look_at(camera, Vector((0.0, 0.0, 0.0)))
  camera_data.type = "ORTHO"
  camera_data.ortho_scale = 3.25 if ortho_scale is None else ortho_scale
  bpy.context.scene.camera = camera

  key_data = bpy.data.lights.new("Key", "AREA")
  key = bpy.data.objects.new("Key", key_data)
  bpy.context.collection.objects.link(key)
  key.location = Vector((-3.8, -4.5, 6.0))
  look_at(key, Vector((0.0, 0.0, -0.2)))
  key_data.color = (1.0, 1.0, 1.0)
  key_data.shape = "DISK"
  # A wide emitter blurs the penumbra, turning the cast shadow into a soft
  # gradient instead of a hard outline. Energy scales with area so the surface
  # brightness matches the original tighter light.
  key_data.size = GROUND_KEY_SIZE if ground else 3.2
  key_data.energy = 500 * (key_data.size / 3.2) ** 2
  key_data.use_shadow = True

  fill_data = bpy.data.lights.new("Fill", "AREA")
  fill = bpy.data.objects.new("Fill", fill_data)
  bpy.context.collection.objects.link(fill)
  fill.location = Vector((4.0, -1.5, 3.5))
  look_at(fill, Vector((0.0, 0.0, 0.0)))
  fill_data.energy = 60
  fill_data.color = (1.0, 1.0, 1.0)
  fill_data.size = 5.0
  fill_data.use_shadow = False

  if headlight > 0:
    # Sits on the camera axis with shadows off, so its light is not blocked by
    # the shell and reaches into recesses. That is what keeps a crevice or a
    # hole from going black: anything the camera can see faces this light too.
    # Shadowless is the whole point -- with shadows it would be occluded exactly
    # where the darkness is.
    head_data = bpy.data.lights.new("Head", "AREA")
    head = bpy.data.objects.new("Head", head_data)
    bpy.context.collection.objects.link(head)
    head.location = STOCK_CAMERA.normalized() * 7.0
    look_at(head, Vector((0.0, 0.0, 0.0)))
    head_data.color = (1.0, 1.0, 1.0)
    head_data.size = 8.0
    head_data.energy = headlight
    head_data.use_shadow = False

  scene = bpy.context.scene
  scene.render.resolution_x = resolution
  scene.render.resolution_y = resolution
  scene.render.image_settings.file_format = "PNG"
  scene.render.image_settings.color_mode = "RGBA"
  # An opaque floor has to be visible, so only keep the background transparent
  # when there is no ground.
  scene.render.film_transparent = not ground
  scene.render.engine = "CYCLES"
  scene.cycles.samples = samples
  # OpenImageDenoise has no GPU path here, so it serializes the batch on the CPU; OptiX stays on GPU
  scene.cycles.use_denoising = denoiser != "NONE"
  if denoiser != "NONE":
    scene.cycles.denoiser = denoiser
  scene.view_settings.view_transform = "Standard"
  scene.view_settings.exposure = 0
  scene.view_settings.gamma = 1
  scene.world = bpy.data.worlds.new("World")
  world_color = srgb_to_linear(PALETTE["world"])
  # Always drive the world through nodes: with self-shadowing off this uniform
  # ambient is what reaches into crevices, so its strength has to be tunable.
  scene.world.use_nodes = True
  background = scene.world.node_tree.nodes["Background"]
  background.inputs["Color"].default_value = world_color
  background.inputs["Strength"].default_value = (
      GROUND_WORLD_LIFT if ground else world_strength)
  enable_gpu(device)


def enable_gpu(device: str) -> None:
  """Switch Cycles to GPU compute; Cycles on CPU is ~30x slower for these scenes."""
  if device == "CPU":
    return
  preferences = bpy.context.preferences.addons["cycles"].preferences
  preferences.compute_device_type = device
  preferences.get_devices()
  for entry in preferences.devices:
    entry.use = entry.type == device
  bpy.context.scene.cycles.device = "GPU"


def render_mesh(
    uid: str,
    mesh_path: Path,
    output_path: Path,
    resolution: int,
    samples: int,
    device: str,
    denoiser: str,
    edge_thickness: float,
    rotation: tuple[float, float, float],
    camera_direction: tuple[float, float, float] | None = None,
    ortho_scale: float | None = None,
    camera_up_hint: tuple[float, float, float] | None = None,
    ground: bool = False,
    ambient_floor: float = 0.0,
    headlight: float = 0.0,
    world_strength: float = 1.0,
    self_shadow: bool = False,
    face_fill: float = 0.0,
    face_fill_strength: float = 1.4,
) -> None:
  """Render one mesh; API fill defaults to off for existing material wrappers."""
  clear_scene()
  # --ground needs a real cast shadow, so self-shadowing has to come back on.
  cast_shadow = self_shadow or ground
  surface_material = make_gradient_material(
      "surface", edge_thickness, ambient_floor, cast_shadow, face_fill, face_fill_strength)
  objects = import_obj(mesh_path)
  for obj in objects:
    obj.data.materials.clear()
    obj.data.materials.append(surface_material)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.shade_flat()
    obj.select_set(False)
  rotate_objects(objects, rotation)
  normalize_objects(objects)

  # Reframe by spinning the meshes, so the studio (camera, lights) stays
  # put. The requested view arrives in the mesh file's own axes, so map it
  # through the mesh's real net rotation first.
  if camera_direction is not None:
    transform = net_rotation(objects)
    view_direction = transform @ Vector(camera_direction)
    view_up = transform @ Vector(
        camera_up_hint if camera_up_hint is not None else (0.0, 1.0, 0.0))
    if view_direction.length > 0 and view_up.length > 0:
      reorient_to_view(objects, view_direction, view_up)

  # The ramp runs along world Z, so it can only be fitted once the mesh has been
  # both normalized and spun into its final view orientation.
  mins, maxs = combined_bounds(objects)
  fit_gradient_to_bounds(surface_material, mins, maxs)

  # Ground sits under the meshes as finally oriented, so it always reads as a
  # floor the object stands on, at every requested view.
  if ground:
    add_shadow_ground(mins.z - 0.02)

  add_camera_and_lights(resolution, samples, device, denoiser, ortho_scale, ground,
                        headlight, world_strength)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  bpy.context.scene.render.filepath = str(output_path)
  bpy.ops.render.render(write_still=True)


def row_vector(row, key, fallback):
  """Per-row camera override from the manifest, falling back to the global flag.

  compare_mesh_methods.py spins each column independently, so the requested view
  differs per mesh and cannot be a single command-line flag.
  """
  raw = (row.get(key) or "").strip()
  if not raw:
    return fallback
  return tuple(float(value) for value in raw.split())


def main() -> None:
  args = parse_args()
  global PALETTE
  PALETTE = PALETTES[args.palette]
  camera_direction = tuple(args.camera_direction) if args.camera_direction else None
  camera_up_hint = tuple(args.camera_up) if args.camera_up else None
  with Path(args.manifest).open(newline="") as f:
    for row in csv.DictReader(f):
      # One unreadable mesh must not cost the whole manifest: the comparison viewer
      # renders every column in a single Blender launch, so aborting here would
      # silently drop all the rows queued behind the failure.
      try:
        render_mesh(
            row["uid"],
            Path(row["mesh_path"]),
            Path(row["out_path"]),
            args.resolution,
            args.samples,
            args.device,
            args.denoiser,
            args.edge_thickness,
            tuple(args.rotation),
            row_vector(row, "camera_direction", camera_direction),
            args.ortho_scale,
            row_vector(row, "camera_up", camera_up_hint),
            args.ground,
            args.ambient_floor,
            args.headlight,
            args.world_strength,
            args.self_shadow,
            args.face_fill,
            args.face_fill_strength,
        )
      except Exception as error:
        print(f"[render_wireframe] FAILED {row['uid']}: {type(error).__name__}: {error}")


if __name__ == "__main__":
  main()
