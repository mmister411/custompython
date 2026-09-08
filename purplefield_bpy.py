import bpy
import math


# =========================================================
# MASTER SETTINGS
# =========================================================

FPS = 30
DURATION_SECONDS = 600          # 10 minutes
TOTAL_FRAMES = FPS * DURATION_SECONDS

WIDTH = 1920
HEIGHT = 1080


# =========================================================
# CLEAN SCENE
# =========================================================

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

scene = bpy.context.scene


# =========================================================
# RENDER SETTINGS
# =========================================================

scene.render.engine = 'BLENDER_EEVEE'

scene.render.resolution_x = WIDTH
scene.render.resolution_y = HEIGHT
scene.render.resolution_percentage = 100

scene.render.fps = FPS

scene.frame_start = 1
scene.frame_end = TOTAL_FRAMES

# Render PNG frames rather than directly to video.
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'

# Creates a /renders folder beside the .blend file.
scene.render.filepath = "//renders/frame_"


# =========================================================
# WORLD
# =========================================================

if scene.world is None:
    scene.world = bpy.data.worlds.new("World")

scene.world.use_nodes = True

world_nodes = scene.world.node_tree.nodes
world_bg = world_nodes.get("Background")

if world_bg:
    world_bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    world_bg.inputs["Strength"].default_value = 1.0


# =========================================================
# CAMERA
# =========================================================

bpy.ops.object.camera_add(location=(0.0, 0.0, 4.0))

camera = bpy.context.object
camera.name = "Camera"

camera.data.type = 'ORTHO'
camera.data.ortho_scale = 8.0

scene.camera = camera


# =========================================================
# BACKGROUND PLANE
# =========================================================

bpy.ops.mesh.primitive_plane_add(location=(0.0, 0.0, 0.0))

plane = bpy.context.object
plane.name = "AbstractBackgroundPlane"

# Slightly larger than the camera view so edges never appear.
plane.scale = (8.0, 4.5, 1.0)


# =========================================================
# MATERIAL
# =========================================================

mat = bpy.data.materials.new(name="AbstractFieldMaterial")
mat.use_nodes = True

plane.data.materials.clear()
plane.data.materials.append(mat)

nodes = mat.node_tree.nodes
links = mat.node_tree.links

nodes.clear()


# =========================================================
# HELPER: HEX / SRGB -> BLENDER LINEAR
# =========================================================

def hex_color(hex_value):
    hex_value = hex_value.lstrip("#")

    r = int(hex_value[0:2], 16) / 255.0
    g = int(hex_value[2:4], 16) / 255.0
    b = int(hex_value[4:6], 16) / 255.0

    def srgb_to_linear(c):
        if c <= 0.04045:
            return c / 12.92

        return ((c + 0.055) / 1.055) ** 2.4

    return (
        srgb_to_linear(r),
        srgb_to_linear(g),
        srgb_to_linear(b),
        1.0
    )


# =========================================================
# CREATE SHADER NODES
# =========================================================

texcoord = nodes.new("ShaderNodeTexCoord")
texcoord.location = (-1700, 0)


# =========================================================
# BASE FIELD
# =========================================================

base_map = nodes.new("ShaderNodeMapping")
base_map.location = (-1450, 220)

base_noise = nodes.new("ShaderNodeTexNoise")
base_noise.location = (-1180, 220)

base_noise.noise_dimensions = '4D'

# More granular than the first version.
base_noise.inputs["Scale"].default_value = 2.0

base_noise.inputs["Detail"].default_value = 2.0
base_noise.inputs["Roughness"].default_value = 0.32
base_noise.inputs["Distortion"].default_value = 0.16

base_ramp = nodes.new("ShaderNodeValToRGB")
base_ramp.location = (-880, 220)


# =========================================================
# LARGE GLOW FIELD
# =========================================================

glow_map = nodes.new("ShaderNodeMapping")
glow_map.location = (-1450, -180)

glow_map.inputs["Scale"].default_value = (0.72, 0.72, 0.72)

glow_noise = nodes.new("ShaderNodeTexNoise")
glow_noise.location = (-1180, -180)

glow_noise.noise_dimensions = '4D'

# More granular than the first version.
glow_noise.inputs["Scale"].default_value = 1.05

glow_noise.inputs["Detail"].default_value = 1.0
glow_noise.inputs["Roughness"].default_value = 0.20
glow_noise.inputs["Distortion"].default_value = 0.03

glow_ramp = nodes.new("ShaderNodeValToRGB")
glow_ramp.location = (-880, -180)


# =========================================================
# SECONDARY SOFT FIELD
# =========================================================

soft_map = nodes.new("ShaderNodeMapping")
soft_map.location = (-1450, -560)

soft_map.inputs["Scale"].default_value = (0.48, 0.48, 0.48)

soft_noise = nodes.new("ShaderNodeTexNoise")
soft_noise.location = (-1180, -560)

soft_noise.noise_dimensions = '4D'

# More granular than the first version.
soft_noise.inputs["Scale"].default_value = 0.80

soft_noise.inputs["Detail"].default_value = 1.0
soft_noise.inputs["Roughness"].default_value = 0.15
soft_noise.inputs["Distortion"].default_value = 0.0

soft_ramp = nodes.new("ShaderNodeValToRGB")
soft_ramp.location = (-880, -560)


# =========================================================
# COMPOSITING
# =========================================================

mix_base_glow = nodes.new("ShaderNodeMixRGB")
mix_base_glow.location = (-500, 100)
mix_base_glow.blend_type = 'ADD'

# Reduced from 0.48 to control the bright peaks.
mix_base_glow.inputs["Fac"].default_value = 0.34


mix_soft = nodes.new("ShaderNodeMixRGB")
mix_soft.location = (-260, 100)
mix_soft.blend_type = 'ADD'

# Reduced from 0.28.
mix_soft.inputs["Fac"].default_value = 0.22


# =========================================================
# EMISSION + OUTPUT
# =========================================================

emission = nodes.new("ShaderNodeEmission")
emission.location = (20, 100)

# Keep overall material strength neutral.
emission.inputs["Strength"].default_value = 1.0

output = nodes.new("ShaderNodeOutputMaterial")
output.location = (280, 100)


# =========================================================
# BASE COLOR RAMP
# =========================================================

base_cr = base_ramp.color_ramp

# Deep warm purple / near-black.
base_cr.elements[0].position = 0.0
base_cr.elements[0].color = hex_color("#0C080F")

# Brightest normal base tone.
base_cr.elements[1].position = 1.0
base_cr.elements[1].color = hex_color("#664381")

b1 = base_cr.elements.new(0.20)
b1.color = hex_color("#120C17")

b2 = base_cr.elements.new(0.40)
b2.color = hex_color("#1F1427")

b3 = base_cr.elements.new(0.60)
b3.color = hex_color("#2B1C36")

b4 = base_cr.elements.new(0.78)
b4.color = hex_color("#3D284D")

b5 = base_cr.elements.new(0.90)
b5.color = hex_color("#523567")


# =========================================================
# GLOW COLOR RAMP
# =========================================================

glow_cr = glow_ramp.color_ramp

glow_cr.elements[0].position = 0.0
glow_cr.elements[0].color = hex_color("#000000")

# Reduced from the brighter #B497CA.
glow_cr.elements[1].position = 1.0
glow_cr.elements[1].color = hex_color("#A17DBC")

g1 = glow_cr.elements.new(0.72)
g1.color = hex_color("#000000")

g2 = glow_cr.elements.new(0.84)
g2.color = hex_color("#3D284D")

# Reduced from #7B509B.
g3 = glow_cr.elements.new(0.93)
g3.color = hex_color("#664381")

# Reduced from #A17DBC.
g4 = glow_cr.elements.new(0.985)
g4.color = hex_color("#8E63AF")


# =========================================================
# SECONDARY SOFT COLOR RAMP
# =========================================================

soft_cr = soft_ramp.color_ramp

soft_cr.elements[0].position = 0.0
soft_cr.elements[0].color = hex_color("#000000")

soft_cr.elements[1].position = 1.0
soft_cr.elements[1].color = hex_color("#6E4A83")

s1 = soft_cr.elements.new(0.67)
s1.color = hex_color("#000000")

s2 = soft_cr.elements.new(0.82)
s2.color = hex_color("#211529")

s3 = soft_cr.elements.new(0.94)
s3.color = hex_color("#4B315B")


# =========================================================
# NODE LINKS
# =========================================================

# Base field
links.new(
    texcoord.outputs["Generated"],
    base_map.inputs["Vector"]
)

links.new(
    base_map.outputs["Vector"],
    base_noise.inputs["Vector"]
)

links.new(
    base_noise.outputs["Fac"],
    base_ramp.inputs["Fac"]
)


# Glow field
links.new(
    texcoord.outputs["Generated"],
    glow_map.inputs["Vector"]
)

links.new(
    glow_map.outputs["Vector"],
    glow_noise.inputs["Vector"]
)

links.new(
    glow_noise.outputs["Fac"],
    glow_ramp.inputs["Fac"]
)


# Secondary soft field
links.new(
    texcoord.outputs["Generated"],
    soft_map.inputs["Vector"]
)

links.new(
    soft_map.outputs["Vector"],
    soft_noise.inputs["Vector"]
)

links.new(
    soft_noise.outputs["Fac"],
    soft_ramp.inputs["Fac"]
)


# Combine base + glow
links.new(
    base_ramp.outputs["Color"],
    mix_base_glow.inputs[1]
)

links.new(
    glow_ramp.outputs["Color"],
    mix_base_glow.inputs[2]
)


# Add secondary soft field
links.new(
    mix_base_glow.outputs["Color"],
    mix_soft.inputs[1]
)

links.new(
    soft_ramp.outputs["Color"],
    mix_soft.inputs[2]
)


# Final material
links.new(
    mix_soft.outputs["Color"],
    emission.inputs["Color"]
)

links.new(
    emission.outputs["Emission"],
    output.inputs["Surface"]
)


# =========================================================
# REMOVE PREVIOUS FRAME HANDLER
# =========================================================

# Useful when re-running this script without restarting Blender.

for handler in list(bpy.app.handlers.frame_change_pre):

    if getattr(handler, "__name__", "") == "update_abstract_loop":
        bpy.app.handlers.frame_change_pre.remove(handler)


# =========================================================
# MOTION HELPER
# =========================================================

def cycle_angle(seconds, period):
    """
    Calculate an angle for a repeating cycle.

    Every period below divides exactly into 600 seconds,
    so all motion returns to its original state at the
    10-minute boundary.
    """

    return 2.0 * math.pi * seconds / period


# =========================================================
# SEAMLESS ANIMATION
# =========================================================

def update_abstract_loop(scene):

    frame = scene.frame_current

    # Frame 1 is time zero.
    seconds = (frame - scene.frame_start) / FPS


    # -----------------------------------------------------
    # CYCLIC MOTION PERIODS
    # -----------------------------------------------------

    a24 = cycle_angle(seconds, 24.0)
    a30 = cycle_angle(seconds, 30.0)
    a40 = cycle_angle(seconds, 40.0)
    a50 = cycle_angle(seconds, 50.0)
    a60 = cycle_angle(seconds, 60.0)


    # =====================================================
    # BASE FIELD — 30 / 60 SECOND EVOLUTION
    # =====================================================

    base_noise.inputs["W"].default_value = (
        1.3
        + 0.72 * math.sin(a30)
        + 0.18 * math.sin(a60)
    )


    # =====================================================
    # BASE FIELD — SPATIAL DRIFT
    # =====================================================

    base_loc = base_map.inputs["Location"].default_value

    base_loc[0] = (
        0.34 * math.cos(a40)
        + 0.08 * math.sin(a24)
    )

    base_loc[1] = (
        0.24 * math.sin(a30)
        + 0.06 * math.cos(a60)
    )

    base_loc[2] = (
        0.08 * math.sin(a50)
    )


    # =====================================================
    # BASE FIELD — SCALE BREATHING
    # =====================================================

    base_scale = base_map.inputs["Scale"].default_value

    base_breathe = (
        1.0
        + 0.045 * math.sin(a24)
    )

    base_scale[0] = base_breathe
    base_scale[1] = base_breathe
    base_scale[2] = 1.0


    # =====================================================
    # GLOW FIELD — EVOLUTION
    # =====================================================

    glow_noise.inputs["W"].default_value = (
        2.1
        + 0.68 * math.cos(a40)
        + 0.15 * math.sin(a30)
    )


    # =====================================================
    # GLOW FIELD — SPATIAL DRIFT
    # =====================================================

    glow_loc = glow_map.inputs["Location"].default_value

    glow_loc[0] = (
        0.28 * math.cos(a50 + 0.8)
        + 0.06 * math.sin(a24)
    )

    glow_loc[1] = (
        0.22 * math.sin(a40 + 0.5)
    )

    glow_loc[2] = (
        0.06 * math.cos(a30)
    )


    # =====================================================
    # GLOW FIELD — SCALE BREATHING
    # =====================================================

    glow_scale = glow_map.inputs["Scale"].default_value

    glow_breathe = (
        0.72
        + 0.055 * math.cos(a30)
    )

    glow_scale[0] = glow_breathe
    glow_scale[1] = glow_breathe
    glow_scale[2] = 0.72


    # =====================================================
    # SECONDARY SOFT FIELD — EVOLUTION
    # =====================================================

    soft_noise.inputs["W"].default_value = (
        0.7
        + 0.55 * math.sin(a50 + 1.1)
        + 0.12 * math.cos(a24)
    )


    # =====================================================
    # SECONDARY SOFT FIELD — SPATIAL DRIFT
    # =====================================================

    soft_loc = soft_map.inputs["Location"].default_value

    soft_loc[0] = (
        0.32 * math.sin(a60 + 0.3)
    )

    soft_loc[1] = (
        0.26 * math.cos(a50 + 1.0)
    )

    soft_loc[2] = (
        0.05 * math.sin(a40)
    )


    # =====================================================
    # SECONDARY SOFT FIELD — SCALE BREATHING
    # =====================================================

    soft_scale = soft_map.inputs["Scale"].default_value

    soft_breathe = (
        0.48
        + 0.035 * math.sin(a40 + 1.5)
    )

    soft_scale[0] = soft_breathe
    soft_scale[1] = soft_breathe
    soft_scale[2] = 0.48


# =========================================================
# REGISTER ANIMATION
# =========================================================

bpy.app.handlers.frame_change_pre.append(update_abstract_loop)


# =========================================================
# INITIALIZE FRAME 1
# =========================================================

scene.frame_set(scene.frame_start)

update_abstract_loop(scene)


# =========================================================
# FINISHED
# =========================================================

print("")
print("===============================================")
print("PURPLE ABSTRACT FIELD READY")
print("===============================================")
print("")
print("Resolution: 1920 x 1080")
print("FPS: 30")
print("Duration: 10 minutes")
print("Total frames:", TOTAL_FRAMES)
print("")
print("Noise scales:")
print("  Base: 2.00")
print("  Glow: 1.05")
print("  Soft: 0.80")
print("")
print("Motion cycles:")
print("  24 seconds")
print("  30 seconds")
print("  40 seconds")
print("  50 seconds")
print("  60 seconds")
print("")
print("All cycles realign at exactly 10 minutes.")
print("")
print("F12      = render current frame")
print("Space    = preview motion")
print("Ctrl+F12 = render full PNG sequence")
print("")
