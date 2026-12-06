import bpy
import math
import os


# =========================================================
# MASTER SETTINGS
# =========================================================

FPS = 30
DURATION_SECONDS = 600          # 10 minutes
TOTAL_FRAMES = FPS * DURATION_SECONDS


# =========================================================
# OUTPUT ORIENTATION
# =========================================================
#
# Switch between:
#
#   "LANDSCAPE" = 1920 x 1080
#   "PORTRAIT"  = 1080 x 1920
#
# The background plane is automatically resized to preserve
# the same amount of overscan around the camera frame.
#

OUTPUT_ORIENTATION = "LANDSCAPE"


def get_output_format(orientation):

    orientation = orientation.upper()

    if orientation == "LANDSCAPE":

        width = 1920
        height = 1080

    elif orientation == "PORTRAIT":

        width = 1080
        height = 1920

    else:

        raise ValueError(
            'OUTPUT_ORIENTATION must be "LANDSCAPE" or "PORTRAIT".'
        )

    # Keep the existing vertical plane size.
    #
    # Landscape:
    #   X = 8.0
    #   Y = 4.5
    #
    # Portrait automatically derives the equivalent X scale
    # from the selected render aspect ratio.
    #
    # This preserves the same relative overscan around the
    # orthographic camera frame.

    plane_scale_y = 4.5

    plane_scale_x = (
        plane_scale_y
        * (width / height)
    )

    return (
        width,
        height,
        plane_scale_x,
        plane_scale_y
    )


OUTPUT_ORIENTATION = OUTPUT_ORIENTATION.upper()

(
    WIDTH,
    HEIGHT,
    PLANE_SCALE_X,
    PLANE_SCALE_Y
) = get_output_format(
    OUTPUT_ORIENTATION
)


# =========================================================
# CLEAN UP OLD FRAME HANDLER
# =========================================================

# Removes the handler used by older versions of this script.
for handler in list(bpy.app.handlers.frame_change_pre):
    if getattr(handler, "__name__", "") == "update_abstract_loop":
        bpy.app.handlers.frame_change_pre.remove(handler)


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
scene.render.fps_base = 1.0

scene.frame_start = 1
scene.frame_end = TOTAL_FRAMES


# =========================================================
# EEVEE QUALITY / PERFORMANCE
# =========================================================
#
# This scene is extremely simple:
#
#   - one flat plane
#   - one procedural emission shader
#   - no scene lights
#   - no reflections
#   - no transparent geometry
#   - no moving geometry
#
# 16 samples gives us a cleaner result while remaining
# considerably lighter than the normal 64-sample default.
#

eevee = scene.eevee

eevee.taa_render_samples = 16

# This material does not need ray-traced illumination.
eevee.use_raytracing = False

# No screen-space effects need extra image-border rendering.
eevee.use_overscan = False


# =========================================================
# GENERAL RENDER PERFORMANCE
# =========================================================

# Nothing in this scene needs motion blur.
scene.render.use_motion_blur = False

# There are no image textures.
scene.render.anisotropic_filter = 'FILTER_0'

# Reuse render data across animation frames.
scene.render.use_persistent_data = True

# Lock Blender's interface during rendering so more
# resources can remain available to the render.
scene.render.use_lock_interface = True

# The scene does not use the Video Sequencer.
scene.render.use_sequencer = False

# The scene does not use compositor nodes.
scene.render.use_compositing = False


# =========================================================
# GRADIENT SMOOTHING
# =========================================================
#
# Dithering is important for this particular image because
# it contains large areas of very dark, slowly changing
# purple. Those are especially susceptible to visible
# tonal banding.
#

scene.render.dither_intensity = 1.0


# =========================================================
# VIDEO OUTPUT
# =========================================================

scene.render.image_settings.media_type = 'VIDEO'
scene.render.image_settings.color_mode = 'RGB'

scene.render.ffmpeg.format = 'MPEG4'
scene.render.ffmpeg.codec = 'H264'

# Cleaner than HIGH for subtle dark gradients.
scene.render.ffmpeg.constant_rate_factor = 'PERC_LOSSLESS'

# GOOD keeps encoding efficient without making the encode
# portion unnecessarily slow.
scene.render.ffmpeg.ffmpeg_preset = 'GOOD'

render_dir = bpy.path.abspath("//renders")
os.makedirs(render_dir, exist_ok=True)

scene.render.filepath = "//renders/abstract_loop_landscape_light_purple.mp4"


# =========================================================
# WORLD
# =========================================================

if scene.world is None:
    scene.world = bpy.data.worlds.new("World")

scene.world.use_nodes = True

world_nodes = scene.world.node_tree.nodes
world_bg = world_nodes.get("Background")

if world_bg:
    world_bg.inputs["Color"].default_value = (
        0.0,
        0.0,
        0.0,
        1.0
    )

    world_bg.inputs["Strength"].default_value = 1.0


# =========================================================
# CAMERA
# =========================================================

bpy.ops.object.camera_add(
    location=(0.0, 0.0, 4.0)
)

camera = bpy.context.object
camera.name = "Camera"

camera.data.type = 'ORTHO'
camera.data.ortho_scale = 8.0

scene.camera = camera


# =========================================================
# BACKGROUND PLANE
# =========================================================

bpy.ops.mesh.primitive_plane_add(
    location=(0.0, 0.0, 0.0)
)

plane = bpy.context.object
plane.name = "AbstractBackgroundPlane"

plane.scale = (
    PLANE_SCALE_X,
    PLANE_SCALE_Y,
    1.0
)


# =========================================================
# REMOVE OLD MATERIAL
# =========================================================

old_mat = bpy.data.materials.get(
    "AbstractFieldMaterial"
)

if old_mat is not None:
    bpy.data.materials.remove(
        old_mat,
        do_unlink=True
    )


# =========================================================
# MATERIAL
# =========================================================

mat = bpy.data.materials.new(
    name="AbstractFieldMaterial"
)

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
# DRIVER HELPERS
# =========================================================

def angular_speed(period_seconds):
    """
    Radians per frame.

    Frame 1 represents time zero.
    """

    return (
        2.0 * math.pi
    ) / (
        FPS * period_seconds
    )


def add_socket_driver(socket, expression, index=None):
    """
    Add a native Blender driver to a node socket.

    f = current scene frame
    """

    if index is None:
        fcurve = socket.driver_add(
            "default_value"
        )

    else:
        fcurve = socket.driver_add(
            "default_value",
            index
        )

    driver = fcurve.driver
    driver.type = 'SCRIPTED'

    var = driver.variables.new()
    var.name = "f"
    var.type = 'SINGLE_PROP'

    target = var.targets[0]
    target.id_type = 'SCENE'
    target.id = scene
    target.data_path = "frame_current"

    driver.expression = expression

    return fcurve


# =========================================================
# MOTION SPEED
# =========================================================
#
# This is the second slower version we settled on.
#
# Every period remains an exact divisor of 600 seconds.
#
# Complete cycles:
#
#   23
#   18
#   13
#   10
#    8
#
# Therefore all motion returns exactly to its starting
# state after 600 seconds.
#

PERIOD_1 = 600.0 / 23.0
PERIOD_2 = 600.0 / 18.0
PERIOD_3 = 600.0 / 13.0
PERIOD_4 = 600.0 / 10.0
PERIOD_5 = 600.0 / 8.0

K24 = angular_speed(PERIOD_1)
K30 = angular_speed(PERIOD_2)
K40 = angular_speed(PERIOD_3)
K50 = angular_speed(PERIOD_4)
K60 = angular_speed(PERIOD_5)


# =========================================================
# TEXTURE COORDINATES
# =========================================================

texcoord = nodes.new(
    "ShaderNodeTexCoord"
)

texcoord.location = (
    -1700,
    0
)


# =========================================================
# BASE FIELD
# =========================================================

base_map = nodes.new(
    "ShaderNodeMapping"
)

base_map.location = (
    -1450,
    220
)


base_noise = nodes.new(
    "ShaderNodeTexNoise"
)

base_noise.location = (
    -1180,
    220
)

base_noise.noise_dimensions = '4D'

base_noise.inputs[
    "Scale"
].default_value = 2.0

base_noise.inputs[
    "Detail"
].default_value = 2.0

base_noise.inputs[
    "Roughness"
].default_value = 0.32

base_noise.inputs[
    "Distortion"
].default_value = 0.16


base_ramp = nodes.new(
    "ShaderNodeValToRGB"
)

base_ramp.location = (
    -880,
    220
)


# =========================================================
# LARGE GLOW FIELD
# =========================================================

glow_map = nodes.new(
    "ShaderNodeMapping"
)

glow_map.location = (
    -1450,
    -180
)

glow_map.inputs[
    "Scale"
].default_value = (
    0.72,
    0.72,
    0.72
)


glow_noise = nodes.new(
    "ShaderNodeTexNoise"
)

glow_noise.location = (
    -1180,
    -180
)

glow_noise.noise_dimensions = '4D'

glow_noise.inputs[
    "Scale"
].default_value = 1.05

glow_noise.inputs[
    "Detail"
].default_value = 1.0

glow_noise.inputs[
    "Roughness"
].default_value = 0.20

glow_noise.inputs[
    "Distortion"
].default_value = 0.03


glow_ramp = nodes.new(
    "ShaderNodeValToRGB"
)

glow_ramp.location = (
    -880,
    -180
)


# =========================================================
# SECONDARY SOFT FIELD
# =========================================================

soft_map = nodes.new(
    "ShaderNodeMapping"
)

soft_map.location = (
    -1450,
    -560
)

soft_map.inputs[
    "Scale"
].default_value = (
    0.48,
    0.48,
    0.48
)


soft_noise = nodes.new(
    "ShaderNodeTexNoise"
)

soft_noise.location = (
    -1180,
    -560
)

soft_noise.noise_dimensions = '4D'

soft_noise.inputs[
    "Scale"
].default_value = 0.80

soft_noise.inputs[
    "Detail"
].default_value = 1.0

soft_noise.inputs[
    "Roughness"
].default_value = 0.15

soft_noise.inputs[
    "Distortion"
].default_value = 0.0


soft_ramp = nodes.new(
    "ShaderNodeValToRGB"
)

soft_ramp.location = (
    -880,
    -560
)


# =========================================================
# COMPOSITING
# =========================================================

mix_base_glow = nodes.new(
    "ShaderNodeMixRGB"
)

mix_base_glow.location = (
    -500,
    100
)

mix_base_glow.blend_type = 'ADD'

mix_base_glow.inputs[
    "Fac"
].default_value = 0.34


mix_soft = nodes.new(
    "ShaderNodeMixRGB"
)

mix_soft.location = (
    -260,
    100
)

mix_soft.blend_type = 'ADD'

mix_soft.inputs[
    "Fac"
].default_value = 0.22


# =========================================================
# EMISSION + OUTPUT
# =========================================================

emission = nodes.new(
    "ShaderNodeEmission"
)

emission.location = (
    20,
    100
)

emission.inputs[
    "Strength"
].default_value = 1.0


output = nodes.new(
    "ShaderNodeOutputMaterial"
)

output.location = (
    280,
    100
)


# =========================================================
# BASE COLOR RAMP
# =========================================================

base_cr = base_ramp.color_ramp

# Slightly softer interpolation between color stops.
base_cr.interpolation = 'EASE'

base_cr.elements[0].position = 0.0
base_cr.elements[0].color = hex_color(
    "#523567"
)

base_cr.elements[1].position = 1.0
base_cr.elements[1].color = hex_color(
    "#C7B1D7"#"#524514"
)

b1 = base_cr.elements.new(0.20)
b1.color = hex_color(
    "#664381"
)

b2 = base_cr.elements.new(0.40)
b2.color = hex_color(
    "#7B509B"
)

b3 = base_cr.elements.new(0.60)
b3.color = hex_color(
    "#8E63AF"
)

b4 = base_cr.elements.new(0.78)
b4.color = hex_color(
    "#A17DBC"
)

b5 = base_cr.elements.new(0.90)
b5.color = hex_color(
    "#B497CA"#"#153287"
)


# =========================================================
# GLOW COLOR RAMP
# =========================================================

glow_cr = glow_ramp.color_ramp

glow_cr.interpolation = 'EASE'

glow_cr.elements[0].position = 0.0
glow_cr.elements[0].color = hex_color(
    "#000000"
)

glow_cr.elements[1].position = 1.0
glow_cr.elements[1].color = hex_color(
    "#ECE5F2"#"#5579E4"
)

g1 = glow_cr.elements.new(0.72)
g1.color = hex_color(
    "#000000"
)

g2 = glow_cr.elements.new(0.84)
g2.color = hex_color(
    "#8E63AF"
)

g3 = glow_cr.elements.new(0.93)
g3.color = hex_color(
    "#B497CA"
)

g4 = glow_cr.elements.new(0.985)
g4.color = hex_color(
    "#D9CBE4"#"#335EDF"
)


# =========================================================
# SECONDARY SOFT COLOR RAMP
# =========================================================

soft_cr = soft_ramp.color_ramp

soft_cr.interpolation = 'EASE'

soft_cr.elements[0].position = 0.0
soft_cr.elements[0].color = hex_color(
    "#000000"
)

soft_cr.elements[1].position = 1.0
soft_cr.elements[1].color = hex_color(
    "#C7B1D7"
)

s1 = soft_cr.elements.new(0.67)
s1.color = hex_color(
    "#000000"
)

s2 = soft_cr.elements.new(0.82)
s2.color = hex_color(
    "#7B509B"
)

s3 = soft_cr.elements.new(0.94)
s3.color = hex_color(
    "#A17DBC"
)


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


# Base + glow
links.new(
    base_ramp.outputs["Color"],
    mix_base_glow.inputs[1]
)

links.new(
    glow_ramp.outputs["Color"],
    mix_base_glow.inputs[2]
)


# Add soft field
links.new(
    mix_base_glow.outputs["Color"],
    mix_soft.inputs[1]
)

links.new(
    soft_ramp.outputs["Color"],
    mix_soft.inputs[2]
)


# Final output
links.new(
    mix_soft.outputs["Color"],
    emission.inputs["Color"]
)

links.new(
    emission.outputs["Emission"],
    output.inputs["Surface"]
)


# =========================================================
# BASE FIELD DRIVERS
# =========================================================

add_socket_driver(
    base_noise.inputs["W"],
    (
        f"1.3"
        f" + 0.72*sin((f-1)*{K30:.17g})"
        f" + 0.18*sin((f-1)*{K60:.17g})"
    )
)


# Base X position
add_socket_driver(
    base_map.inputs["Location"],
    (
        f"0.34*cos((f-1)*{K40:.17g})"
        f" + 0.08*sin((f-1)*{K24:.17g})"
    ),
    0
)


# Base Y position
add_socket_driver(
    base_map.inputs["Location"],
    (
        f"0.24*sin((f-1)*{K30:.17g})"
        f" + 0.06*cos((f-1)*{K60:.17g})"
    ),
    1
)


# Base Z position
add_socket_driver(
    base_map.inputs["Location"],
    (
        f"0.08*sin((f-1)*{K50:.17g})"
    ),
    2
)


# Base X scale
add_socket_driver(
    base_map.inputs["Scale"],
    (
        f"1.0"
        f" + 0.045*sin((f-1)*{K24:.17g})"
    ),
    0
)


# Base Y scale
add_socket_driver(
    base_map.inputs["Scale"],
    (
        f"1.0"
        f" + 0.045*sin((f-1)*{K24:.17g})"
    ),
    1
)

base_map.inputs[
    "Scale"
].default_value[2] = 1.0


# =========================================================
# GLOW FIELD DRIVERS
# =========================================================

add_socket_driver(
    glow_noise.inputs["W"],
    (
        f"2.1"
        f" + 0.68*cos((f-1)*{K40:.17g})"
        f" + 0.15*sin((f-1)*{K30:.17g})"
    )
)


# Glow X position
add_socket_driver(
    glow_map.inputs["Location"],
    (
        f"0.28*cos((f-1)*{K50:.17g} + 0.8)"
        f" + 0.06*sin((f-1)*{K24:.17g})"
    ),
    0
)


# Glow Y position
add_socket_driver(
    glow_map.inputs["Location"],
    (
        f"0.22*sin((f-1)*{K40:.17g} + 0.5)"
    ),
    1
)


# Glow Z position
add_socket_driver(
    glow_map.inputs["Location"],
    (
        f"0.06*cos((f-1)*{K30:.17g})"
    ),
    2
)


# Glow X scale
add_socket_driver(
    glow_map.inputs["Scale"],
    (
        f"0.72"
        f" + 0.055*cos((f-1)*{K30:.17g})"
    ),
    0
)


# Glow Y scale
add_socket_driver(
    glow_map.inputs["Scale"],
    (
        f"0.72"
        f" + 0.055*cos((f-1)*{K30:.17g})"
    ),
    1
)

glow_map.inputs[
    "Scale"
].default_value[2] = 0.72


# =========================================================
# SOFT FIELD DRIVERS
# =========================================================

add_socket_driver(
    soft_noise.inputs["W"],
    (
        f"0.7"
        f" + 0.55*sin((f-1)*{K50:.17g} + 1.1)"
        f" + 0.12*cos((f-1)*{K24:.17g})"
    )
)


# Soft X position
add_socket_driver(
    soft_map.inputs["Location"],
    (
        f"0.32*sin((f-1)*{K60:.17g} + 0.3)"
    ),
    0
)


# Soft Y position
add_socket_driver(
    soft_map.inputs["Location"],
    (
        f"0.26*cos((f-1)*{K50:.17g} + 1.0)"
    ),
    1
)


# Soft Z position
add_socket_driver(
    soft_map.inputs["Location"],
    (
        f"0.05*sin((f-1)*{K40:.17g})"
    ),
    2
)


# Soft X scale
add_socket_driver(
    soft_map.inputs["Scale"],
    (
        f"0.48"
        f" + 0.035*sin((f-1)*{K40:.17g} + 1.5)"
    ),
    0
)


# Soft Y scale
add_socket_driver(
    soft_map.inputs["Scale"],
    (
        f"0.48"
        f" + 0.035*sin((f-1)*{K40:.17g} + 1.5)"
    ),
    1
)

soft_map.inputs[
    "Scale"
].default_value[2] = 0.48


# =========================================================
# INITIALIZE FRAME 1
# =========================================================

scene.frame_set(
    scene.frame_start
)


# =========================================================
# FINISHED
# =========================================================

print("")
print("===============================================")
print("LIGHT PURPLE ABSTRACT FIELD READY")
print("===============================================")
print("")
print(f"Orientation: {OUTPUT_ORIENTATION}")
print(f"Resolution: {WIDTH} x {HEIGHT}")
print("FPS: 30")
print("Duration: 10 minutes")
print("Frames:", TOTAL_FRAMES)
print("")
print("OUTPUT:")
print("  MPEG-4 / H.264")
print("  Perceptually Lossless")
print("  //renders/abstract_loop_landscape_light_purple.mp4")
print("")
print("QUALITY:")
print("  EEVEE render samples: 16")
print("  Dithering: 1.0")
print("  Color ramps: EASE")
print("  Ray tracing: OFF")
print("  Motion blur: OFF")
print("")
print("PERFORMANCE:")
print("  Persistent render data: ON")
print("  Interface lock during render: ON")
print("  Sequencer processing: OFF")
print("  Compositor processing: OFF")
print("  Anisotropic filtering: OFF")
print("")
print("ANIMATION:")
print("  Native Blender drivers")
print("  No Python frame-change handler")
print("")
print("Loop periods:")
print(f"  {PERIOD_1:.3f} seconds")
print(f"  {PERIOD_2:.3f} seconds")
print(f"  {PERIOD_3:.3f} seconds")
print(f"  {PERIOD_4:.3f} seconds")
print(f"  {PERIOD_5:.3f} seconds")
print("")
print("All motion realigns at exactly 600 seconds.")
print("Frame 18001 would duplicate frame 1.")
print("Frame 18000 is the final rendered frame.")
print("")
print("F12      = render current frame")
print("Space    = preview animation")
print("Ctrl+F12 = render full MP4")
print("")
