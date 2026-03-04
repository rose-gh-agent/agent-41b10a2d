import numpy as np
from PIL import Image

# Load the image
img = Image.open("/home/user/attachments/rs.jpeg")
img_array = np.array(img, dtype=np.float64)

# The image has a teal/cyan metallic color on black background.
# Strategy: For non-black pixels, shift the color towards red.
#
# The teal color has high values in G and B channels relative to R.
# We want to make R dominant instead, creating a red metallic look.
#
# Approach: Use the luminance/brightness of each pixel but remap
# the color so that R becomes the dominant channel.

r = img_array[:, :, 0]
g = img_array[:, :, 1]
b = img_array[:, :, 2]

# Calculate the brightness/intensity from the original image
# The teal color means G and B are the main contributors
brightness = np.maximum(r, np.maximum(g, b))

# Also compute a "saturation" measure - how colorful vs gray
min_channel = np.minimum(r, np.minimum(g, b))
chroma = brightness - min_channel

# For the red version:
# - R channel should be the brightness (the dominant channel)
# - G and B should be reduced to give a red tint
#
# We want to preserve the metallic/shiny look, so keep some
# secondary channel contribution for highlights

# Where pixels are bright and saturated (the teal parts), make them red
# Where pixels are dark (background), keep them dark
# Where pixels are bright but unsaturated (white highlights), keep them whitish

# New R = brightness (full intensity)
# New G = min_channel (the gray/unsaturated part - preserves highlights)
# New B = min_channel (same)

# This creates: saturated areas -> red, gray areas -> stay gray,
# bright highlights -> pinkish-white (natural for metallic red)

# But let's add a bit more warmth - allow some G for orange tints in midtones
# to make it look more natural/metallic

new_r = brightness
# For G and B: use the minimum channel value (gray component)
# but reduce it slightly to make the red more vivid
new_g = min_channel * 0.6
new_b = min_channel * 0.5

# Boost contrast slightly on the red channel for more pop
# Apply a gentle S-curve to the red channel
new_r = np.clip(new_r * 1.1, 0, 255)

# Ensure dark areas stay dark (don't introduce color in pure black)
dark_mask = brightness < 15
new_r[dark_mask] = r[dark_mask]
new_g[dark_mask] = g[dark_mask]
new_b[dark_mask] = b[dark_mask]

# Combine channels
result = np.stack([new_r, new_g, new_b], axis=2)
result = np.clip(result, 0, 255).astype(np.uint8)

# Save the result
result_img = Image.fromarray(result)
result_img.save("/home/user/agent-41b10a2d/rs_red.jpeg", quality=95)
result_img.save("/home/user/output/rs_red.jpeg", quality=95)

print("Done! Saved rs_red.jpeg")
