# Step 3b GS Render Gate #17: Alpha blending (`PRIM.ABE`, `ALPHA_1`, `FIX`), `COLCLAMP` (`0` wrap vs `1` clamp), and `PABE`.
surface 0 1 PSMCT32 64 64

reg PRMODECONT 1
reg FRAME_1 0x0000_0000_0001_0000
reg ZBUF_1 0x0000_0001_0000_0030
reg XYOFFSET_1 0
reg SCISSOR_1 0x003F_0000_003F_0000
reg TEST_1 0x0003_0000
reg PABE 0
reg FBA_1 0
reg SCANMSK 0
reg DTHE 0

# 1. Backdrop fill [0..64, 0..64): Cd = (200, 40, 100), Ad = 0x40 -> 0x4064_28C8
reg PRIM 6
reg RGBAQ 0x3F800000_406428C8
reg XYZ2 0x0000_0000_0000_0000
reg XYZ2 0x0000_0000_0400_0400

# Enable alpha-blended Sprite (`PRIM = 6 | ABE(64) = 0x46`)
reg PRIM 0x46

# 2. Patch A [0..8, 0..8): standard src-over `(Cs - Cd) * As >> 7 + Cd`, COLCLAMP=1
# ALPHA_1: A=0(Cs), B=1(Cd), C=0(As), D=1(Cd), FIX=0 -> 0x44
reg ALPHA_1 0x0000_0000_0000_0044
reg COLCLAMP 1
reg RGBAQ 0x3F800000_40B4C828
reg XYZ2 0x0000_0000_0000_0000
reg XYZ2 0x0000_0000_0080_0080

# 3. Patch B [8..16, 0..8): additive overflow `(Cs - 0) * FIX(0x80) >> 7 + Cd`, COLCLAMP=1 (clamp to 255)
# ALPHA_1: A=0(Cs), B=2(0), C=2(FIX), D=1(Cd), FIX=0x80 -> 0x0000_0080_0000_0068
reg ALPHA_1 0x0000_0080_0000_0068
reg COLCLAMP 1
reg RGBAQ 0x3F800000_55C81464
reg XYZ2 0x0000_0000_0000_0080
reg XYZ2 0x0000_0000_0080_0100

# 4. Patch C [16..24, 0..8): same additive overflow with COLCLAMP=0 (& 0xFF wrap)
reg COLCLAMP 0
reg XYZ2 0x0000_0000_0000_0100
reg XYZ2 0x0000_0000_0080_0180

# 5. Patch D [24..32, 0..8): subtractive underflow `(Cd - Cs) * FIX(0x80) >> 7 + 0`, COLCLAMP=1 (clamp to 0)
# ALPHA_1: A=1(Cd), B=0(Cs), C=2(FIX), D=2(0), FIX=0x80 -> 0x0000_0080_0000_00A1
reg ALPHA_1 0x0000_0080_0000_00A1
reg COLCLAMP 1
reg RGBAQ 0x3F800000_609614F0
reg XYZ2 0x0000_0000_0000_0180
reg XYZ2 0x0000_0000_0080_0200

# 6. Patch E [32..40, 0..8): same subtractive underflow with COLCLAMP=0 (& 0xFF wrap)
reg COLCLAMP 0
reg XYZ2 0x0000_0000_0000_0200
reg XYZ2 0x0000_0000_0080_0280

# 7. Patch F [0..8, 16..24): destination alpha factor `(Cs - 0) * Ad >> 7 + 0` (Ad = 0x40)
# ALPHA_1: A=0(Cs), B=2(0), C=1(Ad), D=2(0) -> 0x98
reg ALPHA_1 0x0000_0000_0000_0098
reg COLCLAMP 1
reg RGBAQ 0x3F800000_33F050A0
reg XYZ2 0x0000_0000_0100_0000
reg XYZ2 0x0000_0000_0180_0080

# 8. Patches G [8..16, 16..24) & H [16..24, 16..24): PABE=1 gating on As bit 7 (`0x7F` unblended vs `0x80` blended)
reg ALPHA_1 0x0000_0080_0000_0068
reg COLCLAMP 1
reg PABE 1
reg RGBAQ 0x3F800000_7FC81464
reg XYZ2 0x0000_0000_0100_0080
reg XYZ2 0x0000_0000_0180_0100

reg RGBAQ 0x3F800000_80C81464
reg XYZ2 0x0000_0000_0100_0100
reg XYZ2 0x0000_0000_0180_0180
reg PABE 0
