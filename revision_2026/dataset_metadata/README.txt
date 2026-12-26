CLINICAL-GRADE ORAL PATHOLOGY DATASET (pre-augmentation 60/20/20)
================================================================================
Location: C:\Users\Shrizon\Desktop\Oral_Clean_Dataset
Source Archive: C:\Users\Shrizon\Downloads\archive (1).zip

AUGMENTATION SPECIFICATIONS (HIGH-QUALITY CLINICAL SUITE):
1. LAB-space CLAHE (Contrast-Limited Adaptive Histogram Equalization):
   Equalizes the luminance (L) channel without shifting clinical color hues (a, b).
   Highlights micro-keratinization, leukoplakia striations, and mucosal erythema borders.
2. Elastic Mucosal Deformation (Tissue Stretch Simulation):
   Gaussian-smoothed displacement field simulating physiological mucosal stretching
   (tongue movement, cheek tension, retractor placement) without artificial tears.
3. Photometric Illumination & Gamma Depth:
   Simulates light falloff in the oral cavity and camera flash variability (gamma 0.92-1.08).
4. Continuous Affine Geometry:
   Rotation (-15 to +15 deg), shear (-8 to +8 deg), horizontal and vertical flips.
5. Seamless Edge Reflection:
   cv2.BORDER_REFLECT_101 padding eliminates all synthetic black border artifacts.
6. Ultra-High Chroma Resolution:
   Saved with Quality 95 and subsampling=0 (4:4:4 chroma, no color downsampling).

EXACT IMAGE COUNTS:
--------------------------------------------------------------------------------
Class | Description       | Training (60%) | Validation (20%) | Testing (20%) | Total
--------------------------------------------------------------------------------
CaS   | Canker Sore       |       384      |       128        |      128      |  640
CoS   | Cold Sore         |       359      |       120        |      120      |  599
Gum   | Gum Disease       |       288      |        96        |       96      |  480
MC    | Mouth Cancer      |       432      |       144        |      144      |  720
OC    | Oral Cancer       |       260      |        86        |       86      |  432
OLP   | Oral Lichen Planus|       432      |       144        |      144      |  720
OT    | Other/Oral Thrush |       314      |       105        |      105      |  524
--------------------------------------------------------------------------------
TOTAL |                   |     2,469      |       823        |      823      | 4,115
--------------------------------------------------------------------------------

pre-augmentation GUARANTEE:
- Split performed BEFORE augmentation using 470 connected-component source groups.
- Zero image overlap, zero hash overlap, and zero source group overlap across splits.
