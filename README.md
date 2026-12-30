# HMCAS

This repository contains the core HMCAS source code for delineating individual tree crowns from co-registered digital surface models (DSMs) and RGB orthophotos.

HMCAS uses a patch-directed acyclic graph (P-DAG) to screen candidate treetops and identify stable crown cores and contested regions. It assigns contested pixels to individual crowns by combining DSM-based path costs with locally selected RGB image features. The output is a raster map of individual crown labels.

## Associated manuscript

**Hierarchical Multi-Feature Competitive Assignment Segmentation of Individual Tree Crowns from UAV LiDAR and RGB Imagery**

- **Journal** — *Ecological Informatics*
- **Manuscript number** — ECOINF-D-26-04256

The manuscript describes the parameter selection procedure and reports the selected settings in Appendix A (Table A.2).
