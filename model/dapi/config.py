"""Frozen DAPI observation parameters; not joint-inference weights."""
DX=DY=221.87/2048.0
DZ=0.3
RAW_K_MAX=34
RAW_XY_MAX=2047
OPTICAL_XY_UM=.1762
OPTICAL_Z_UM=.4102
EMISSION_WIDTH_UM=.15
DOMAIN_MB=5963.271308
COPY_NAMES=tuple([f"chr{i}_c{c}" for i in range(1,23) for c in (0,1)]+["chrX_c0","chrY_c0"])
PANEL_RADIUS_UM=.15
MANIFEST="data/PGP1_Fibroblast/idr0101/official_paired_manifest_28cells.csv"
MANIFEST_SHA="732117bcdeef44059155684c8585ca61799015fc5c32496481b9e423b79cd6bc"
REGISTRY="states/step0/registry.csv"
REGISTRY_SHA="b64f33a4f034458d6fa0fec68c9781b6a86fed9c38a24d04502f48edfb40bd92"
