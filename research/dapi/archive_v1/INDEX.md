# DAPI research archives

Server-side history for the formal `model/dapi` module. The blob archives stay on this machine and are ignored by Git (`*.tar.gz`). Each `manifest.json` is the restore index: original relative path, mode, size, and SHA256. Historical launchers still check baseline HEAD `ed2e6cde56d2db9234a409fbe3e6a2b6f09074e6`; that check is unchanged.

## cleanup_v1_1_bundle

Six finished validation outputs. Schema `DAPI_CLEANUP_BLOB_V1`.

- logical bytes: 197603096
- unique bytes: 181720806
- `blobs.tar.gz` SHA256: `eaab09c671c9a34016a056b6d6e6c9695b2ef1e6aaf297c396de305965a214d1`

## cleanup_final_bundle

The remaining 29 finished research directories and historical engines, archived together. Schema `DAPI_CLEANUP_FINAL_V1`.

- files: 2618
- logical bytes: 419487582
- unique bytes: 317856615
- blobs: 1491
- `blobs.tar.gz` SHA256: `a7e8e1adead251cc6f027e72c015b7779769b3257229a9699d62888a5cca5dde`

`contract_v1_evidence/` stays beside this directory and is the committed acceptance record. Restoring a tree means writing each manifest entry from the unique blob with that SHA256 and mode, back at `original_path`.
