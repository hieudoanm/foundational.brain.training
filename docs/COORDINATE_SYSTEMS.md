# Coordinate Systems

## Frames

| frame | where it lives | how obtained |
|---|---|---|
| device | raw acquisition coords | only reachable via `dev_head_t` inverse |
| head | `info['chs'][*]['loc']` (pos 0:3, coil orient 3:12), dig points | MNE native; `coord_frame` recorded |
| mri | subject MRI voxel space | `head_to_mri` transform file (`*-trans.fif`) — not guessed |
| mni305 | MNI space | `mri_to_mni305` transform — not guessed |

## Rules implemented

- **Never silently treat device coords as head coords.** Channel `loc` is
  always head-frame in MNE; the device→head matrix is stored verbatim in
  `meta.json → dev_head_t` (`null` when absent).
- Missing head→MRI / MRI→MNI305 transforms are reported as `null`, never
  assumed identity. Supply `-trans.fif` files to populate them
  (`foundational_set.coordinates.head_to_mri` / `mri_to_mni305`).
- `positions.tsv` sidecar values (Px..Pz in mm, Ox..Oz unit direction) are
  preserved raw in `meta.json → sidecars.positions`; their declared frame
  comes from `coordsystem.json` when present — UCL ships none, so the frame
  is recorded as undeclared rather than assumed.
- Units are recorded per channel (`unit_name`, e.g. `fT` for UCL MEGMAG);
  no unit conversion is applied to stored signals — MNE `cal` handles
  SI scaling at read time.
- Head-motion sidecars (OptiTrack `mot/*_eul_world.csv`, frame rate,
  coordinate space = Global) are indexed in `extra_files` with their
  header parameters; full rigid-body trajectory parsing is a documented
  TODO (needed only for movement correction, not baseline preprocessing).
