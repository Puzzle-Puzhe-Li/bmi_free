# bmi_free

ECoG-based brain-machine interface: decoding, visualization, and analysis.

## Glossary

Common domain terms used consistently across the project.

| Term | Meaning |
| --- | --- |
| kinematics | Keypoint angles and angular velocities describing body movement. |
| session | A single recording session in which a monkey is placed in an observation cage; it contains multiple blocks. |
| block | A contiguous recording period within a session, typically 30 minutes long. |
| keypoint | A labeled body landmark (e.g., `Nose`, `Wrist(L)`) whose 3D position is tracked; the DLC-equivalent term is `bodypart`. |
| channel | Label of an ECoG channel, e.g., `L11` or `R11`. |
| electrode | A single recording contact on the ECoG array. |
| `sample_start` | Time zero of a block (seconds on the raw acquisition BDF timeline), calibrated in the browser and stored in the `sample_start` column of `data_info.csv`; all other annotated time variables of a block are expressed relative to it. |

## Preprocessing pipeline

The workflow for turning a raw block into a preprocessed dataset:

1. Open the raw EEG recording.
2. Open the multiview video.
3. Set `sample_start` (time zero on the EEG timeline).
4. Detect blink times (automatic ICA-based detection on the raw EEG).
5. Annotate blink frames.
6. Sync the video to the EEG using the blink frames.
7. Compute global and local kinematics.
8. Annotate involvement / behavior types.
9. Repeat n times: ICA + nearby re-referencing, manually mark bad segments, remove bad segments.
10. Produce the preprocessed data.

## Data directory layout

Intermediate and derived data live under `bmi_free_02/data`, organized into three
top-level directories:

```
data/
├─ config/            # session & camera metadata, electrode layout, palette
├─ ecog/
│  ├─ prep/           # preprocessed ECoG (prep.bdf, prep.fif)
│  └─ ica/            # ICA components/sources and blink annotations, one subfolder per block
└─ movement/
   ├─ recon/          # 3D reconstruction: coor_*.csv, affine matrices, cage reference points
   └─ video/          # multiview kinetics videos and grid-layout renderings
```

| Directory | Contents |
| --- | --- |
| `config` | Session metadata (`data_info.csv`, `camera_info.csv`), electrode layout, color palette. |
| `ecog/prep` | Preprocessed ECoG per block (`ecog_<block>_prep.bdf`, `ecog_<block>_prep.fif`). |
| `ecog/ica` | ICA results and blink annotations, one subfolder per block. |
| `movement/recon` | 3D reconstruction: raw/standardized coordinates, affine matrices, cage reference points. |
| `movement/video` | Multiview videos and grid-layout renderings. |

Paths are resolved programmatically through the `path` dictionary in `bmi_free.io`
(keys `config`, `ecog`, `movement`), so code references `path['ecog'] / 'prep'`,
`path['ecog'] / 'ica'`, `path['movement'] / 'recon'`, and `path['movement'] / 'video'`
rather than the legacy `coor` / `videos` / `sync` top-level directories.