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
| `video_recording` | Anchor (annotation type `config`) of the video recording on the block's ECoG timeline: `onset` = video frame 0, `duration` = video length. |
| locomotion | Annotation family (`annots_loco_<block>.csv`, `kind='loco'`, type `locomotion`) labelling the animal's locomotion state on the block timeline. |
| `Static` / `Non-locomotor` / `Locomotor` | Locomotion classes stored in the `description` column of the locomotion table: no movement, movement without displacement, and movement that displaces the body. |

## Timeline definition

The whole workspace uses a single timeline: **seconds measured from the first
sample of the raw acquisition (BDF) recording**. There is no separate
sample-window origin. The global annotation table
(`data/annots/annots_<block>.csv`) is the source of truth; every row stores its
`onset` and `duration` on this ECoG timeline.

The only timeline anchor is the video recording:

| Type | Description | Onset | Duration |
| --- | --- | --- | --- |
| `config` | `video_recording` | video frame 0 on the ECoG timeline | length of the video recording (s) |

How the anchor is obtained:

- **Before synchronization** the onset is the acquisition clock: the data_info
  `start_time` minus the BDF start datetime (the two are real datetimes). The
  duration is the grid-layout video file length (frame count / fps).
- **After synchronization** the video↔ECoG model
  (`sample_time = slope * video_time + intercept`) corrects the anchor: the
  onset becomes the model intercept (video frame 0 on the ECoG timeline) and
  the duration becomes `slope * video_duration`. The browser rewrites the
  `video_recording` row accordingly.

Conventions:

- The analysis window for ICA fitting and blink detection is the video
  recording window `[onset, onset + duration]`; it replaces the former 30-minute
  sample window.
- All other rows (ECoG bad segments, locomotion, kinematics bad spans) store
  `onset` on the same ECoG timeline. Each block has one table per annotation
  family in `data/annots/`, selected with the `kind` argument of
  `bmi_free.annot`: `annots_sync_<block>.csv` (`kind='sync'`: the
  `video_recording` anchor), `annots_blink_<block>.csv` (`kind='blink'`:
  detected blink events, a rebuildable local artifact kept out of git) and
  `annots_miss_<block>.csv` (`kind='miss'`: per-keypoint tracking gaps) and
  `annots_kin_<block>.csv` (`kind='kin'`: detected velocity peaks). Derived files
  (`kinematics_global/local_<block>.csv`) have been migrated
  to this axis, so readers use their times directly without any offset.
- The `video_recording` onset/duration and the processing window come from
  `bmi_free.annot.get_video_recording` / `set_video_recording`.

## Preprocessing pipeline

The workflow for turning a raw block into a preprocessed dataset:

1. Open the raw EEG recording.
2. Open the multiview video.
3. Establish the `video_recording` anchor (acquisition clock before sync, model-corrected after sync).
4. Detect blink times (automatic ICA-based detection over the video-recording window).
5. Annotate blink frames.
6. Sync the video to the EEG using the blink frames (this rewrites the `video_recording` anchor).
7. Compute global and local kinematics.
8. Annotate locomotion / behavior types.
9. Repeat n times: ICA + nearby re-referencing, manually mark bad segments, remove bad segments.
10. Produce the preprocessed data.

## Data directory layout

Intermediate and derived data live under `bmi_free_02/data`, organized into three
top-level directories:

```
data/
├─ annots/            # per-block annotation tables (curated, sync, miss)
├─ config/            # session & camera metadata, electrode layout, palette
├─ ecog/
│  ├─ prep/           # preprocessed ECoG (prep.bdf, prep.fif)
│  └─ ica/            # ICA components/sources and the fitted sync model, one subfolder per block
└─ movement/
   ├─ recon/          # 3D reconstruction: coor_*.csv, affine matrices, cage reference points
   ├─ kinematics/     # global/local kinematics tables
   └─ video/          # multiview kinetics videos and grid-layout renderings
```

| Directory | Contents |
| --- | --- |
| `annots` | `annots_sync_<block>.csv` (video anchor), `annots_blink_<block>.csv` (blink events, not versioned), `annots_miss_<block>.csv` (tracking gaps). |
| `config` | Session metadata (`data_info.csv`, `camera_info.csv`), electrode layout, color palette. |
| `ecog/prep` | Preprocessed ECoG per block (`ecog_<block>_prep.bdf`, `ecog_<block>_prep.fif`). |
| `ecog/ica` | ICA results per block, plus the fitted video↔ECoG model (`model_sync_<block>_video2ecog.json`). |
| `movement/recon` | 3D reconstruction: raw/standardized coordinates, affine matrices, cage reference points. |
| `movement/kinematics` | Global/local kinematics tables. |
| `movement/video` | Multiview videos and grid-layout renderings. |

Paths are resolved programmatically through the `path` dictionary in `bmi_free.io`
(keys `config`, `ecog`, `movement`), so code references `path['ecog'] / 'prep'`,
`path['ecog'] / 'ica'`, `path['movement'] / 'recon'`, and `path['movement'] / 'video'`
rather than the legacy `coor` / `videos` / `sync` top-level directories.
Annotation tables are always built with `bmi_free.annot.get_annots_path(block, kind)`.