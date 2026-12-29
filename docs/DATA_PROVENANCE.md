# Dataset provenance and availability

- **Acquisition:** supplied by the course instructor for Intro to Neural Engineering coursework, according to Phillip Hogan.
- **File:** `delta_reach_20080724-111450-001_Processed.mat`.
- **SHA-256:** `2dd2bf4831fe474425dc6b2b3a97e1ec50da75f83eca0867a3fcf9721c6d66be`.
- **Observed arrays:** `neural_data_pro` (91801, 32), `mouse_position` (91801, 2), `time_base` (91801, 1).
- **Processed sampling-rate field:** `Fs_ds = 300` Hz; most timestamp intervals agree, with three substantial gaps.
- **Coordinates:** physical units unverified; references to pixels in historical commentary are not established by the supplied metadata.
- **Upstream processing:** already processed before these experiments; filter design, causality, coordinate scaling, and original acquisition protocol have not been established.
- **Original research source:** not yet identified. Do not infer participant species, study identity, or original investigators from the filename.
- **Availability:** obtain the file through an authorized course/research source. It remains local in `data/raw/` and the original archive; no public download is supplied here.
- **Terms:** an instructor-provided copy does not establish a public dataset license. This repository does not assign a license to the dataset or third-party course materials.

The draft paper credits the instructor-provided material and describes missing provenance explicitly. A final public research release needs a verified original citation/access statement and a documented interpretation of coordinate units.
