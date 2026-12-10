# Software and data notices

Required Notice: Copyright (c) 2026 Beijing Normal University

Author-owned source code in this revision is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Contact the corresponding author for a separate commercial licence for uses outside the permitted purposes. Beijing Normal University has filed Chinese patent application 202611352483.0 concerning SHADE (inventors: Siqing Lyu and Hong Tang); the application is under substantive examination.

The [previous MIT grant](third_party_notices/prior-demo-MIT.txt) continues to apply to copies previously distributed under it. The standalone SHADE example also includes the [archived notice for the earlier compiled distribution](paper_2018/shade/PREVIOUS_RELEASE_NOTICE.md).

The terrain region of interest derives from GaryBikini/ChinaAdminDivisonSHP (archived at https://doi.org/10.5281/zenodo.10624971), licensed under CC BY 4.0. Its [licence notice](paper_2018/terrain/assets/boundary_LICENSE.txt) and [source record](paper_2018/terrain/assets/boundary_provenance.json) accompany the geometry. Third-party inputs retain their source terms. See the [shadow example metadata](paper_2018/shade/demo_data/sample_metadata.json) and [Sentinel-2 sample provenance](storey_estimation/data/PROVENANCE.txt).

The radiation-estimation scripts, including the DropPath and Attention implementations in `radiation_estimation/stage1/Rs_derived_model.py`, are author code under the repository licence. [SHADE source branch](https://github.com/SiqingLyu/SHADE/tree/public-release-demos/radiation_estimation).

The associated dataset and the two model weights are licensed under CC BY 4.0. [Zenodo data record](https://doi.org/10.5281/zenodo.25038264).

## Height-model dependencies

Paths for the height implementation below are relative to `paper_2018/height/Unet/`. Original terms continue to apply to upstream portions in adapted files.

| Files | Attribution and terms |
|---|---|
| `Data/empatches022.py` | EMPatches 0.2.2 by Talha Ilyas, with local edits. Upstream declares MIT in its release metadata and README. [Versioned source distribution](https://pypi.org/project/empatches/0.2.2/) · [MIT terms](third_party_notices/EMPatches-MIT.txt). |
| `augmentations/__init__.py`, `augmentations/augmentations.py` | Augmentation registry and transforms from pytorch-semseg. Copyright (c) 2017 Meet Pragnesh Shah. [Upstream source](https://github.com/meetps/pytorch-semseg/tree/master/ptsemseg/augmentations) · [MIT licence](third_party_notices/pytorch-semseg-MIT.txt). |
| `train_val_test/utils.py`, `models/__init__.py` | Utility functions and adapted model-factory structure from pytorch-semseg. [Upstream](https://github.com/meetps/pytorch-semseg) · [MIT licence](third_party_notices/pytorch-semseg-MIT.txt). |
| `train_val_test/train_61cities_forWhole.py`, `train_val_test/Produce_whole.py` | Configuration, seed or logging fragments matching the pytorch-semseg training program. [Upstream training entry point](https://github.com/meetps/pytorch-semseg/blob/master/train.py) · [MIT licence](third_party_notices/pytorch-semseg-MIT.txt). |
