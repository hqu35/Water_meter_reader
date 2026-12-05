# Historical dataset preparation

`reconstruct.py` uses Dryad source images and segmentation masks to rectify full-meter images and proposes a 0/180-degree match to previously reviewed crops. `restore_review_data.py` replays historical lineage to recover labels for full images. These scripts are historical, not required for training, and depend on old local paths and artifacts; they are not a portable reproduction pipeline.
