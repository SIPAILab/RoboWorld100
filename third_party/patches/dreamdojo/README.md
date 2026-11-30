# DreamDojo compatibility

Run apply_patch.py with the path to a pristine DreamDojo checkout. The rectified-flow config defaults enable_lam to true. Disabling it skips the LAM import and initialization and requires the final 32 action slots to contain zeros. The Reason1 processor honors an explicit tokenizer cache directory before resolving its checkpoint. Both files are checked before editing.
