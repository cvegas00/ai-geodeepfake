"""Dataset index and spatial blocks."""
import os
import numpy as np
import pandas as pd

# group -> (folder inside data/, is_fake, city shown in the tile)
GROUPS = {
    "real_tacoma": ("authentic/Tacoma", 0, "Tacoma"),
    "fake_seattle": ("fake/Seattle_style", 1, "Tacoma"),
    "fake_beijing": ("fake/Beijing_style", 1, "Tacoma"),
    "real_seattle": ("authentic/Seattle", 0, "Seattle"),
    "real_beijing": ("authentic/Beijing", 0, "Beijing"),
}


def index_dataset(root):
    """One row per image, in a fixed order (group, then file name)."""
    rows = []
    for g, (rel, fake, city) in GROUPS.items():
        for fn in sorted(os.listdir(os.path.join(root, rel))):
            rows.append(dict(group=g, is_fake=fake, city=city, file=fn,
                             tile=os.path.splitext(fn)[0], path=os.path.join(root, rel, fn)))
    return pd.DataFrame(rows)


def spatial_blocks(df, size=4):
    """Block id of size x size neighbouring tiles. A real Tacoma tile and its two fakes share coordinates,
    so they always fall in the same block (no leakage between training and test)."""
    xy = df.tile.str.split("_", expand=True)[[0, 1]].astype(int)
    return (df.city + "_" + (xy[0] // size).astype(str) + "_" + (xy[1] // size).astype(str)).values
