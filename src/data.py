from pathlib import Path
from PIL import Image
import numpy as np, random, torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

EXTS={".tif",".tiff",".png",".jpg",".jpeg",".bmp"}

def split_dirs(root, split):
    root=Path(root)
    for base in [root/split, *root.glob("**/"+split)]:
        if (base/"images").is_dir() and (base/"masks").is_dir():
            return base/"images",base/"masks"
    raise FileNotFoundError(f"Cannot find {split}/images and {split}/masks under {root}")

def pairs(imgdir, maskdir):
    imgs={p.stem:p for p in Path(imgdir).rglob("*") if p.suffix.lower() in EXTS}
    masks={p.stem:p for p in Path(maskdir).rglob("*") if p.suffix.lower() in EXTS}
    keys=sorted(imgs.keys() & masks.keys())
    if not keys: raise RuntimeError("No image-mask pairs found; inspect extracted ZIP structure.")
    print(f"Matched {len(keys)} image-mask pairs; unmatched images: {len(imgs)-len(keys)}")
    return [(imgs[k],masks[k]) for k in keys]

def letterbox(im,size,mask=False):
    w,h=im.size; s=size/max(w,h)
    nw,nh=max(1,round(w*s)),max(1,round(h*s))
    im=im.resize((nw,nh),Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR)
    canvas=Image.new(im.mode,(size,size),0)
    canvas.paste(im,((size-nw)//2,(size-nh)//2))
    return canvas

class MicrostructureDataset(Dataset):
    def __init__(self,root,split="train",size=512,augment=False):
        a,b=split_dirs(root,split); self.items=pairs(a,b); self.size=size; self.augment=augment
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        ip,mp=self.items[i]
        im=letterbox(Image.open(ip).convert("RGB"),self.size)
        ma=letterbox(Image.open(mp).convert("L"),self.size,True)
        x=TF.to_tensor(im)
        y=torch.from_numpy((np.asarray(ma)>0).astype("float32")).unsqueeze(0)
        if self.augment:
            if random.random()<.5: x,y=TF.hflip(x),TF.hflip(y)
            if random.random()<.5: x,y=TF.vflip(x),TF.vflip(y)
            if random.random()<.5:
                k=random.choice([1,2,3]); x,y=torch.rot90(x,k,[1,2]),torch.rot90(y,k,[1,2])
            if random.random()<.4: x=(x*random.uniform(.85,1.15)).clamp(0,1)
        return x,y,ip.name
