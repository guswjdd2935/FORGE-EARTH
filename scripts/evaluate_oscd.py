"""City-held-out 10 m RGB versus 13-band OSCD change detection baseline."""
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.train_change import atomic_json, histogram_metrics

ROOT=Path("datasets/oscd")
OUT=Path("artifacts/final-study/oscd")
BANDS=("B04","B03","B02","B01","B05","B06","B07","B08","B8A","B09","B10","B11","B12")


def raster(archive,name):
    with Image.open(io.BytesIO(archive.read(name))) as image:
        return np.asarray(image).copy()


def cities(spatial=False):
    with ZipFile(ROOT/"Images.zip") as images:
        index={tuple(Path(name).parts[-3:]):name for name in images.namelist() if name.endswith(".tif")}
        for split in ("Train Labels","Test Labels"):
            with ZipFile(ROOT/(split+".zip")) as labels:
                for name in labels.namelist():
                    if not name.endswith("-cm.tif"):
                        continue
                    city=Path(name).parts[-3]
                    mask=raster(labels,name)
                    if set(np.unique(mask)) != {1,2}:
                        raise ValueError("Unexpected mask encoding")
                    arrays=[]
                    for time in ("imgs_1_rect","imgs_2_rect"):
                        bands=[raster(images,index[(city,time,band+".tif")]) for band in BANDS]
                        if any(a.shape!=mask.shape for a in bands):
                            raise ValueError(f"Rectified shapes do not match {city}")
                        arrays.append(np.stack(bands,axis=-1).astype(np.float32)/10000)
                    left,right=arrays
                    valid=np.isfinite(left).all(-1)&np.isfinite(right).all(-1)&(left>0).any(-1)&(right>0).any(-1)
                    if spatial:
                        yield city,split,left,right,np.where(valid,mask==2,-1).astype(np.int8)
                    else:
                        features=np.abs(left-right)[valid]
                        yield city,split,features,(mask[valid]==2).astype(int)


def evaluate(model,records,channels,threshold=None):
    hist=np.zeros(512,dtype=np.int64)
    for _,x,y in records:
        prob=model.predict_proba(x[:,:channels])[:,1]
        bins=np.floor(prob*255).astype(int)
        hist+=np.bincount(bins+256*y,minlength=512)
    return histogram_metrics(hist,threshold)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"metrics.json").exists():
        return
    train,val,test=[],[],[]
    rng=np.random.default_rng(42)
    validation={"beihai","bordeaux","rennes"}
    for city,split,x,y in cities():
        record=(city,x,y)
        if split=="Test Labels":
            test.append(record)
        elif city in validation:
            val.append(record)
        else:
            train.append(record)
        print(city,len(y),float(y.mean()),flush=True)
    if set(x[0] for x in val)!=validation or len(train)!=11 or len(test)!=10:
        raise RuntimeError("Unexpected city split")
    # Fixed per-city sample; validation and test score all valid pixels.
    samples=[]
    for _,x,y in train:
        ids=rng.choice(len(y),size=min(len(y),40000),replace=False)
        samples.append((x[ids],y[ids]))
    x=np.concatenate([r[0] for r in samples])
    y=np.concatenate([r[1] for r in samples])
    results={}
    for name,count in (("rgb",3),("all-13-bands",13)):
        model=make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=300,random_state=42))
        model.fit(x[:,:count],y)
        valid=evaluate(model,val,count)
        final=evaluate(model,test,count,valid["threshold_bin"])
        results[name]={"validation":valid,"test":final}
        print(name,final["f1"],flush=True)
    atomic_json(OUT/"metrics.json",{"bands":BANDS,"train_cities":[r[0] for r in train],
                                   "validation_cities":[r[0] for r in val],"test_cities":[r[0] for r in test],
                                   "training_pixels":len(y),"results":results})


if __name__=="__main__":
    main()
