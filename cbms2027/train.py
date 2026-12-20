"""Roihu-ready single-GPU train/evaluate runner; independent of legacy scripts."""
import argparse
from collections import Counter
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml
from .manifest import load_manifest, split
from .data import ECGDataset
from .metrics import scores, fit_thresholds, sigmoid
from src.modeling.models.seresnet18 import resnet18

DEFAULTS = dict(fs=250,samples=4096,normalization="minmax",augmentation="none",
                probability=.5,time_strength=.08,amplitude_strength=.03,
                loss="bce",optimizer="nadam",lr=.003,weight_decay=1e-6,
                batch_size=64,workers=8,epochs=25,patience=6,bf16=True,
                pos_weight_cap=20, pooling="avg",demographics=True)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

class Model(nn.Module):
    def __init__(self,n,c):
        super().__init__()
        self.net=resnet18(in_channel=12,out_channel=n)
        self.pooling=c["pooling"]
        self.demographics=c["demographics"]
        self.net.fc=nn.Linear(512*(2 if self.pooling=="avgmax" else 1)+(10 if self.demographics else 0),n)
    def forward(self,x,ag):
        m=self.net
        x=m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x=m.layer4(m.layer3(m.layer2(m.layer1(x))))
        x=torch.cat([x.mean(-1),x.amax(-1)],dim=1) if self.pooling=="avgmax" else x.mean(-1)
        if self.demographics: x=torch.cat([m.fc1(ag),x],dim=1)
        return m.fc(x)

def loss_fn(logits,y,kind,weight):
    valid=y>=0
    target=y.clamp(0,1)
    if kind=="asl":
        # Separate positive/negative focal exponents, no hard clipping.
        logp=nn.functional.logsigmoid(logits)
        logn=nn.functional.logsigmoid(-logits)
        p=logits.sigmoid()
        loss=-target*logp-(1-target)*p.pow(4)*logn
    else:
        loss=nn.functional.binary_cross_entropy_with_logits(
            logits,target,pos_weight=weight if kind=="weighted_bce" else None,reduction="none")
    return (loss*valid).sum()/valid.sum().clamp(min=1)

def make_loader(df,labels,c,training,seed,device):
    g=torch.Generator().manual_seed(seed)
    return DataLoader(ECGDataset(df,labels,c,training),batch_size=c["batch_size"],
                      shuffle=training,num_workers=c["workers"],pin_memory=device.type=="cuda",
                      persistent_workers=c["workers"]>0,generator=g,drop_last=False)

def epoch(model,loader,optimizer,device,kind,weight,amp):
    training=optimizer is not None
    model.train(training)
    all_y=[]; all_logits=[]; counts=Counter(); loss_sum=0.; denominator=0
    for x,ag,y,status in loader:
        x,ag,y=[t.to(device,non_blocking=True) for t in (x,ag,y)]
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp):
                logits=model(x,ag)
                loss=loss_fn(logits,y,kind,weight)
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite loss")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                optimizer.step()
        n=int((y>=0).sum().item())
        loss_sum+=loss.item()*n; denominator+=n
        all_y.append(y.detach().cpu().numpy())
        all_logits.append(logits.detach().float().cpu().numpy())
        counts.update(status)
    return loss_sum/max(denominator,1),np.concatenate(all_y),np.concatenate(all_logits),dict(counts)

def save_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)

def checkpoint(path,payload):
    tmp=path.with_suffix(".tmp")
    torch.save(payload,tmp); tmp.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True)
    p.add_argument("--config",required=True)
    p.add_argument("--protocol",choices=["cv","loso"],default="loso")
    p.add_argument("--fold",type=int,required=True)
    p.add_argument("--seed",type=int,default=123)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--require-gpu",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--allow-exploratory",action="store_true")
    p.add_argument("--labels-file",help="JSON array of predeclared common SNOMED labels")
    a=p.parse_args()
    c=DEFAULTS|(yaml.safe_load(Path(a.config).read_text()) or {})
    if c["loss"] not in {"bce","weighted_bce","asl"}: raise ValueError("Invalid loss")
    if c["pooling"] not in {"avg","avgmax"}: raise ValueError("Invalid pooling")
    if a.smoke: c.update(epochs=1,workers=0,batch_size=8)
    seed_all(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.require_gpu and device.type!="cuda": raise RuntimeError("CUDA unavailable")
    amp=device.type=="cuda" and c["bf16"] and torch.cuda.is_bf16_supported()
    df,labels=load_manifest(a.manifest)
    if a.labels_file:
        selected=json.loads(Path(a.labels_file).read_text())
        if not selected or len(set(selected))!=len(selected) or not set(selected).issubset(labels):
            raise ValueError("Invalid common label set")
        labels=selected
    exploratory = ("group_is_record" not in df or df.group_is_record.astype(str).str.lower().isin(["true","1"]).any()
                   or "annotation_assumed_complete" not in df or df.annotation_assumed_complete.astype(str).str.lower().isin(["true","1"]).any()
                   or "candidate_negative_policy" in df
                   or ("study_stage" in df and df.study_stage.eq("engineering_pilot").any()))
    if exploratory and not (a.smoke or a.allow_exploratory):
        raise ValueError("Unverified groups or annotation coverage: use --allow-exploratory only for non-publication pilot runs")
    if c["normalization"]=="none" and set(df.units)!={"mv"}:
        raise ValueError("Physical amplitude runs require verified mV units")
    tr,va,te=split(df,labels,a.protocol,a.fold)
    if a.smoke:
        tr,va,te=[d.sample(min(len(d),64),random_state=a.seed) for d in (tr,va,te)]
    out=Path(a.output_dir)/Path(a.config).stem/a.protocol/f"fold_{a.fold}"/f"seed_{a.seed}"
    if out.exists() and not a.resume: raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(config=c,labels=labels,seed=a.seed,protocol=a.protocol,fold=a.fold,
              manifest_sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
              counts=[len(tr),len(va),len(te)],test_sources=sorted(te.source.unique()),
              smoke=a.smoke,exploratory=bool(exploratory),torch=str(torch.__version__))
    if a.resume and (out/"run.json").exists() and json.loads((out/"run.json").read_text())!=spec:
        raise ValueError("Resume configuration differs")
    save_json(out/"run.json",spec)
    for name,d in zip(("train","val","test"),(tr,va,te)):
        d[["record_id","source","patient_id"]+labels].to_csv(out/f"{name}_records.csv",index=False)
    tr_y=tr[labels].to_numpy()
    pos=(tr_y==1).sum(axis=0); neg=(tr_y==0).sum(axis=0)
    weight=torch.tensor(np.clip(neg/np.maximum(pos,1),1,c["pos_weight_cap"]),dtype=torch.float32,device=device)
    weight[torch.tensor(pos==0,device=device)]=1
    model=Model(len(labels),c).to(device)
    optim=(torch.optim.NAdam if c["optimizer"]=="nadam" else torch.optim.AdamW)(
        model.parameters(),lr=c["lr"],weight_decay=c["weight_decay"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=c["epochs"])
    loaders=[make_loader(d,labels,c,i==0,a.seed+i,device) for i,d in enumerate((tr,va,te))]
    best=-float("inf"); stale=0; start=1; history=[]
    if a.resume and (out/"last.pt").exists():
        state=torch.load(out/"last.pt",map_location=device,weights_only=True)
        model.load_state_dict(state["model"]); optim.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best,stale,start=state["best"],state["stale"],state["epoch"]+1
        history=state["history"]
        # Restart seeds per epoch; worker state is not bitwise replayed.
    for e in range(start,c["epochs"]+1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        tick=time.perf_counter()
        train_loss,_,_,aug=epoch(model,loaders[0],optim,device,c["loss"],weight,amp)
        if device.type == "cuda": torch.cuda.synchronize(device)
        train_seconds=time.perf_counter()-tick
        tick=time.perf_counter()
        val_loss,y,z,_=epoch(model,loaders[1],None,device,c["loss"],weight,amp)
        if device.type == "cuda": torch.cuda.synchronize(device)
        val_seconds=time.perf_counter()-tick
        m=scores(y,sigmoid(z),labels)
        score=m["macro_ap"]
        if score is None:
            if not a.smoke: raise ValueError("No validation class has positives and negatives")
            score=-val_loss
        record=dict(epoch=e,train_loss=train_loss,val_loss=val_loss,val_macro_ap=m["macro_ap"],augmentation=aug,
                    train_seconds=train_seconds,val_seconds=val_seconds,
                    train_records_per_second=len(tr)/max(train_seconds,1e-9),
                    gpu_peak_allocated_gib=(torch.cuda.max_memory_allocated(device)/1024**3 if device.type=="cuda" else None),
                    gpu_peak_reserved_gib=(torch.cuda.max_memory_reserved(device)/1024**3 if device.type=="cuda" else None))
        history.append(record); print(json.dumps(record),flush=True)
        if score>best:
            best=score; stale=0
            checkpoint(out/"best.pt",dict(model=model.state_dict(),labels=labels,epoch=e))
        else: stale+=1
        scheduler.step()
        checkpoint(out/"last.pt",dict(model=model.state_dict(),optimizer=optim.state_dict(),
                    scheduler=scheduler.state_dict(),epoch=e,best=best,stale=stale,history=history))
        save_json(out/"history.json",history)
        if stale>=c["patience"]: break
    state=torch.load(out/"best.pt",map_location=device,weights_only=True)
    if state["labels"]!=labels: raise ValueError("Label ordering mismatch")
    model.load_state_dict(state["model"],strict=True)
    _,yv,zv,_=epoch(model,loaders[1],None,device,c["loss"],weight,amp)
    thresholds=fit_thresholds(yv,sigmoid(zv))
    _,yt,zt,_=epoch(model,loaders[2],None,device,c["loss"],weight,amp)
    result=scores(yt,sigmoid(zt),labels,thresholds)
    result["thresholds"]=dict(zip(labels,thresholds))
    result["best_epoch"]=state["epoch"]
    result["per_source"]={s:scores(yt[te.source.to_numpy()==s],sigmoid(zt[te.source.to_numpy()==s]),labels,thresholds)
                          for s in sorted(te.source.unique())}
    np.savez_compressed(out/"test_predictions.npz",y=yt,logits=zt,labels=np.asarray(labels),
                        records=te.record_id.to_numpy(dtype=str))
    save_json(out/"test_metrics.json",result)
    print("Completed:",out,flush=True)

if __name__=="__main__": main()
