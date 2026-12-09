"""Attribute-adapted BioPathNet on the fixed NPCL splits."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from npcl.data import Dataset, pair_set
from npcl.engine import predict, evaluate, set_seed, save_json
from npcl.metrics import classification
from npcl.protocol import make_classification_pairs


class Conv(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.rel = nn.Linear(d, 6*d)
        self.linear = nn.Linear(13*d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, q, boundary, message_index, dst, degree, scale):
        b, n, d = x.shape
        # Only one query relation (predict target given source) in this task.
        # All outgoing edges with the same (query, sender, relation) carry
        # the same message. Keep an entry per actual edge for PNA reductions.
        table = x.unsqueeze(2) * self.rel(q).view(1, 1, 6, d)
        msg = table.reshape(-1, d).index_select(0, message_index)
        flat = boundary.reshape(-1, d)
        idx = dst[:, None].expand(-1, d)
        mean = flat.index_add(0, dst, msg) / degree
        sq = flat.square().index_add(0, dst, msg.square()) / degree
        hi = flat.scatter_reduce(0, idx, msg, reduce="amax", include_self=True)
        lo = flat.scatter_reduce(0, idx, msg, reduce="amin", include_self=True)
        stats = torch.stack((mean, hi, lo, (sq-mean.square()).clamp_min(1e-6).sqrt()), -1)
        update = (stats.flatten(1).unsqueeze(-1)*scale[:,None,:]).reshape(b,n,12*d)
        return x + F.relu(self.norm(self.linear(torch.cat((x, update), -1))))


class PathNet(nn.Module):
    def __init__(self, width, d=32, depth=6):
        super().__init__()
        self.attributes = nn.Linear(width, d, bias=False)
        self.query = nn.Embedding(6, d)
        self.layers = nn.ModuleList(Conv(d) for _ in range(depth))
        self.head = nn.Sequential(nn.Linear(2*d, 2*d), nn.ReLU(), nn.Linear(2*d, 1))

    def encode_nodes(self, graph):
        # Only immutable inputs are cached. Projection and gradients are fresh.
        norm_x = getattr(graph, "_bpn_normalized_x", None)
        if norm_x is None:
            norm_x = F.normalize(graph.x, dim=-1)
            if not graph.x.requires_grad:
                graph._bpn_normalized_x = norm_x
        return self.attributes(norm_x)

    def score_links(self, context, graph, sources, links):
        # sources are unique and sorted by the training loop and NPCL evaluator.
        n,d = context.shape
        b = len(sources)
        batch = torch.arange(b, device=context.device)
        message_index, dst, degree, scale = self.edge_layout(context, graph, sources)
        q = self.query.weight[0]
        boundary = context.new_zeros((b,n,d))
        boundary[batch,sources] = q
        x = self.initial_state(boundary, context)
        for layer in self.layers:
            x = layer(x,q,boundary,message_index,dst,degree,scale)
        target = x[torch.searchsorted(sources,links[:,0].contiguous()),links[:,1]]
        return self.head(torch.cat((target,q.expand_as(target)),1)).flatten()

    def initial_state(self, boundary, context):
        return boundary + context.unsqueeze(0)

    def edge_layout(self, context, graph, sources):
        b,n = len(sources),len(context)
        src,dst = graph.edge_index
        rel = graph.edge_type
        batch = torch.arange(b, device=src.device)
        if self.training:
            # All supervised positives of each selected source are in this update.
            # In rotating folds none of them is in the structural graph: no masking.
            if not self.rotating:
                valid = ~(((rel == 0) & (src == sources[:,None])) |
                          ((rel == 1) & (dst == sources[:,None])))
                bi, ei = valid.nonzero(as_tuple=True)
                src, dst, rel = src[ei]+bi*n, dst[ei]+bi*n, rel[ei]
            else:
                src,dst,rel = self.expand(src,dst,rel,batch,n)
        else:
            src,dst,rel = self.expand(src,dst,rel,batch,n)
        degree = context.new_ones((b*n,1))
        degree.index_add_(0, dst, context.new_ones((len(dst),1)))
        logdeg = degree.log().view(b,n,1)
        scaler = (logdeg / logdeg.mean(1,keepdim=True).clamp_min(1e-12)).reshape(-1,1)
        scale = torch.cat((torch.ones_like(scaler),scaler,1/scaler.clamp_min(.01)),1)
        return src * 6 + rel, dst, degree, scale

    @staticmethod
    def expand(src,dst,rel,batch,n):
        offset = batch[:,None]*n
        return (src+offset).flatten(), (dst+offset).flatten(), rel.repeat(len(batch))


def sample_groups(ds, positives, anchors, labels, rng, negatives_per_positive=64):
    """Same allowed negative pool as NPCL; one anchor slot when available."""
    by_source = {}
    neg = anchors[labels == 0]
    for s in np.unique(positives[:,0]):
        targets = positives[positives[:,0]==s,1]
        eligible = ds.safe_negatives[int(s)][:,1]
        fixed = neg[neg[:,0]==s,1]
        if not len(eligible):
            raise ValueError(f"No eligible negatives for source {s}")
        negatives = rng.choice(eligible,(len(targets),negatives_per_positive))
        if len(fixed):
            negatives[:,0] = rng.choice(fixed,len(targets),replace=len(fixed)<len(targets))
        by_source[int(s)] = np.column_stack((targets,negatives))
    return by_source


def epoch_inputs(ds,c,fold,epoch):
    pos = ds.split["train_positive"]
    if not ds.rotating:
        return pos,ds.split["train_links"],ds.split["train_labels"]
    rot = (epoch-1)%4
    struct = pos[ds.split["assignment"]!=rot]
    pos = pos[ds.split["assignment"]==rot]
    offset = np.array([0,ds.targets[0]])
    anchors,labels = make_classification_pairs(
        pos-offset,pair_set(ds.data["positive"]-offset),len(ds.targets),
        np.bincount(struct[:,1]-offset[1],minlength=len(ds.targets)).astype(np.float32),
        c["seed"]+(fold-1)*10000+epoch,pair_set(np.asarray(list(ds.heldout))-offset))
    return pos,anchors+offset,labels


def unique_candidates(groups, selected, num_nodes):
    # Integer sort has the same order as lexicographic (source,target) sort.
    # Reconstruct the original 65-column groups via the inverse permutation.
    packed = np.concatenate([groups[s].ravel() + int(s)*num_nodes for s in selected])
    items, inverse = np.unique(packed, return_inverse=True)
    return np.column_stack(np.divmod(items, num_nodes)), inverse


def train(c, data_root, root, fold, device):
    name, width, depth = c["dataset"], c["width"], c["depth"]
    negatives = 64
    ds=Dataset(Path(data_root)/name,fold)
    seed=c["seed"]+(fold-1 if ds.rotating else 0)
    set_seed(seed)
    model=PathNet(ds.data["x"].shape[1], d=width, depth=depth).to(device)
    model.rotating=ds.rotating
    graph=ds.graph(ds.split["train_positive"],device)
    graphs=[ds.graph(ds.split["train_positive"][ds.split["assignment"]!=k],device)
            for k in range(4)] if ds.rotating else [graph]
    directory=root/name/f"fold{fold}"
    directory.mkdir(parents=True,exist_ok=False)
    config={k:c[k] for k in ("seed","lr","weight_decay","epochs","patience","min_epochs")}
    config.update(model="biopathnet",depth=depth,width=width,
                  negatives=negatives,adversarial_temperature=.5,eval_source_batch=4,
                  update="full_rotation" if ds.rotating else "4_sources")
    save_json(directory/"config.json",dict(config,effective_seed=seed,hashes=ds.hashes,
              implementation="node_relation_reuse_v2"))
    opt=torch.optim.AdamW(model.parameters(),lr=c["lr"],weight_decay=c["weight_decay"])
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=8,min_lr=1e-6)
    best=ref=-float("inf")
    stale=0
    start=time.monotonic()
    for epoch in range(1,c["epochs"]+1):
        model.train()
        g=graphs[(epoch-1)%len(graphs)]
        pos,a,y=epoch_inputs(ds,c,fold,epoch)
        groups=sample_groups(ds,pos,a,y,np.random.default_rng(np.random.SeedSequence([seed,epoch,19])),negatives)
        sources=np.unique(pos[:,0])
        if not ds.rotating:
            np.random.default_rng(c["seed"]*1000+epoch).shuffle(sources)
        loss_sum=0.
        opt.zero_grad(set_to_none=True)
        for i in range(0,len(sources),4):
            sel=np.sort(sources[i:i+4])
            unique,inv=unique_candidates(groups,sel,g.x.shape[0])
            score=model.score_links(model.encode_nodes(g),g,torch.as_tensor(sel,device=device),
                                    torch.as_tensor(unique,device=device))
            pred=score[torch.as_tensor(inv.reshape(-1,negatives+1),device=device)]
            neg=pred[:,1:]
            weight=(neg.detach()/.5).softmax(1)
            batchloss=.5*(F.softplus(-pred[:,0])+(weight*F.softplus(neg)).sum(1)).sum()
            loss=batchloss/(len(pos) if ds.rotating else len(pred))
            if not loss.isfinite():
                raise ValueError("Nonfinite loss")
            loss.backward()
            loss_sum+=batchloss.item()
            if not ds.rotating or i+4>=len(sources):
                nn.utils.clip_grad_norm_(model.parameters(),5. if ds.rotating else 1.)
                opt.step()
                opt.zero_grad(set_to_none=True)
        val=predict(model,graph,graph,ds.split["validation_links"],4)
        auc=classification(ds.split["validation_labels"],val,raw_scores=ds.rotating)["AUROC"]
        sched.step(auc)
        if auc>best+(1e-4 if ds.rotating else 0):
            best,best_epoch=auc,epoch
            torch.save(model.state_dict(),directory/"best.pt")
        if auc>ref+1e-4:
            ref,stale=auc,0
        else:
            stale+=1
        row=dict(epoch=epoch,validation_AUROC=auc,loss=loss_sum/len(pos),
                 best_epoch=best_epoch,seconds=time.monotonic()-start)
        with (directory/"history.jsonl").open("a") as f:
            print(json.dumps(row),file=f)
        print(name,fold,row,flush=True)
        if epoch>=c["min_epochs"] and stale>=c["patience"]:
            break
    model.load_state_dict(torch.load(directory/"best.pt",map_location=device,weights_only=True))
    result,predictions=evaluate(model,ds,graph,graph,4)
    result.update(dataset=name,fold=fold,config=config,seed=seed,best_epoch=best_epoch,
                  epochs_run=epoch,hashes=ds.hashes,elapsed_seconds=time.monotonic()-start)
    np.savez_compressed(directory/"predictions.npz",**predictions)
    save_json(directory/"result.json",result)
    print(name,fold,"TEST",result["test"],flush=True)

    return result
