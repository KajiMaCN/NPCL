import unittest
import torch
from torch.nn import functional as F

from baselines.biopathnet import Conv, PathNet
from npcl.data import Graph


class MatchedTests(unittest.TestCase):
    def test_pna_reference(self):
        torch.manual_seed(91)
        layer = Conv(4).double()
        x, q = torch.randn(1,4,4,dtype=torch.double), torch.randn(4,dtype=torch.double)
        boundary = torch.zeros_like(x)
        boundary[0,0] = q
        src, dst, rel = torch.tensor([[0,1,2,2],[1,2,0,1],[0,1,4,2]])
        degree = (dst.bincount(minlength=4)+1).double().view(-1,1)
        scale = degree.log()/degree.log().mean()
        scales = torch.cat([torch.ones_like(scale),scale,scale.clamp_min(.01).reciprocal()],dim=1)
        actual = layer(x,q,boundary,src*6+rel,dst,degree,scales)
        weights = layer.rel(q).view(6,-1)
        rows = []
        for v in range(4):
            messages = [boundary[0,v]]
            for u,r in zip(src[dst==v],rel[dst==v]):
                messages.append(x[0,u]*weights[r])
            m=torch.stack(messages)
            stats=torch.stack([m.mean(0),m.amax(0),m.amin(0),m.var(0,unbiased=False).clamp_min(1e-6).sqrt()],dim=1)
            rows.append(torch.cat([x[0,v],(stats.flatten()[:,None]*scales[v]).flatten()]))
        expected=x+F.relu(layer.norm(layer.linear(torch.stack(rows))))
        torch.testing.assert_close(actual,expected)

    def test_train_mask_vs_eval_and_batch_independence(self):
        torch.manual_seed(7)
        net=PathNet(3,4,2)
        net.rotating=False
        g=Graph(torch.randn(6,3),None,torch.tensor([[0,2,1,3,0,5,1,5,3,5],[2,0,3,1,5,0,5,1,5,3]]),
                torch.tensor([0,1,0,1,2,3,2,3,4,5]))
        reduced=Graph(g.x,None,g.edge_index[:,2:],g.edge_type[2:])
        s=torch.tensor([0,1])
        links=torch.tensor([[0,2],[1,2]])
        ctx=net.encode_nodes(g)
        for training in (True,False):
            net.train(training)
            scores=net.score_links(ctx,g,s,links)
            for i in range(2):
                torch.testing.assert_close(scores[i:i+1],net.score_links(ctx,g,s[i:i+1],links[i:i+1]))
            without_edge=net.score_links(ctx,reduced,s[:1],links[:1])
            if training:
                torch.testing.assert_close(scores[:1],without_edge)
            else:
                self.assertFalse(torch.allclose(scores[:1],without_edge))
            scores.sum().backward(retain_graph=True)
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))

if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
