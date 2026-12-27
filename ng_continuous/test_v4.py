import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import copy
import numpy as np
import torch
from .v3_policy import allocate,WORK,STORAGE,pooled
from .v4_policy import Market,attach,ARMS,WINDOW
from .v3_experiment import config
from ng_v1_frozen.study import ref as ref_for_test
from ng_v1_frozen.marginal import retained_bytes
from ng_v1_frozen.lab_policy import Learning


def test_solver():
    np.testing.assert_allclose(pooled([4,1,9],[1,1,1]),[np.sqrt(2.5),np.sqrt(2.5),3])
    rng=np.random.default_rng(7)
    for b in [8,32,64,80,128,256]:
        for _ in range(20):
            a,c,m=rng.uniform(.01,10,(3,7))
            k=allocate(a,c,m,b)
            assert k==sorted(k) and 2<=k[0] and k[-1]<=b
            assert c@k<=b*WORK*c.sum()+1e-6
            assert m@k<=b*STORAGE*m.sum()+1e-6


def test_equivalence():
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7)
    net=ref_for_test.build_vgg8b(3,32,10).cuda()
    cfg=config("kp_exact",32,7)
    cfg["arm"]="v4"
    def create(net,replay):
        opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9)
        g=Learning(net,"vgg",7,cfg,opt,replay)
        g.memory=retained_bytes(net)
        return g
    game=create(net,None)
    attach(game,7,"v4")
    ref=create(copy.deepcopy(net),[])
    game.ctrl.i=WINDOW-1
    game.ctrl.begin(32)
    game.ctrl.losses=[torch.tensor(2.,device="cuda")]*11
    for b in (32,8,32):
        x=torch.randn(b,3,32,32,device="cuda")
        y=torch.arange(b,device="cuda")%10
        with torch.no_grad():
            expected=copy.deepcopy(net)(x)
        out=game.step(x,y)
        torch.testing.assert_close(out,expected)
        ref.ctrl.replay.append(game.ctrl.sizes)
        ref.step(x,y)
        for p,q in zip(net.parameters(),ref.rule.model.parameters()):
            torch.testing.assert_close(p.grad,q.grad,atol=1e-5,rtol=1e-4)
        print("paired",b,game.ctrl.sizes)
    assert game.ctrl.dots>0 and game.ctrl.base is not None
    for arm in ARMS:
        ctrl=Market(game.costs,game.memory,[],7,arm)
        for i in range(40*WINDOW):
            b=8 if i%101==95 else 32
            ctrl.rows(b)
            k=ctrl.sizes
            assert k==sorted(k) and 2<=k[0]<=k[-1]<=b
            assert ctrl.m@k<=b*STORAGE+1e-8
            if ctrl.probing:
                ctrl.samples=[(j,torch.tensor([j+1.,.1+(j+i%5)*.04])) for j in range(7)]
            ctrl.finish(k[-1],b)
            ctrl.reward(None,torch.tensor([[float(i%5),0.]]),torch.tensor([0]),None)
        assert len(ctrl.history)==40
        assert (ctrl.demand==WORK)==(arm=="no_demand")
        assert bool(np.any(ctrl.bid))==(arm in ("v4","no_demand"))
        assert bool(ctrl.shift)==(arm in ("v4","no_competition"))
        print(arm,"PASS")


if __name__=="__main__":
    torch.set_num_threads(2)
    test_solver()
    test_equivalence()
