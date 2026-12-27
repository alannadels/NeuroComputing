import itertools
import numpy as np
import torch
from .study import ref
from .marginal import nested_response,make_game


def test_response():
    rng=np.random.default_rng(42)
    for _ in range(30):
        a=rng.uniform(.5,2,3)
        t=rng.uniform(1,10,3)
        p=rng.uniform(.01,.2,3)
        k=nested_response(a,t,p,8)
        assert k==sorted(k) and 1<=k[0]<=k[-1]<=8
        def utility(x):
            return (a*(1-np.exp(-np.asarray(x)/t))-p*x).sum()
        # The continuous optimum lies within the unit cells below rounded k.
        exact=max(utility(x) for x in itertools.combinations_with_replacement(range(1,9),3))
        assert max(utility(x) for x in itertools.product(*[(max(1,v-1),v) for v in k])
                   if list(x)==sorted(x))>=exact-1e-9
    assert nested_response([1.],[100.],[.00001],256)==[256]


def test_gpu():
    import copy
    torch.manual_seed(4)
    for b in (32,64,80,128,256):
        for mode in ("current","marginal"):
            net=ref.build_vgg8b(3,32,10).cuda()
            opt=torch.optim.SGD(net.parameters(),lr=.01,momentum=.9)
            cfg=dict(mode=mode,shared=0,reward="power",scale=False,decay=.0001,init="independent")
            game=make_game(net,4,cfg,opt,30)
            w,feedback=next(iter(game.rule.feedback.items()))
            before=(feedback-w).detach()
            for i in range(11):
                n=8 if i==10 else b
                x=torch.randn(n,3,32,32,device="cuda")
                y=torch.arange(n,device="cuda")%10
                if i==0:
                    with torch.no_grad():
                        expected=copy.deepcopy(net)(x)
                logits=game.step(x,y)
                if i==0:
                    torch.testing.assert_close(logits,expected)
                k=game.ctrl.sizes
                assert k==sorted(k) and 1<=k[0]<=k[-1]<=n
                assert torch.isfinite(logits).all()
            torch.testing.assert_close(feedback-w,before*(1-.0001)**11,atol=1e-6,rtol=1e-4)
            print(mode,b,game.ctrl.log[0],game.ctrl.log[9],k)

if __name__=="__main__":
    test_response()
    test_gpu()
