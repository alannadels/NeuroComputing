import torch
from .study import ref
from .lab_policy import Learning

def test_online():
    for arch in ("vgg","resnet"):
        for kind in ("power","combined","direction","loss"):
            net=(ref.build_vgg8b(3,32,10) if arch=="vgg" else ref.local.build(10)).cuda()
            opt=torch.optim.SGD(net.parameters(),lr=.01,momentum=.9)
            cfg=dict(mode="ng",shared=0,reward=kind,scale=True,decay=.0001,init="matched")
            game=Learning(net,arch,4,cfg,opt,None)
            for i in range(18):
                x=torch.randn(16,3,32,32,device="cuda")
                y=torch.arange(16,device="cuda")%10
                out=game.step(x,y)
                assert game.ctrl.sizes==sorted(game.ctrl.sizes)
            assert torch.isfinite(out).all() and game.ctrl.policy.updates==1
            print(arch,kind,game.ctrl.sizes)

if __name__=="__main__":
    test_online()
