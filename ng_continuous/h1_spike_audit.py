"""Replay H1-A masks and compare KP credit on identical frozen batches."""
from .h1_gain_audit import *
from ng_v1_frozen.operators import Normalize
from ng_v1_frozen.engine import Batch


@torch.no_grad()
def contrast(rule,x,y,k):
    net=rule.model
    buffers=[v.clone() for v in net.buffers()]
    blocks,_=layout(net,"vgg")
    ctrl=Fixed()
    game=NeuronGames(net,blocks,seed=7,controller=ctrl,feedback="kp")
    game.feedback=rule.feedback
    target=None
    info={}
    for mode in ["full","prefix","padded","corrected"]:
        n=k if mode in ("prefix","corrected") else B
        ctrl.sizes=[n]*7
        batch=Batch(game,n)
        logits=blocks.forward(x,batch)
        if target is None:
            target=logits
        assert torch.equal(target,logits)
        count=B if mode=="full" else k
        signal=(logits[:n].softmax(1)-torch.nn.functional.one_hot(y[:n],10))/count
        signal[count:]=0
        batch.error=signal
        norms=[]
        for op in reversed(blocks.ops):
            if isinstance(op,Normalize) and mode=="corrected":
                # Equivalent to zero-padding the omitted drives at this BN
                # boundary, then retaining the first k outputs of its adjoint.
                _,_,inv=batch.saved[-1]
                gain=(op.layer.weight*inv).reshape(1,-1,*([1]*(signal.ndim-2)))
                direct=signal*gain
                mixed=op.learn(signal,batch)
                signal=direct+(k/B)*(mixed-direct)
            else:
                signal=op.learn(signal,batch)
            if isinstance(op,StageAffine):
                norms.append(float(op.layer.weight.grad.norm()))
        assert not batch.saved
        info[mode]=norms[::-1]
    for v,saved in zip(net.buffers(),buffers):
        v.copy_(saved)
    return info


@torch.no_grad()
def check(path):
    verify()
    rule,x,y,order,prep=setup()
    schedule=np.load(A/"schedule.npy")
    def replay(b):
        rule.sizes=schedule[rule.step_no].tolist()
        return rule.sizes[-1]
    rule.rows=replay
    trace=[]
    probes={}
    for i,ids in enumerate(order[:216*B].split(B),1):
        xx,yy=prep(x[ids].float()/255,True),y[ids]
        if i in (39,40,41,42,43,44,45,46):
            probes[i]=contrast(rule,xx,yy,int(schedule[i-1,0]))
        rule.train_step(xx,yy)
        v=rule.sites[0].layer.weight
        trace.append([i,rule.sizes[0],float(v.norm()),float(v.grad.norm()) if v.grad is not None else 0.])
        if i in probes:
            print(i,rule.sizes[0],round(trace[-1][-2],4),[round(r[0],5) for r in probes[i].values()])
            assert abs(probes[i]["prefix"][0]-trace[-1][-1])<1e-4*(1+trace[-1][-1])
    print("peak",max(trace,key=lambda t:t[-1]),"last",trace[-1])
    print("step45",probes[45])
    (path/"replay.json").write_text(json.dumps(dict(history=trace,probes=probes),indent=2))


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    check(Path(sys.argv[1]))

